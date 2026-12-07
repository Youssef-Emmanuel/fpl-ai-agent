"""Step 8: Claude reviews the solver's plans and makes the final call.

Claude runs the read-only commands in fpl_ai/tools.py to investigate, then returns a JSON decision.
Python checks the decision is legal; if not, it falls back to the solver's best plan.
Every decision is saved so Step 10 can compare Claude's choices with the solver's.
"""
import json
import os
from datetime import datetime, timezone

import pandas as pd

from fpl_ai.claude_client import ask_json
from fpl_ai.fetch import connect
from fpl_ai.optimize import pair_transfers

PLANS_FILE = "data/plans.json"
SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_RANGE = {"GKP": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
CHIPS = {None, "wildcard", "freehit", "bboost", "3xc"}
MODEL = os.getenv("FPL_AGENT_MODEL", "sonnet")
INSTRUCTIONS = os.path.join(os.path.dirname(__file__), "agent_instructions.md")

TASK = """Make this gameweek's FPL decision, following your instructions.
Start with `python -m fpl_ai.tools plans`, then investigate with the other tools as needed.
When done, reply with JSON only:
{"chosen_plan": 1-3 or "custom", "transfers_out": [ids], "transfers_in": [ids],
 "starting_xi": [11 ids], "bench_order": [4 ids, goalkeeper first], "captain": id, "vice_captain": id,
 "chip": null | "wildcard" | "freehit" | "bboost" | "3xc",
 "confidence": "low" | "medium" | "high",
 "reasoning": "3-6 sentences: what you chose, why, and where you deviated from the solver and why",
 "watch": "anything to re-check before the deadline (late news, a doubt)"}"""


def check(dec, data, pl):
    """Return a list of problems with the decision (empty list = legal)."""
    errs = []
    pos, team, price = pl["position"].to_dict(), pl["team"].to_dict(), pl["price"].to_dict()
    outs, ins = [int(x) for x in dec["transfers_out"]], [int(x) for x in dec["transfers_in"]]
    squad = [p for p in data["squad"] if p not in outs] + ins
    xi, bench = [int(x) for x in dec["starting_xi"]], [int(x) for x in dec["bench_order"]]

    if any(p not in data["squad"] for p in outs):
        errs.append("selling a player not in the squad")
    if any(p in data["squad"] for p in ins):
        errs.append("buying a player already owned")
    if len(outs) != len(ins):
        errs.append("transfers in and out differ in number")
    if any(p not in pos for p in squad + xi + bench):
        return errs + ["unknown player id"]
    if len(set(squad)) != 15:
        errs.append("squad is not 15 distinct players")
    for ps, n in SQUAD.items():
        if sum(pos[p] == ps for p in squad) != n:
            errs.append(f"squad needs exactly {n} {ps}")
    for t, c in pd.Series([team[p] for p in squad]).value_counts().items():
        if c > 3:
            errs.append(f"more than 3 players from team {t}")
    if data["bank"] + sum(price[p] for p in outs) - sum(price[p] for p in ins) < -0.05:
        errs.append("over budget")
    if len(xi) != 11 or set(xi) | set(bench) != set(squad) or set(xi) & set(bench):
        errs.append("XI + bench must be the 15 squad players, 11 + 4")
    for ps, (lo, hi) in XI_RANGE.items():
        if not lo <= sum(pos[p] == ps for p in xi) <= hi:
            errs.append(f"invalid formation ({ps})")
    if bench and pos[bench[0]] != "GKP":
        errs.append("first bench slot must be the goalkeeper")
    if int(dec["captain"]) not in xi or int(dec["vice_captain"]) not in xi or dec["captain"] == dec["vice_captain"]:
        errs.append("captain and vice must be two different starters")
    if dec.get("chip") not in CHIPS:
        errs.append(f"unknown chip {dec.get('chip')}")
    return errs


def from_plan(plan, n):
    w = plan["weeks"][0]
    return {"chosen_plan": n, "transfers_out": w["out"], "transfers_in": w["in"], "starting_xi": w["xi"],
            "bench_order": w["bench"], "captain": w["captain"], "vice_captain": w["vice"], "chip": None,
            "confidence": "n/a", "reasoning": "Solver's best plan (fallback).", "watch": ""}


def hits(dec, data):
    if dec.get("chip") in ("wildcard", "freehit"):
        return 0
    return max(len(dec["transfers_in"]) - data["free_transfers"], 0)


def save(gw, source, dec, solver_dec, errors):
    os.makedirs("data/decisions", exist_ok=True)
    record = {"gw": gw, "source": source, "decided_at": datetime.now(timezone.utc).isoformat(),
              "decision": dec, "solver_plan_1": solver_dec, "rejected_claude_errors": errors}
    with open(f"data/decisions/gw{gw}.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    db = connect()
    db.execute("CREATE TABLE IF NOT EXISTS decisions (gw INT, decided_at TEXT, source TEXT, json TEXT)")
    db.execute("INSERT INTO decisions VALUES (?,?,?,?)",
               (gw, record["decided_at"], source, json.dumps(record)))
    db.commit()
    db.close()


def show(dec, data, pl, source):
    nm = lambda p: f"{pl.at[int(p), 'web_name']} ({pl.at[int(p), 'team_name']})"
    print(f"\n===== GW{data['gw']} DECISION ({source}, confidence {dec.get('confidence')}) =====")
    if dec["transfers_in"]:
        for o, n in zip(dec["transfers_out"], dec["transfers_in"]):
            print(f"  OUT {nm(o):28} IN {nm(n)}")
        print(f"  Hits: {hits(dec, data)} (-{4 * hits(dec, data)} pts)")
    else:
        print("  No transfers")
    print(f"  Captain: {nm(dec['captain'])}   Vice: {nm(dec['vice_captain'])}")
    print(f"  Chip: {dec.get('chip') or 'none'}")
    print("  XI:    " + ", ".join(pl.at[int(p), "web_name"] for p in dec["starting_xi"]))
    print("  Bench: " + ", ".join(pl.at[int(p), "web_name"] for p in dec["bench_order"]))
    print(f"\n  Why: {dec.get('reasoning')}")
    if dec.get("watch"):
        print(f"  Watch: {dec['watch']}")


def run():
    with open(PLANS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    db = connect()
    pl = pd.read_sql("SELECT id, web_name, team, team_name, position, price FROM players", db).set_index("id")
    db.close()
    solver_dec = from_plan(data["plans"][0], 1)

    errors = []
    try:
        with open(INSTRUCTIONS, encoding="utf-8") as f:
            instructions = f.read()
        dec = ask_json(TASK, model=MODEL, extra_args=[
            "--append-system-prompt", instructions,
            "--allowedTools", "Bash(python -m fpl_ai.tools:*)", "--max-turns", "30"])
        errors = check(dec, data, pl)
    except Exception as e:
        dec, errors = None, [f"agent failed: {e}"]

    if errors:
        print("Claude's decision was rejected:\n  - " + "\n  - ".join(errors))
        print("Falling back to the solver's best plan.")
        dec, source = solver_dec, "solver"
    else:
        source = "claude"
    pos, price = pl["position"].to_dict(), pl["price"].to_dict()
    dec["transfers_out"], dec["transfers_in"] = pair_transfers(
        [int(p) for p in dec["transfers_out"]], [int(p) for p in dec["transfers_in"]], pos, price)
    save(data["gw"], source, dec, solver_dec, errors)
    show(dec, data, pl, source)
    return dec


if __name__ == "__main__":
    run()
