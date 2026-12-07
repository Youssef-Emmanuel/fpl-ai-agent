import os
import json

import pandas as pd
import pulp
from dotenv import load_dotenv

from fpl_ai.fetch import connect, get, next_gameweek

SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_RANGE = {"GKP": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
HORIZON = 5
DECAY = 0.85      # later gameweeks count a bit less
BENCH_W = 0.1     # small value for bench points
HIT = 4
CHURN = 1.0       # cost per transfer: a move must gain at least this much to be worth making
GK_PENALTY = 4.0  # extra cost per goalkeeper bought: GK transfers rarely pay off, so only clear wins
FT_VALUE = 2.0    # value of each free transfer still banked after the horizon (saved for a better move)
MAX_FT = 5
CANDIDATES_PER_POS = 25


def my_team():
    """Your squad and bank after the last deadline, and an estimate of free transfers."""
    load_dotenv()
    tid = int(os.getenv("FPL_TEAM_ID"))
    gw_next, _ = next_gameweek(get("bootstrap-static/"))
    picks = get(f"entry/{tid}/event/{gw_next - 1}/picks/")
    squad = [p["element"] for p in picks["picks"]]
    bank = picks["entry_history"]["bank"] / 10

    hist = get(f"entry/{tid}/history/")
    chips = {c["event"]: c["name"] for c in hist["chips"]}
    ft = 1
    for ev in hist["current"]:
        g = ev["event"]
        if g == 1 or chips.get(g) in ("wildcard", "freehit"):
            continue
        ft = min(max(ft - ev["event_transfers"], 0) + 1, 5)
    ft = int(os.getenv("FREE_TRANSFERS", ft))  # override in .env if the estimate is wrong
    return squad, bank, ft, gw_next, set(chips.values())


def load_xpts(gw):
    """xPts (model + top-100 adjustment) and captain bonus per player per gameweek."""
    db = connect()
    x = pd.read_sql("SELECT element, event, xpts, cap_bonus FROM xpts", db)
    pl = pd.read_sql("SELECT id AS element, web_name, team, team_name, position, price FROM players", db)
    db.close()
    pl = pl.set_index("element")
    weeks = list(range(gw, gw + HORIZON))

    def grid_of(col, how):
        return (x.groupby(["element", "event"])[col].agg(how).unstack(fill_value=0)
                  .reindex(index=pl.index, columns=weeks, fill_value=0).fillna(0))

    return pl, grid_of("xpts", "sum"), grid_of("cap_bonus", "max"), weeks


def solver():
    """CBC on older PuLP; HiGHS on PuLP 4+ (needs `pip install highspy`)."""
    if hasattr(pulp, "PULP_CBC_CMD"):
        return pulp.PULP_CBC_CMD(msg=0, timeLimit=90)
    return pulp.HiGHS(msg=False, timeLimit=90)


def var_dict(m, name, idx, **kw):
    """Binary/integer variable dict; works on PuLP 2.x/3.x and 4.x."""
    if hasattr(m, "add_variable_dicts"):
        return m.add_variable_dicts(name, idx, **kw)
    return pulp.LpVariable.dicts(name, idx, **kw)


def candidates(pl, grid, squad):
    tot = grid.sum(axis=1)
    cand = set(squad)
    for pos in SQUAD:
        ids = pl.index[pl["position"] == pos]
        cand |= set(tot.loc[ids].nlargest(CANDIDATES_PER_POS).index)
    return sorted(cand)


def pair_transfers(outs, ins, pos, price):
    """Line up sold and bought players position by position (GKP with GKP, FWD with FWD...)."""
    order = list(SQUAD)
    key = lambda p: (order.index(pos[p]), -price[p])
    return sorted(outs, key=key), sorted(ins, key=key)


def solve(pl, grid, capgrid, weeks, squad, bank, ft, exclude=(), sell=(), keep=(), max_hits=None,
          max_transfers=None):
    P = candidates(pl, grid, squad)
    pos = pl["position"].to_dict()
    team = pl["team"].to_dict()
    price = pl["price"].to_dict()
    xp = lambda p, w: float(grid.at[p, w])
    cb = lambda p, w: float(capgrid.at[p, w])

    m = pulp.LpProblem("fpl", pulp.LpMaximize)
    idx = [(p, w) for p in P for w in weeks]
    sq = var_dict(m, "sq", idx, cat="Binary")
    xi = var_dict(m, "xi", idx, cat="Binary")
    cap = var_dict(m, "cap", idx, cat="Binary")
    tin = var_dict(m, "tin", idx, cat="Binary")
    tout = var_dict(m, "tout", idx, cat="Binary")
    bank_v = var_dict(m, "bank", weeks, lowBound=0)
    ftv = var_dict(m, "ft", weeks, lowBound=1, upBound=MAX_FT, cat="Integer")
    paid = var_dict(m, "paid", weeks, lowBound=0, cat="Integer")
    ft_end = var_dict(m, "ft_end", [0], lowBound=1, upBound=MAX_FT, cat="Integer")[0]

    # captain counts xPts twice, plus the top-100 captaincy bonus (choice only, not real points).
    # Free transfers left over after the horizon are worth FT_VALUE each, so the solver will roll a
    # transfer instead of spending it on a marginal move.
    m += pulp.lpSum(
        DECAY ** i * pulp.lpSum(xp(p, w) * (xi[p, w] + BENCH_W * (sq[p, w] - xi[p, w]))
                                + (xp(p, w) + cb(p, w)) * cap[p, w] for p in P)
        - HIT * paid[w] - CHURN * pulp.lpSum(tin[p, w] for p in P)
        - GK_PENALTY * pulp.lpSum(tin[p, w] for p in P if pos[p] == "GKP")
        for i, w in enumerate(weeks)) + FT_VALUE * ft_end

    m += ftv[weeks[0]] == ft
    for i, w in enumerate(weeks):
        prev = weeks[i - 1] if i else None
        for p in P:
            before = sq[p, prev] if prev else (1 if p in squad else 0)
            m += sq[p, w] == before + tin[p, w] - tout[p, w]
            m += tin[p, w] + tout[p, w] <= 1
            m += xi[p, w] <= sq[p, w]
            m += cap[p, w] <= xi[p, w]
        prev_bank = bank_v[prev] if prev else bank
        m += bank_v[w] == prev_bank + pulp.lpSum(price[p] * (tout[p, w] - tin[p, w]) for p in P)
        for ps, n in SQUAD.items():
            m += pulp.lpSum(sq[p, w] for p in P if pos[p] == ps) == n
            lo, hi = XI_RANGE[ps]
            s = pulp.lpSum(xi[p, w] for p in P if pos[p] == ps)
            m += s >= lo
            m += s <= hi
        for t in {team[p] for p in P}:
            m += pulp.lpSum(sq[p, w] for p in P if team[p] == t) <= 3
        m += pulp.lpSum(xi[p, w] for p in P) == 11
        m += pulp.lpSum(cap[p, w] for p in P) == 1
        n_tr = pulp.lpSum(tin[p, w] for p in P)
        m += n_tr - paid[w] <= ftv[w]
        m += paid[w] <= n_tr
        nxt = ftv[weeks[i + 1]] if i + 1 < len(weeks) else ft_end
        m += nxt <= ftv[w] - (n_tr - paid[w]) + 1

    w0 = weeks[0]
    for p in sell:
        m += sq[p, w0] == 0
    for p in keep:
        m += sq[p, w0] == 1
    if max_hits is not None:
        m += paid[w0] <= max_hits
    if max_transfers is not None:
        m += pulp.lpSum(tin[p, w0] for p in P) <= max_transfers
    for prev_in in exclude:  # force a different set of transfers this week
        if prev_in:
            m += (pulp.lpSum(tin[p, w0] for p in prev_in if p in P)
                  - pulp.lpSum(tin[p, w0] for p in P if p not in prev_in)) <= len(prev_in) - 1
        else:
            m += pulp.lpSum(tin[p, w0] for p in P) >= 1

    res = m.solve(solver())
    if hasattr(pulp, "LpStatus"):           # PuLP 2.x / 3.x
        ok = pulp.LpStatus[m.status] == "Optimal"
    else:                                   # PuLP 4.x
        ok = res.has_solution and res.status.name in ("Optimal", "TimeLimit")
    if not ok:
        return None

    on = lambda v: v.value() is not None and v.value() > 0.5
    plan = {"weeks": []}
    for w in weeks:
        squad_w = [p for p in P if on(sq[p, w])]
        xi_w = [p for p in P if on(xi[p, w])]
        captain = next(p for p in P if on(cap[p, w]))
        bench = sorted((p for p in squad_w if p not in xi_w), key=lambda p: (pos[p] != "GKP", -xp(p, w)))
        vice = max((p for p in xi_w if p != captain), key=lambda p: xp(p, w) + cb(p, w))
        outs, ins = pair_transfers([p for p in P if on(tout[p, w])], [p for p in P if on(tin[p, w])], pos, price)
        plan["weeks"].append({
            "gw": w,
            "in": ins,
            "out": outs,
            "ft": int(round(ftv[w].value())),
            "hits": int(round(paid[w].value())),
            "xi": sorted(xi_w, key=lambda p: list(SQUAD).index(pos[p])),
            "bench": bench, "captain": captain, "vice": vice,
            "xpts": round(sum(xp(p, w) for p in xi_w) + xp(captain, w) - HIT * paid[w].value(), 2),
            "bank": round(bank_v[w].value(), 1),
        })
    plan["objective"] = round(pulp.value(m.objective), 2)
    return plan


def top_plans(k=3, **kw):
    squad, bank, ft, gw, chips_used = my_team()
    pl, grid, capgrid, weeks = load_xpts(gw)
    print(f"GW{gw}: bank £{bank}m, free transfers {ft} (check this matches the app)")
    plans, exclude = [], []
    for _ in range(k):
        plan = solve(pl, grid, capgrid, weeks, squad, bank, ft, exclude=exclude, **kw)
        if plan is None:
            break
        plans.append(plan)
        exclude.append(set(plan["weeks"][0]["in"]))

    # If every plan spends all the transfers, swap the last one for the best plan that saves one,
    # so the option of banking a transfer is always on the table.
    used = [len(p["weeks"][0]["in"]) for p in plans]
    if plans and min(used) > 0 and "max_transfers" not in kw:
        saver = solve(pl, grid, capgrid, weeks, squad, bank, ft, max_transfers=min(used) - 1, **kw)
        if saver is not None:
            saver["label"] = "saves a transfer"
            plans[-1 if len(plans) == k else len(plans):] = [saver]
    with open("data/plans.json", "w", encoding="utf-8") as f:
        json.dump({"gw": gw, "bank": bank, "free_transfers": ft, "squad": squad,
                   "chips_used": sorted(chips_used), "plans": plans}, f, indent=2)
    return plans, pl, grid, capgrid


def ft_line(plan):
    """'Free transfers: 2 available, using 1, carrying 2 into GW9'."""
    w = plan["weeks"][0]
    used = len(w["in"]) - w["hits"]
    nxt = plan["weeks"][1] if len(plan["weeks"]) > 1 else None
    carry = f", carrying {nxt['ft']} into GW{nxt['gw']}" if nxt else ""
    return f"Free transfers: {w.get('ft', '?')} available, using {used}{carry}"


def show(plans, pl, grid, capgrid):
    name = lambda p: f"{pl.at[p, 'web_name']} ({pl.at[p, 'team_name']} £{pl.at[p, 'price']})"
    for i, plan in enumerate(plans, 1):
        w = plan["weeks"][0]
        g = w["gw"]
        label = f" ({plan['label']})" if plan.get("label") else ""
        print(f"\n===== Plan {i}{label}  |  horizon score {plan['objective']}  |  GW{g} xPts {w['xpts']} =====")
        if w["in"]:
            for o, n in zip(w["out"], w["in"]):
                print(f"  OUT {name(o):32} IN {name(n)}")
            print(f"  Hits: {w['hits']}  |  Bank after: £{w['bank']}m")
        else:
            print("  No transfers")
        print("  " + ft_line(plan))
        c = w["captain"]
        print(f"  Captain: {name(c)} [{grid.at[c, g]:.1f} xPts, top-100 bonus {capgrid.at[c, g]:.1f}]"
              f"   Vice: {name(w['vice'])}")
        print("  XI:    " + ", ".join(f"{pl.at[p, 'web_name']} {grid.at[p, g]:.1f}" for p in w["xi"]))
        print("  Bench: " + ", ".join(f"{pl.at[p, 'web_name']} {grid.at[p, g]:.1f}" for p in w["bench"]))
        for x in plan["weeks"][1:]:
            if x["in"]:
                print(f"  Planned GW{x['gw']}: " + "; ".join(
                    f"{pl.at[o, 'web_name']} -> {pl.at[n, 'web_name']}" for o, n in zip(x["out"], x["in"])))


if __name__ == "__main__":
    show(*top_plans(k=3))
