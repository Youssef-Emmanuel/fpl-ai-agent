"""Claude writes the weekly report from everything the pipeline produced."""
import io
import json
import os
from contextlib import redirect_stdout

import pandas as pd

from fpl_ai import tools
from fpl_ai.claude_client import ask_claude
from fpl_ai.fetch import connect

MODEL = os.getenv("FPL_REPORT_MODEL", "sonnet")

PROMPT = """You are writing the weekly Fantasy Premier League report for the manager of this team.
The pipeline has already decided. Explain the decision clearly and honestly, using ONLY the data below.
Do not invent facts, stats or news. Do not use the web or run commands.

Format: Markdown, rendered as a printable PDF report. Use # and ## headings, **bold** and bullet lists.
Use a table only in the Team section (columns: Pos, Player, Opp, xPts), and keep it narrow.
Length: 500-900 words. Short paragraphs, scannable bullets.

Sections, in this order:
# GW{gw} report
One-line summary of the moves (transfers, captain, chip).
## Last gameweek
How last week's decision did, if data is given (otherwise skip this section).
## The decision
Transfers with prices and the reason for each; hits; captain and vice and why; chip or none.
## Team
Starting XI by position with each player's xPts, then the bench in order.
## Why
The key evidence: xPts gains, fixtures, form, news. Say where Claude deviated from the solver and why.
## Alternatives considered
The other solver plans and why they were not chosen.
## What the top 100 are doing
Where this team agrees and disagrees with the elite (ownership, captaincy, transfers, chips).
## Injury and news watch
Anything affecting this squad or the players being bought.
## Looking ahead
The planned moves for the next gameweeks.
## Before the deadline
A short checklist: what to verify in the app (late news, the watch items). Remind the manager the
moves are recommendations to apply in the FPL app.

DATA
====
{data}
"""


def capture(fn, *args):
    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            fn(*args)
        except SystemExit as e:
            print(e)
        except Exception as e:
            print(f"(unavailable: {e})")
    return buf.getvalue()


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def last_week_review(gw):
    path = f"data/decisions/gw{gw - 1}.json"
    if not os.path.exists(path):
        return "No decision was logged for last gameweek."
    with open(path, encoding="utf-8") as f:
        dec = json.load(f)["decision"]
    db = connect()
    pts = pd.read_sql("SELECT element, SUM(total_points) AS pts FROM player_history WHERE round = ? "
                      "GROUP BY element", db, params=(gw - 1,)).set_index("element")["pts"]
    names = pd.read_sql("SELECT id, web_name FROM players", db).set_index("id")["web_name"]
    db.close()
    p = lambda i: int(pts.get(int(i), 0))
    n = lambda i: names.get(int(i), str(i))
    mult = 3 if dec.get("chip") == "3xc" else 2
    xi_total = sum(p(i) for i in dec["starting_xi"]) + (mult - 1) * p(dec["captain"])
    lines = [f"Last gameweek (GW{gw - 1}) decision source: logged",
             f"Starting XI points incl. captain (before auto-subs and hits): {xi_total}",
             f"Captain {n(dec['captain'])}: {p(dec['captain'])} pts (x{mult})"]
    for o, i in zip(dec["transfers_out"], dec["transfers_in"]):
        lines.append(f"Transfer: sold {n(o)} ({p(o)} pts) for {n(i)} ({p(i)} pts)")
    lines.append("Bench: " + ", ".join(f"{n(i)} {p(i)}" for i in dec["bench_order"]))
    return "\n".join(lines)


def build_data(gw, decision):
    with open("data/decisions/gw%d.json" % gw, encoding="utf-8") as f:
        record = json.load(f)
    key_players = {int(decision["captain"]), int(decision["vice_captain"])}
    key_players |= {int(x) for x in decision["transfers_in"] + decision["transfers_out"]}
    parts = [
        "## Final decision (JSON, player ids)\n" + json.dumps(decision, indent=1),
        f"Decision source: {record['source']}"
        + (f" (Claude's answer was rejected: {record['rejected_claude_errors']})" if record["source"] == "solver" else ""),
        "## Solver plans\n" + capture(tools.cmd_plans, None),
        "## Squad\n" + capture(tools.cmd_squad, None),
        "## Top 100\n" + capture(tools.cmd_elite, None),
        "## News\n" + capture(tools.cmd_news, Args(days=4)),
        "## Last week\n" + last_week_review(gw),
    ]
    for pid in key_players:
        parts.append(f"## Player {pid}\n" + capture(tools.cmd_player, Args(name=str(pid))))
    return "\n\n".join(parts)


def write(gw, decision):
    data = build_data(gw, decision)
    text = ask_claude(PROMPT.replace("{gw}", str(gw)).replace("{data}", data), model=MODEL).strip()
    os.makedirs("data/reports", exist_ok=True)
    path = f"data/reports/gw{gw}.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text, path
