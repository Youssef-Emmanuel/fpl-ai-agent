"""Run the whole pipeline: python run_gameweek.py [--quick] [--no-report]

--quick      skip the slow player-history download
--no-report  don't write or send the Claude report
"""
import sys

from fpl_ai import fetch, elite, stats, news, model, optimize, agent


def run(quick=False, send=True):
    print("\n[1/8] FPL data")
    gw = fetch.snapshot()
    if not quick:
        fetch.player_histories()          # slow (~7 min)

    print("\n[2/8] Top 100 managers")
    current = elite.current_gameweek()
    managers = elite.top_managers(100)
    elite.fetch_picks(current - 1, managers)
    elite.fetch_picks(current, managers)
    elite.summarise(current)              # must run before the model: it feeds the top-100 adjustment

    print("\n[3/8] Underlying stats")
    stats.underlying_form()

    print("\n[4/8] News (Claude)")
    news.collect()
    news.extract()

    print("\n[5/8] Expected points model")
    model.run()                           # also logs this week's prediction so the top-100 weights can learn

    print("\n[6/8] Optimiser")
    optimize.show(*optimize.top_plans(k=3))

    print("\n[7/8] Claude's decision")
    decision = agent.run()

    if send:
        print("\n[8/8] Report")
        from fpl_ai import report, notify
        text, path = report.write(gw, decision)
        notify.send_report(headline(gw, decision), text, path)
        print(f"Report saved to {path} and emailed.")
    return gw, decision


def headline(gw, d):
    import json
    import pandas as pd
    from fpl_ai.fetch import connect
    db = connect()
    names = pd.read_sql("SELECT id, web_name FROM players", db).set_index("id")["web_name"]
    db.close()
    n = lambda i: names.get(int(i), str(i))
    moves = ", ".join(f"{n(o)} ➜ {n(i)}" for o, i in zip(d["transfers_out"], d["transfers_in"])) or "no transfers"
    chip = f" | chip: **{d['chip']}**" if d.get("chip") else ""
    return f"⚽ **GW{gw} plan ready**: {moves} | captain **{n(d['captain'])}**{chip}"


if __name__ == "__main__":
    run(quick="--quick" in sys.argv, send="--no-report" not in sys.argv)
