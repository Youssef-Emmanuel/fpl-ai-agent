"""Command-line tools the Claude decision agent can run (read-only, except `rerun` which re-solves).

    python -m fpl_ai.tools plans                 the solver's top plans for this gameweek
    python -m fpl_ai.tools squad                 your current 15 with xPts, flags and elite ownership
    python -m fpl_ai.tools player <name|id>      everything about one player
    python -m fpl_ai.tools top <GKP|DEF|MID|FWD> [--max-price 7.5] [--n 10]   best options by position
    python -m fpl_ai.tools elite                 what the top 100 own, captain, buy, sell, chips
    python -m fpl_ai.tools news [--days 3]       recent availability news (Claude-extracted + FPL flags)
    python -m fpl_ai.tools rerun [--sell X ...] [--keep Y ...] [--max-hits N] [--max-transfers N]   re-solve
"""
import argparse
import json
import unicodedata

import pandas as pd

from fpl_ai.fetch import connect

PLANS_FILE = "data/plans.json"
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)


def norm(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def read(sql, params=()):
    db = connect()
    try:
        return pd.read_sql(sql, db, params=params)
    except Exception as e:
        if "no such table" in str(e):        # that pipeline step hasn't run yet
            return pd.DataFrame()
        raise
    finally:
        db.close()


def players():
    pl = read("SELECT * FROM players").rename(columns={"chance_of_playing_next_round": "chance"})
    for c in ["status", "chance", "news"]:
        if c not in pl.columns:
            pl[c] = None
    pl["news"] = pl["news"].fillna("")
    return pl[["id", "web_name", "first_name", "second_name", "team_name", "position", "price",
               "status", "chance", "news"]]


def resolve(key, pl=None):
    """Player id from an id or a (partial) name. Raises with suggestions if ambiguous."""
    pl = players() if pl is None else pl
    if str(key).isdigit() and int(key) in set(pl["id"]):
        return int(key)
    k = norm(key)
    full = (pl["first_name"] + " " + pl["second_name"]).map(norm)
    web = pl["web_name"].map(norm)
    exact = pl[(web == k) | (full == k)]
    hits = exact if len(exact) else pl[web.str.contains(k, regex=False) | full.str.contains(k, regex=False)]
    if len(hits) == 1:
        return int(hits.iloc[0]["id"])
    if hits.empty:
        raise SystemExit(f"No player matches '{key}'.")
    opts = ", ".join(f"{r.web_name} ({r.team_name}, id {r.id})" for r in hits.head(8).itertuples())
    raise SystemExit(f"'{key}' is ambiguous: {opts}. Use the id.")


def load_plans():
    with open(PLANS_FILE, encoding="utf-8") as f:
        return json.load(f)


def xpts_summary():
    x = read("SELECT element, event, opp_name, was_home, p_play, xpts_model, elite_adj, xpts, cap_bonus FROM xpts")
    if x.empty:
        return x, None
    gw = int(x["event"].min())
    nxt = (x[x["event"] == gw].groupby("element")
             .agg(opp=("opp_name", lambda s: ",".join(s)), p_play=("p_play", "mean"),
                  xpts_next=("xpts", "sum"), cap_bonus=("cap_bonus", "max")))
    hz = x.groupby("element")["xpts"].sum().rename("xpts_5gw")
    return nxt.join(hz, how="outer").reset_index(), gw


def elite_table():
    s = read("SELECT * FROM elite_summary WHERE gw = (SELECT MAX(gw) FROM elite_summary)")
    if s.empty:
        return s
    owned = s[s["owners"] > 0].iloc[0]
    n = round(owned["owners"] * 100 / owned["own_pct"])
    return s.assign(elite_own=s["owners"] / n * 100, elite_start=s["starters"] / n * 100,
                    elite_cap=s["captains"] / n * 100)[
        ["element", "gw", "elite_own", "elite_start", "elite_cap", "net_transfers"]]


def enrich(ids=None):
    pl = players()
    xs, _ = xpts_summary()
    df = pl.rename(columns={"id": "element"})
    if not xs.empty:
        df = df.merge(xs, on="element", how="left")
    el = elite_table()
    if not el.empty:
        df = df.merge(el.drop(columns="gw"), on="element", how="left")
    if ids is not None:
        df = df[df["element"].isin(ids)]
    return df


def fmt(df, cols):
    cols = [c for c in cols if c in df.columns]
    return df[cols].round(2).to_string(index=False)


# ---------- commands ----------

def cmd_plans(_):
    from fpl_ai.optimize import ft_line
    data = load_plans()
    pl = players().set_index("id")
    nm = lambda p: f"{pl.at[p, 'web_name']} ({pl.at[p, 'team_name']} {pl.at[p, 'position']} £{pl.at[p, 'price']})"
    print(f"GW{data['gw']} | bank £{data['bank']}m | free transfers {data['free_transfers']} | "
          f"chips already used: {', '.join(data['chips_used']) or 'none'}")
    for i, plan in enumerate(data["plans"], 1):
        w = plan["weeks"][0]
        label = f" ({plan['label']})" if plan.get("label") else ""
        print(f"\nPLAN {i}{label}: horizon score {plan['objective']}, GW{w['gw']} xPts {w['xpts']}, hits {w['hits']}, "
              f"bank after £{w['bank']}m")
        if w["in"]:
            for o, n in zip(w["out"], w["in"]):
                print(f"  OUT {nm(o)}  ->  IN {nm(n)}")
        else:
            print("  No transfers")
        print("  " + ft_line(plan))
        print(f"  Captain {nm(w['captain'])}, vice {nm(w['vice'])}")
        print(f"  XI ids: {w['xi']}")
        print(f"  Bench order ids: {w['bench']}")
        for x in plan["weeks"][1:]:
            if x["in"]:
                print(f"  later GW{x['gw']}: " + "; ".join(
                    f"{pl.at[o, 'web_name']} -> {pl.at[n, 'web_name']}" for o, n in zip(x["out"], x["in"])))


def cmd_squad(_):
    data = load_plans()
    df = enrich(data["squad"])
    order = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
    df = df.sort_values(["position", "xpts_next"], key=lambda s: s.map(order) if s.name == "position" else -s)
    print(f"Current squad (bank £{data['bank']}m, {data['free_transfers']} free transfers):")
    print(fmt(df, ["element", "web_name", "team_name", "position", "price", "status", "chance", "opp", "p_play",
                   "xpts_next", "xpts_5gw", "elite_own", "elite_cap", "news"]))


def cmd_player(a):
    pid = resolve(a.name)
    p = enrich([pid]).iloc[0]
    print(f"{p['web_name']} ({p['first_name']} {p['second_name']}), id {pid}, {p['team_name']} {p['position']}, "
          f"£{p['price']}m")
    print(f"FPL status: {p['status']}, chance next round: {p['chance']}, news: {p['news'] or '-'}")
    if "elite_own" in p and pd.notna(p.get("elite_own")):
        print(f"Top 100: own {p['elite_own']:.0f}%, start {p['elite_start']:.0f}%, captain {p['elite_cap']:.0f}%, "
              f"net transfers {p['net_transfers']:+.0f}")
    x = read("SELECT event AS gw, opp_name AS opp, was_home AS home, avail, p_play, pts_if_play, xpts_model, "
             "elite_adj, xpts FROM xpts WHERE element = ? ORDER BY event", (pid,))
    if not x.empty:
        print("\nNext gameweeks:")
        print(x.round(2).to_string(index=False))
    u = read("SELECT mins_per_gw, xGI90, xGC90, pts90 FROM underlying_form WHERE id = ?", (pid,))
    if not u.empty:
        print("\nLast 4 GWs per 90: " + ", ".join(f"{c} {u.iloc[0][c]:.2f}" for c in u.columns))
    h = read("SELECT round AS gw, minutes, total_points AS pts, expected_goals AS xg, expected_assists AS xa "
             "FROM player_history WHERE element = ? ORDER BY round DESC LIMIT 6", (pid,))
    if not h.empty:
        print("\nRecent matches:")
        print(h.to_string(index=False))
    n = read("SELECT fetched_at, status, confidence, evidence FROM player_news WHERE element = ? "
             "ORDER BY fetched_at DESC LIMIT 5", (pid,))
    if not n.empty:
        print("\nNews (Claude-extracted):")
        print(n.to_string(index=False))


def cmd_top(a):
    df = enrich()
    df = df[df["position"] == a.position.upper()]
    if a.max_price:
        df = df[df["price"] <= a.max_price]
    df = df.nlargest(a.n, "xpts_5gw")
    print(fmt(df, ["element", "web_name", "team_name", "price", "status", "opp", "p_play", "xpts_next", "xpts_5gw",
                   "elite_own", "net_transfers"]))


def cmd_elite(_):
    el = elite_table()
    if el.empty:
        raise SystemExit("No top-100 data. Run `python -m fpl_ai.elite`.")
    pl = players().rename(columns={"id": "element"})[["element", "web_name", "team_name", "position", "price"]]
    df = el.merge(pl, on="element")
    gw = int(el["gw"].iloc[0])
    cols = ["web_name", "team_name", "position", "price", "elite_own", "elite_start", "elite_cap", "net_transfers"]
    print(f"Top 100 managers, GW{gw} squads (newest visible)\n\nMost owned:")
    print(fmt(df.nlargest(15, "elite_own"), cols))
    print("\nCaptains:")
    print(fmt(df[df["elite_cap"] > 0].nlargest(5, "elite_cap"), cols))
    print("\nMost bought:")
    print(fmt(df.nlargest(8, "net_transfers"), cols))
    print("\nMost sold:")
    print(fmt(df.nsmallest(8, "net_transfers"), cols))
    chips = read("SELECT COALESCE(active_chip, 'none') AS chip, COUNT(DISTINCT entry) AS managers "
                 "FROM elite_picks WHERE gw = ? GROUP BY chip", (gw,))
    if not chips.empty:
        print("\nChips played: " + ", ".join(f"{r.chip} {r.managers}" for r in chips.itertuples()))


def cmd_news(a):
    df = read("""SELECT n.fetched_at, n.player, n.club, n.status, n.confidence, p.status AS fpl_flag,
                        p.chance_of_playing_next_round AS fpl_chance, n.evidence
                 FROM player_news n LEFT JOIN players p ON p.id = n.element
                 WHERE n.fetched_at >= datetime('now', ?) ORDER BY n.fetched_at DESC""", (f"-{a.days} days",))
    if df.empty:
        print("No extracted news in that window.")
    else:
        print(df.to_string(index=False))
    flagged = players()
    flagged = flagged[flagged["status"] != "a"]
    print(f"\nFPL-flagged players ({len(flagged)}), first 40:")
    print(flagged[["id", "web_name", "team_name", "status", "chance", "news"]].head(40).to_string(index=False))


def cmd_rerun(a):
    from fpl_ai import optimize as O
    data = load_plans()
    pl, grid, capgrid, weeks = O.load_xpts(data["gw"])
    names = players()
    sell = [resolve(s, names) for s in a.sell]
    keep = [resolve(k, names) for k in a.keep]
    plan = O.solve(pl, grid, capgrid, weeks, data["squad"], data["bank"], data["free_transfers"],
                   sell=sell, keep=keep, max_hits=a.max_hits,
                   max_transfers=a.max_transfers)
    if plan is None:
        raise SystemExit("No legal plan with those constraints.")
    O.show([plan], pl, grid, capgrid)
    w = plan["weeks"][0]
    print(f"\nids -> in {w['in']}, out {w['out']}, XI {w['xi']}, bench {w['bench']}, "
          f"captain {w['captain']}, vice {w['vice']}")


def main():
    ap = argparse.ArgumentParser(prog="python -m fpl_ai.tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plans")
    sub.add_parser("squad")
    p = sub.add_parser("player"); p.add_argument("name", nargs="+")
    t = sub.add_parser("top"); t.add_argument("position"); t.add_argument("--max-price", type=float)
    t.add_argument("--n", type=int, default=10)
    sub.add_parser("elite")
    n = sub.add_parser("news"); n.add_argument("--days", type=int, default=3)
    r = sub.add_parser("rerun"); r.add_argument("--sell", nargs="*", default=[])
    r.add_argument("--keep", nargs="*", default=[]); r.add_argument("--max-hits", type=int)
    r.add_argument("--max-transfers", type=int)
    a = ap.parse_args()
    if a.cmd == "player":
        a.name = " ".join(a.name)
    {"plans": cmd_plans, "squad": cmd_squad, "player": cmd_player, "top": cmd_top, "elite": cmd_elite,
     "news": cmd_news, "rerun": cmd_rerun}[a.cmd](a)


if __name__ == "__main__":
    main()
