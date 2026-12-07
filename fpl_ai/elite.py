import pandas as pd
from fpl_ai.fetch import get, connect

OVERALL_LEAGUE = 314


def current_gameweek():
    """The latest gameweek whose deadline has passed."""
    boot = get("bootstrap-static/")
    return next(e["id"] for e in boot["events"] if e["is_current"])


def top_managers(n=100):
    rows, page = [], 1
    while len(rows) < n:
        data = get(f"leagues-classic/{OVERALL_LEAGUE}/standings/?page_standings={page}")
        rows += data["standings"]["results"]
        if not data["standings"]["has_next"]:
            break
        page += 1
    return [{"entry": r["entry"], "rank": r["rank"]} for r in rows[:n]]


def fetch_picks(gw, managers):
    """Save each manager's 15 picks for a gameweek. Skips managers already saved."""
    db = connect()
    db.execute("""CREATE TABLE IF NOT EXISTS elite_picks (
        gw INT, entry INT, rank INT, element INT, slot INT, multiplier INT,
        is_captain INT, is_vice_captain INT, active_chip TEXT,
        transfers INT, hits_cost INT)""")
    done = {r[0] for r in db.execute("SELECT DISTINCT entry FROM elite_picks WHERE gw=?", (gw,))}
    rows = []
    for i, m in enumerate(managers, 1):
        if m["entry"] in done:
            continue
        p = get(f"entry/{m['entry']}/event/{gw}/picks/")
        eh = p["entry_history"]
        for pk in p["picks"]:
            rows.append((gw, m["entry"], m["rank"], pk["element"], pk["position"],
                         pk["multiplier"], int(pk["is_captain"]), int(pk["is_vice_captain"]),
                         p["active_chip"], eh["event_transfers"], eh["event_transfers_cost"]))
        if i % 25 == 0:
            print(f"  GW{gw}: {i}/{len(managers)} managers")
    db.executemany("INSERT INTO elite_picks VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    db.commit()
    db.close()


def summarise(gw):
    """Per-player elite ownership, starts, captaincy and transfers for a gameweek."""
    db = connect()
    cur = pd.read_sql("SELECT * FROM elite_picks WHERE gw=?", db, params=(gw,))
    prev = pd.read_sql("SELECT * FROM elite_picks WHERE gw=?", db, params=(gw - 1,))
    n = cur["entry"].nunique()

    owners = cur.groupby("element").size().rename("owners")
    starters = cur[cur["slot"] <= 11].groupby("element").size().rename("starters")
    captains = cur[cur["is_captain"] == 1].groupby("element").size().rename("captains")

    # Transfers: skip anyone who played Free Hit in either week (their squad reverts)
    fh = set(cur.loc[cur["active_chip"] == "freehit", "entry"]) | \
         set(prev.loc[prev["active_chip"] == "freehit", "entry"])
    c, p = cur[~cur["entry"].isin(fh)], prev[~prev["entry"].isin(fh)]
    key = ["entry", "element"]
    t_in = c.merge(p[key], on=key, how="left", indicator=True)
    t_in = t_in[t_in["_merge"] == "left_only"].groupby("element").size().rename("transferred_in")
    t_out = p.merge(c[key], on=key, how="left", indicator=True)
    t_out = t_out[t_out["_merge"] == "left_only"].groupby("element").size().rename("transferred_out")

    s = pd.concat([owners, starters, captains, t_in, t_out], axis=1).fillna(0).astype(int)
    s.index.name = "element"
    s = s.reset_index()
    s["gw"] = gw
    s["own_pct"] = s["owners"] / n * 100
    s["cap_pct"] = s["captains"] / n * 100
    s["net_transfers"] = s["transferred_in"] - s["transferred_out"]

    db.execute("CREATE TABLE IF NOT EXISTS elite_summary (dummy INT)")  # ensure table exists
    db.execute("DELETE FROM elite_summary WHERE gw=?", (gw,)) if "gw" in pd.read_sql(
        "SELECT * FROM elite_summary LIMIT 0", db).columns else db.execute("DROP TABLE elite_summary")
    s.to_sql("elite_summary", db, if_exists="append", index=False)

    managers = cur.drop_duplicates("entry")
    chips = managers["active_chip"].fillna("none").value_counts()
    hits = managers["hits_cost"].sum() // 4
    db.commit()
    db.close()
    return s, chips, hits, n


def report(gw):
    s, chips, hits, n = summarise(gw)
    players = pd.read_sql("SELECT id AS element, web_name, team_name, position, price FROM players", connect())
    s = s.merge(players, on="element")
    show = ["web_name", "team_name", "position", "price"]

    print(f"\n=== Top {n} managers, GW{gw} ===")
    print("\nMost owned:")
    print(s.sort_values("own_pct", ascending=False)[show + ["own_pct", "starters"]].head(15).to_string(index=False))
    print("\nCaptains:")
    print(s[s["captains"] > 0].sort_values("captains", ascending=False)[show + ["captains"]].to_string(index=False))
    print("\nMost transferred in:")
    print(s.sort_values("net_transfers", ascending=False)[show + ["transferred_in", "transferred_out"]].head(10).to_string(index=False))
    print("\nMost transferred out:")
    print(s.sort_values("net_transfers")[show + ["transferred_in", "transferred_out"]].head(10).to_string(index=False))
    print("\nChips played:", chips.to_dict())
    print("Hits taken (x -4):", hits)


if __name__ == "__main__":
    gw = current_gameweek()
    managers = top_managers(100)
    fetch_picks(gw - 1, managers)
    fetch_picks(gw, managers)
    report(gw)
