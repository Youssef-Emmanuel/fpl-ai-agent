import json
import sqlite3
import time
from datetime import datetime, timezone

import pandas as pd
import requests

BASE = "https://fantasy.premierleague.com/api/"
DB_PATH = "data/fpl.db"

session = requests.Session()
session.headers["User-Agent"] = "fpl-ai/0.1"


def get(path, pause=0.5, retries=3):
    """GET an FPL API endpoint and return the JSON. Pauses to stay polite.
    Retries timeouts, connection errors and 429/5xx with a growing wait."""
    for attempt in range(retries + 1):
        try:
            r = session.get(BASE + path, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                r.raise_for_status()
            break
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as e:
            if attempt == retries:
                raise
            wait = 5 * (attempt + 1)
            print(f"  {path}: {type(e).__name__}, retrying in {wait}s")
            time.sleep(wait)
    r.raise_for_status()
    time.sleep(pause)
    return r.json()


def connect():
    return sqlite3.connect(DB_PATH)


def next_gameweek(boot):
    """Return (gw_number, deadline) of the next gameweek."""
    for e in boot["events"]:
        if e["is_next"]:
            return e["id"], e["deadline_time"]
    return None, None  # season finished


def snapshot():
    """Download bootstrap + fixtures, save raw JSON, and refresh the main tables."""
    boot = get("bootstrap-static/")
    fixtures = get("fixtures/")
    gw, deadline = next_gameweek(boot)
    now = datetime.now(timezone.utc).isoformat()

    db = connect()

    # 1. Raw snapshots (kept forever, used for history and backtesting)
    db.execute("CREATE TABLE IF NOT EXISTS raw (fetched_at TEXT, gw INT, kind TEXT, body TEXT)")
    db.execute("INSERT INTO raw VALUES (?,?,?,?)", (now, gw, "bootstrap", json.dumps(boot)))
    db.execute("INSERT INTO raw VALUES (?,?,?,?)", (now, gw, "fixtures", json.dumps(fixtures)))

    # 2. Teams
    teams = pd.DataFrame(boot["teams"])[[
        "id", "name", "short_name", "strength",
        "strength_attack_home", "strength_attack_away",
        "strength_defence_home", "strength_defence_away",
    ]]
    teams.to_sql("teams", db, if_exists="replace", index=False)

    # 3. Players
    positions = {p["id"]: p["singular_name_short"] for p in boot["element_types"]}
    team_names = dict(zip(teams["id"], teams["short_name"]))
    players = pd.DataFrame(boot["elements"])
    players["position"] = players["element_type"].map(positions)
    players["team_name"] = players["team"].map(team_names)
    players["price"] = players["now_cost"] / 10
    cols = [
        "id", "web_name", "first_name", "second_name", "team", "team_name", "position",
        "price", "status", "chance_of_playing_next_round", "news",
        "form", "points_per_game", "total_points", "minutes", "starts",
        "goals_scored", "assists", "clean_sheets",
        "expected_goals", "expected_assists", "expected_goal_involvements",
        "selected_by_percent", "transfers_in_event", "transfers_out_event",
    ]
    players = players[[c for c in cols if c in players.columns]]
    players.to_sql("players", db, if_exists="replace", index=False)

    # 4. Fixtures
    fx = pd.DataFrame(fixtures)[[
        "id", "event", "kickoff_time", "team_h", "team_a",
        "team_h_difficulty", "team_a_difficulty", "finished",
        "team_h_score", "team_a_score",
    ]]
    fx.to_sql("fixtures", db, if_exists="replace", index=False)

    db.commit()
    db.close()
    print(f"Snapshot saved: {len(players)} players, {len(fx)} fixtures. Next GW {gw}, deadline {deadline}")
    return gw


def player_histories():
    """Per-gameweek history for every player (slow: ~700 calls, about 6-8 minutes)."""
    db = connect()
    ids = [row[0] for row in db.execute("SELECT id FROM players")]
    rows = []
    for i, pid in enumerate(ids, 1):
        data = get(f"element-summary/{pid}/", pause=0.3)
        rows += data["history"]
        if i % 50 == 0:
            print(f"  {i}/{len(ids)} players")
    hist = pd.DataFrame(rows)
    hist.to_sql("player_history", db, if_exists="replace", index=False)
    db.commit()
    db.close()
    print(f"History saved: {len(hist)} player-gameweek rows")


if __name__ == "__main__":
    snapshot()
    player_histories()
