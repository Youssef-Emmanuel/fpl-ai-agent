from pathlib import Path

import pandas as pd

from fpl_ai.fetch import session, connect

REPO = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/"
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
FILES = ["gws/merged_gw.csv", "players_raw.csv", "teams.csv", "fixtures.csv"]
CACHE = Path("data/vaastav")


def download(season, refresh=False):
    """Save one season's CSVs under data/vaastav/<season>/. Skips files already downloaded."""
    for f in FILES:
        path = CACHE / season / f
        if path.exists() and not refresh:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        r = session.get(REPO + f"{season}/{f}", timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
        print(f"  {season}/{f}: {len(r.content) / 1e6:.1f} MB")


def load():
    """Combine every season into the history_* tables in data/fpl.db."""
    gws, teams, fixtures = [], [], []
    for season in SEASONS:
        d = CACHE / season
        gw = pd.read_csv(d / "gws/merged_gw.csv", encoding="utf-8")
        gw.insert(0, "season", season)
        gws.append(gw)

        t = pd.read_csv(d / "teams.csv", encoding="utf-8")[[
            "id", "name", "short_name", "strength",
            "strength_attack_home", "strength_attack_away",
            "strength_defence_home", "strength_defence_away",
        ]]
        t.insert(0, "season", season)
        teams.append(t)

        fx = pd.read_csv(d / "fixtures.csv", encoding="utf-8")[[
            "id", "event", "kickoff_time", "team_h", "team_a",
            "team_h_difficulty", "team_a_difficulty", "finished",
            "team_h_score", "team_a_score",
        ]]
        fx.insert(0, "season", season)
        fixtures.append(fx)

    # Later seasons add columns (e.g. defensive_contribution in 2025-26); earlier ones get NULLs
    gw = pd.concat(gws, ignore_index=True)

    db = connect()
    gw.to_sql("history_gw", db, if_exists="replace", index=False)
    pd.concat(teams, ignore_index=True).to_sql("history_teams", db, if_exists="replace", index=False)
    pd.concat(fixtures, ignore_index=True).to_sql("history_fixtures", db, if_exists="replace", index=False)
    db.commit()
    db.close()

    print(f"History loaded: {len(gw)} player-gameweek rows")
    print(gw.groupby("season").agg(rows=("element", "size"), players=("element", "nunique"),
                                   gameweeks=("GW", "max")).to_string())


if __name__ == "__main__":
    for s in SEASONS:
        download(s)
    load()
