import pandas as pd
from fpl_ai.fetch import connect

SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{}/gws/merged_gw.csv"
NUM = ["minutes", "starts", "total_points", "expected_goals", "expected_assists",
       "expected_goal_involvements", "expected_goals_conceded"]


def download_past_seasons():
    """Past seasons' per-gameweek data, for training the model in Step 6."""
    frames = []
    for s in SEASONS:
        try:
            df = pd.read_csv(URL.format(s), encoding="utf-8", on_bad_lines="skip")
        except UnicodeDecodeError:
            df = pd.read_csv(URL.format(s), encoding="latin-1", on_bad_lines="skip")
        except Exception as e:
            print(f"  {s}: skipped ({e})")
            continue
        df["season"] = s
        frames.append(df)
        print(f"  {s}: {len(df)} rows")
    past = pd.concat(frames, ignore_index=True)
    db = connect()
    past.to_sql("past_gw", db, if_exists="replace", index=False)
    db.close()
    print(f"Saved {len(past)} past player-gameweek rows")


def underlying_form(last_n=4, min_minutes=180):
    """Per-90 stats over the last N gameweeks for players with enough minutes."""
    db = connect()
    h = pd.read_sql("SELECT * FROM player_history", db)
    cols = [c for c in NUM if c in h.columns]
    h[cols] = h[cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    latest = h["round"].max()
    recent = h[h["round"] > latest - last_n]
    g = recent.groupby("element")[cols].sum()
    g = g[g["minutes"] >= min_minutes]

    per90 = 90 / g["minutes"]
    g["xGI90"] = g["expected_goal_involvements"] * per90
    g["xGC90"] = g["expected_goals_conceded"] * per90
    g["pts90"] = g["total_points"] * per90
    g["mins_per_gw"] = g["minutes"] / last_n
    g = g.reset_index().rename(columns={"element": "id"})

    players = pd.read_sql("SELECT id, web_name, team_name, position, price FROM players", db)
    g = players.merge(g, on="id")
    g.to_sql("underlying_form", db, if_exists="replace", index=False)
    db.close()
    return g, latest


def report(g, latest, last_n=4):
    show = ["web_name", "team_name", "position", "price", "mins_per_gw", "xGI90", "pts90"]
    att = g[g["position"].isin(["MID", "FWD"])]

    print(f"\n=== Underlying form, GW{latest - last_n + 1}-{latest} ===")
    print("\nBest attackers by xGI per 90:")
    print(att.sort_values("xGI90", ascending=False)[show].head(15).round(2).to_string(index=False))

    print("\nUnlucky attackers (strong xGI, low points) - possible buys:")
    unlucky = att[att["xGI90"] >= 0.5].assign(gap=lambda d: d["xGI90"] * 8 - d["pts90"])
    print(unlucky.sort_values("gap", ascending=False)[show].head(10).round(2).to_string(index=False))

    print("\nBest defences by xGC per 90 (defenders and keepers):")
    dfn = g[g["position"].isin(["DEF", "GKP"])]
    print(dfn.sort_values("xGC90")[show[:5] + ["xGC90", "pts90"]].head(15).round(2).to_string(index=False))


if __name__ == "__main__":
    download_past_seasons()
    g, latest = underlying_form()
    report(g, latest)
