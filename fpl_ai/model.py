"""Step 6 (v2): expected points model.

xPts = P(plays) x points-if-plays, predicted per fixture for the next HORIZON gameweeks.
Improvements over v1:
  - 3/6/10-match windows plus season-to-date averages
  - per-90 rates (xGI, xGC, points, bonus, saves, defensive contributions)
  - last season's per-90 numbers as a prior (helps early in the season and for elite players)
  - crowd signals learned from history: overall ownership and net transfers
  - opponent and own-team strength (xG and goals, for and against) over 3, 6 and 10 matches
  - fixture matchups: the player's xG/xA per 90 scaled by how leaky the opponent's defence is,
    expected team goals for and against, and clean-sheet probability for every fixture
  - average of 5 models (different seeds) with early stopping, checked on a held-out season
The top-100 adjustment is applied afterwards by fpl_ai.elite_signal.
"""
import unicodedata
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb

from fpl_ai.fetch import connect, get, next_gameweek

warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", message=".*input array is constant.*")

CURRENT = "current"
MIN_SEASON = "2023-24"          # earlier seasons lack reliable xG data
HORIZON = 5
POS = {"GKP": 0, "GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
BASE = ["minutes", "starts", "total_points", "bonus", "bps", "expected_goals", "expected_assists",
        "expected_goal_involvements", "expected_goals_conceded", "goals_scored", "assists",
        "clean_sheets", "saves", "defensive_contribution"]
WINDOWS = (3, 6, 10)
RATES = {"xg90": "expected_goals", "xa90": "expected_assists",
         "xgi90": "expected_goal_involvements", "xgc90": "expected_goals_conceded",
         "pts90": "total_points", "bonus90": "bonus", "saves90": "saves", "dc90": "defensive_contribution"}
CROWD = ["own_share", "tb_share"]
PRIOR = ["prev_pts90", "prev_xg90", "prev_xa90", "prev_xgi90", "prev_xgc90", "prev_mins_pg",
         "prev_start_rate"]
STATUS_FACTOR = {"out": 0.0, "suspended": 0.0, "doubtful": 0.5, "rotation_risk": 0.75, "fit": 1.0}


def name_key(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = s.rsplit("_", 1)[0] if s.rsplit("_", 1)[-1].isdigit() else s   # old "first_last_123" format
    return " ".join(s.replace("_", " ").split())


# ---------- data ----------

def load():
    db = connect()
    past = pd.read_sql("SELECT * FROM past_gw", db)
    cur = pd.read_sql("SELECT * FROM player_history", db)
    pl = pd.read_sql("SELECT id AS element, position, first_name, second_name FROM players", db)
    db.close()

    past = past[(past["season"] >= MIN_SEASON) & past["position"].isin(POS)].copy()  # drops assistant managers
    cur = cur.merge(pl, on="element")
    cur["name"] = cur["first_name"] + " " + cur["second_name"]
    cur["season"] = CURRENT
    df = pd.concat([past, cur], ignore_index=True)

    for c in BASE + ["value", "opponent_team", "fixture", "round", "element", "selected",
                     "transfers_balance", "xP"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["position"] = df["position"].replace({"GK": "GKP"})
    df["pos_code"] = df["position"].map(POS)
    df["was_home"] = df["was_home"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    df["name_key"] = df["name"].map(name_key)

    # crowd: share of all managers owning / transferring in (managers = total picks / 15)
    per_round = df.drop_duplicates(["season", "round", "element"])
    managers = per_round.groupby(["season", "round"])["selected"].sum() / 15
    m = df.set_index(["season", "round"]).index.map(managers)
    df["own_share"] = df["selected"] / np.asarray(m, dtype=float)
    df["tb_share"] = df["transfers_balance"] / np.asarray(m, dtype=float)

    return df.sort_values(["season", "element", "kickoff_time"]).reset_index(drop=True)


def seasons_in(df):
    past = sorted(s for s in df["season"].unique() if s != CURRENT)
    return past[:-1], past[-1]          # train seasons, validation season


def _roll(g, col, w):
    return g[col].rolling(w, min_periods=1).sum().reset_index(level=[0, 1], drop=True)


def add_player_features(df):
    """Every feature gets an '_after' version (including this match) and a lagged version (only earlier matches)."""
    keys = ["season", "element"]
    g = df.groupby(keys, sort=False)
    new = {}
    for col in BASE:
        for w in WINDOWS:
            new[f"{col}_r{w}"] = g[col].rolling(w, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
        new[f"{col}_season"] = g[col].expanding().mean().reset_index(level=[0, 1], drop=True)

    mins6 = _roll(g, "minutes", 6)
    mins_s = g["minutes"].cumsum()
    for name, col in RATES.items():
        new[f"{name}_r6"] = (_roll(g, col, 6) / mins6 * 90).where(mins6 >= 180)
        new[f"{name}_season"] = (g[col].cumsum() / mins_s * 90).where(mins_s >= 270)
    for col in CROWD:
        new[f"crowd_{col}"] = df[col]

    after = pd.DataFrame(new, index=df.index)
    lagged = after.groupby([df["season"], df["element"]], sort=False).shift(1)
    df = pd.concat([df, after.add_suffix("_after"), lagged], axis=1)
    return df, list(new)


def add_prior_season(df):
    """Last season's per-90 numbers for each player, matched by name."""
    tot = (df.groupby(["season", "name_key"])
             .agg(m=("minutes", "sum"), pts=("total_points", "sum"), xg=("expected_goals", "sum"),
                  xa=("expected_assists", "sum"), xgi=("expected_goal_involvements", "sum"),
                  xgc=("expected_goals_conceded", "sum"), starts=("starts", "sum"), games=("fixture", "count"))
             .reset_index())
    ok = tot["m"] >= 450
    tot["prev_pts90"] = (tot["pts"] / tot["m"] * 90).where(ok)
    tot["prev_xg90"] = (tot["xg"] / tot["m"] * 90).where(ok)
    tot["prev_xa90"] = (tot["xa"] / tot["m"] * 90).where(ok)
    tot["prev_xgi90"] = (tot["xgi"] / tot["m"] * 90).where(ok)
    tot["prev_xgc90"] = (tot["xgc"] / tot["m"] * 90).where(ok)
    tot["prev_mins_pg"] = tot["m"] / tot["games"].clip(lower=1)
    tot["prev_start_rate"] = tot["starts"] / tot["games"].clip(lower=1)

    order = sorted(s for s in df["season"].unique() if s != CURRENT) + [CURRENT]
    nxt = {order[i]: order[i + 1] for i in range(len(order) - 1)}
    tot["season"] = tot["season"].map(nxt)
    tot = tot.dropna(subset=["season"])
    return df.merge(tot[["season", "name_key"] + PRIOR], on=["season", "name_key"], how="left")


TEAM_WINDOWS = (3, 6, 10)
TEAM_STATS = ["xg_for", "xg_against", "goals_for", "goals_against"]


def team_table(df):
    """One row per team per match: rolling xG and goals, for and against, over 3, 6 and 10 matches."""
    side = (df.groupby(["season", "fixture", "was_home"])
              .agg(xg_for=("expected_goals", "sum"), goals_for=("goals_scored", "sum"),
                   kickoff_time=("kickoff_time", "first"), opp=("opponent_team", "first"))
              .reset_index())
    other = side.rename(columns={"xg_for": "xg_against", "goals_for": "goals_against", "opp": "team",
                                 "was_home": "other_home"})[
        ["season", "fixture", "other_home", "xg_against", "goals_against", "team"]]
    t = side.merge(other, on=["season", "fixture"])
    t = t[t["was_home"] != t["other_home"]].drop(columns=["other_home", "opp"])
    t = t.sort_values(["season", "team", "kickoff_time"]).reset_index(drop=True)
    g = t.groupby(["season", "team"], sort=False)
    for col in TEAM_STATS:
        for w in TEAM_WINDOWS:
            after = g[col].rolling(w, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
            t[f"{col}_r{w}_after"] = after
            t[f"{col}_r{w}"] = after.groupby([t["season"], t["team"]]).shift(1)
    return t


TEAM_COLS = [f"{c}_r{w}" for c in TEAM_STATS for w in TEAM_WINDOWS]


def team_feature_names():
    return [f"team_{c}" for c in TEAM_COLS] + [f"opp_{c}" for c in TEAM_COLS]


def add_team_features(df, t):
    key = ["season", "fixture", "was_home"]
    own = t[key + TEAM_COLS].rename(columns={c: f"team_{c}" for c in TEAM_COLS})
    opp = t[key + TEAM_COLS].rename(columns={c: f"opp_{c}" for c in TEAM_COLS})
    opp = opp.assign(was_home=1 - opp["was_home"])
    return df.merge(own, on=key, how="left").merge(opp, on=key, how="left")


# ---------- fixture matchups ----------

STRENGTH_W = {3: 0.25, 6: 0.45, 10: 0.30}   # recent form counts, but 3 matches alone is noisy
MATCHUP = ["opp_def_weak", "opp_att_str", "exp_team_goals", "exp_team_conceded", "cs_prob",
           "match_xg90", "match_xa90"]


def league_rates(t):
    """League average xG per team per match, and the home / away multipliers."""
    lg = t["xg_for"].mean()
    return {"lg": lg, "home": t.loc[t["was_home"] == 1, "xg_for"].mean() / lg,
            "away": t.loc[t["was_home"] == 0, "xg_for"].mean() / lg}


def _blend(df, prefix, stat):
    """Weighted mix of the 3/6/10-match windows; uses whichever windows exist."""
    num = sum(STRENGTH_W[w] * df[f"{prefix}_{stat}_r{w}"].fillna(0) for w in TEAM_WINDOWS)
    den = sum(STRENGTH_W[w] * df[f"{prefix}_{stat}_r{w}"].notna() for w in TEAM_WINDOWS)
    return num / den.replace(0, np.nan)


def _player_rate(df, name):
    """Per-90 rate: recent (6 matches) and season, backed by last season when minutes are thin."""
    r6, season, prev = df[f"{name}_r6"], df[f"{name}_season"], df[f"prev_{name}"]
    now = (0.5 * r6 + 0.5 * season).fillna(season).fillna(r6)
    return (0.75 * now + 0.25 * prev).fillna(now).fillna(prev)


def add_matchups(df, lr):
    """How good is this fixture? A leaky opponent defence raises a player's expected xG and xA;
    a strong opponent attack lowers his team's clean-sheet chance. Same formula for training and future rows."""
    lg = lr["lg"]
    home = np.where(df["was_home"] == 1, lr["home"], lr["away"])
    away = np.where(df["was_home"] == 1, lr["away"], lr["home"])
    team_att = (_blend(df, "team", "xg_for") / lg).fillna(1.0)
    team_def = (_blend(df, "team", "xg_against") / lg).fillna(1.0)
    df["opp_def_weak"] = (_blend(df, "opp", "xg_against") / lg).fillna(1.0)   # >1: concedes more than average
    df["opp_att_str"] = (_blend(df, "opp", "xg_for") / lg).fillna(1.0)        # >1: creates more than average
    df["exp_team_goals"] = lg * team_att * df["opp_def_weak"] * home
    df["exp_team_conceded"] = lg * df["opp_att_str"] * team_def * away
    df["cs_prob"] = np.exp(-df["exp_team_conceded"])
    df["match_xg90"] = _player_rate(df, "xg90") * df["opp_def_weak"] * home
    df["match_xa90"] = _player_rate(df, "xa90") * df["opp_def_weak"] * home
    return df


def feature_list(player_feats):
    return player_feats + PRIOR + team_feature_names() + MATCHUP + ["value", "was_home", "pos_code"]


# ---------- model ----------

PARAMS = dict(learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
N_SEEDS = 5          # average 5 models trained with different seeds: steadier picks


def fit(d, feats, valid=None, n_trees=None):
    """Train N_SEEDS (classifier, regressor) pairs. With a validation set, early stopping picks tree counts."""
    played = d[d["minutes"] > 0]
    models, trees = [], []
    for seed in range(N_SEEDS):
        n_clf, n_reg = n_trees or (2000, 2000)
        clf = lgb.LGBMClassifier(n_estimators=n_clf, random_state=seed, **PARAMS)
        reg = lgb.LGBMRegressor(n_estimators=n_reg, random_state=seed, **PARAMS)
        if valid is not None:
            vp = valid[valid["minutes"] > 0]
            stop = [lgb.early_stopping(100, verbose=False)]
            clf.fit(d[feats], d["minutes"] > 0, eval_set=[(valid[feats], valid["minutes"] > 0)], callbacks=stop)
            reg.fit(played[feats], played["total_points"], eval_set=[(vp[feats], vp["total_points"])],
                    callbacks=stop)
            trees.append((clf.best_iteration_, reg.best_iteration_))
        else:
            clf.fit(d[feats], d["minutes"] > 0)
            reg.fit(played[feats], played["total_points"])
        models.append((clf, reg))
    if trees:  # tree counts for the final refit: a bit more than validation found, as there is more data
        n_trees = tuple(int(np.mean(x) * 1.15) for x in zip(*trees))
    return models, n_trees


def predict(models, X):
    p = np.mean([clf.predict_proba(X)[:, 1] for clf, _ in models], axis=0)
    pts = np.mean([reg.predict(X) for _, reg in models], axis=0)
    return p, pts


def validate(df, feats):
    train_s, valid_s = seasons_in(df)
    d, v = df[df["season"].isin(train_s)], df[df["season"] == valid_s].copy()
    models, n_trees = fit(d, feats, valid=v)
    p, pts = predict(models, v[feats])
    v["model"] = p * pts
    v["form6"] = v["total_points_r6"].fillna(0)

    # per player per gameweek (double gameweeks summed)
    gw = (v.groupby(["round", "element", "position"])
            .agg(actual=("total_points", "sum"), model=("model", "sum"), form6=("form6", "sum"),
                 active=("minutes_r6", "max"))
            .reset_index())
    cols = ["model", "form6"]

    def per_round(f):
        return {c: gw.groupby("round").apply(lambda g: f(g, c), include_groups=False).mean() for c in cols}

    act = gw[gw["active"] > 0]
    rows = {
        "MAE per player-GW (lower=better)": {c: (gw[c] - gw["actual"]).abs().mean() for c in cols},
        "Rank correlation, regulars": {c: act.groupby("round").apply(
            lambda g: g[c].corr(g["actual"], method="spearman"), include_groups=False).mean() for c in cols},
        "Avg pts of top-20 picks/GW": per_round(lambda g, c: g.nlargest(20, c)["actual"].mean()),
        "Avg pts of top-3 per position": per_round(lambda g, c: g.groupby("position").apply(
            lambda x: x.nlargest(3, c)["actual"].mean(), include_groups=False).mean()),
        "Avg pts of top-5 picks/GW": per_round(lambda g, c: g.nlargest(5, c)["actual"].mean()),
        "Avg pts of #1 pick (captain)": per_round(lambda g, c: g.nlargest(1, c)["actual"].mean()),
    }
    print(f"\n=== Validation on {valid_s} (trained on {', '.join(train_s)}, never saw this season) ===")
    print(f"{'':34}{'model':>10}{'form (last 6)':>16}")
    for label, vals in rows.items():
        print(f"{label:34}{vals['model']:10.3f}{vals['form6']:16.3f}")
    return n_trees


# ---------- future predictions ----------

def future_rows(df, t, gw, player_feats, lr):
    db = connect()
    players = pd.read_sql("SELECT id AS element, web_name, first_name, second_name, team, team_name, "
                          "position, price FROM players", db)
    fx = pd.read_sql("SELECT * FROM fixtures", db)
    teams = pd.read_sql("SELECT id, short_name FROM teams", db)
    db.close()

    fx = fx[(fx["event"] >= gw) & (fx["event"] < gw + HORIZON)]
    home = fx.assign(team=fx["team_h"], opp=fx["team_a"], was_home=1)
    away = fx.assign(team=fx["team_a"], opp=fx["team_h"], was_home=0)
    rows = players.merge(pd.concat([home, away])[["event", "team", "opp", "was_home"]], on="team")

    cur = df[df["season"] == CURRENT]
    last = cur.groupby("element").tail(1)[["element"] + [f + "_after" for f in player_feats]]
    last.columns = ["element"] + player_feats
    rows = rows.merge(last, on="element", how="left")

    rows["name_key"] = (rows["first_name"] + " " + rows["second_name"]).map(name_key)
    prior = cur.drop_duplicates("name_key")[["name_key"] + PRIOR]
    if prior[PRIOR].notna().any().any():
        rows = rows.merge(prior, on="name_key", how="left")
    else:  # no games played yet this season: compute from last season directly
        rows = rows.merge(add_prior_season(df)[lambda x: x["season"] == CURRENT]
                          .drop_duplicates("name_key")[["name_key"] + PRIOR], on="name_key", how="left")

    tc = t[t["season"] == CURRENT].groupby("team").tail(1)
    own = tc[["team"] + [c + "_after" for c in TEAM_COLS]]
    own.columns = ["team"] + [f"team_{c}" for c in TEAM_COLS]
    opp = tc[["team"] + [c + "_after" for c in TEAM_COLS]]
    opp.columns = ["opp"] + [f"opp_{c}" for c in TEAM_COLS]
    rows = rows.merge(own, on="team", how="left").merge(opp, on="opp", how="left")

    rows["value"] = rows["price"] * 10
    rows["pos_code"] = rows["position"].map(POS)
    rows["opp_name"] = rows["opp"].map(dict(zip(teams["id"], teams["short_name"])))
    return add_matchups(rows, lr)


def expected_stats(rows):
    """Per-fixture expected goals, assists and clean sheet given expected minutes (shown to the agent)."""
    mins = rows["minutes_r6"].fillna(rows["prev_mins_pg"]).fillna(0).clip(upper=90)
    share = mins / 90 * rows["avail"]
    rows["exp_mins"] = mins * rows["avail"]
    rows["exp_xg"] = rows["match_xg90"].fillna(0) * share
    rows["exp_xa"] = rows["match_xa90"].fillna(0) * share
    rows["exp_cs"] = rows["cs_prob"] * rows["p_play"] * (mins >= 60)   # clean sheets need 60+ minutes
    return rows


def availability(rows, gw):
    """Combine FPL injury flags and Claude news into a 0-1 availability factor per gameweek."""
    db = connect()
    p = pd.read_sql("SELECT id AS element, status, chance_of_playing_next_round AS chance FROM players", db)
    try:
        news = pd.read_sql("""SELECT element, status AS news_status, confidence, expected_return_gw
                              FROM player_news WHERE element IS NOT NULL
                              AND fetched_at >= datetime('now', '-7 days') ORDER BY fetched_at""", db)
        news = news.groupby("element").tail(1)
    except Exception:
        news = pd.DataFrame(columns=["element", "news_status", "confidence", "expected_return_gw"])
    db.close()

    rows = rows.merge(p, on="element", how="left").merge(news, on="element", how="left")
    fpl = pd.to_numeric(rows["chance"], errors="coerce").fillna(100) / 100
    base = rows["news_status"].map(STATUS_FACTOR).fillna(1.0)
    conf = pd.to_numeric(rows["confidence"], errors="coerce").fillna(0)
    first = np.minimum(fpl, 1 - conf * (1 - base))

    ahead = rows["event"] - gw
    avail = np.where(ahead == 0, first, np.where(ahead == 1, np.maximum(first, 0.6), 1.0))
    ret = pd.to_numeric(rows["expected_return_gw"], errors="coerce")
    avail = np.where(ret.notna() & (rows["event"] < ret), 0.0, avail)
    avail = np.where(rows["status"] == "u", 0.0, avail)
    rows["avail"] = avail
    return rows


def build():
    df = load()
    df, player_feats = add_player_features(df)
    df = add_prior_season(df)
    t = team_table(df)
    df = add_team_features(df, t)
    lr = league_rates(t)
    df = add_matchups(df, lr)
    return df, t, lr, player_feats, feature_list(player_feats)


def run():
    from fpl_ai.elite_signal import apply_elite

    df, t, lr, player_feats, feats = build()
    n_trees = validate(df, feats)

    models, _ = fit(df, feats, n_trees=n_trees)   # final model on all seasons incl. this one
    gw, _ = next_gameweek(get("bootstrap-static/"))
    rows = availability(future_rows(df, t, gw, player_feats, lr), gw)
    p, pts = predict(models, rows[feats])
    rows["p_play"] = p * rows["avail"]
    rows["pts_if_play"] = pts
    rows["xpts_model"] = rows["p_play"] * pts
    rows = expected_stats(rows)

    rows = apply_elite(rows, gw)       # top-100 adjustment -> xpts, cap_bonus

    out = rows[["element", "web_name", "team_name", "position", "price", "event", "opp_name", "was_home",
                "avail", "p_play", "pts_if_play", "xpts_model", "elite_adj", "xpts", "cap_bonus",
                "exp_mins", "exp_xg", "exp_xa", "exp_cs", "opp_def_weak", "opp_att_str",
                "exp_team_goals", "exp_team_conceded"]]
    db = connect()
    out.to_sql("xpts", db, if_exists="replace", index=False)
    db.close()
    report(out, gw)


def report(out, gw):
    show = ["web_name", "team_name", "price"]
    nxt = (out[out["event"] == gw].groupby(["element", "position"] + show, as_index=False)
             .agg(opp=("opp_name", ", ".join), p_play=("p_play", "mean"), model=("xpts_model", "sum"),
                  elite=("elite_adj", "sum"), xpts=("xpts", "sum"), cap_bonus=("cap_bonus", "max")))
    print(f"\n=== Predicted points GW{gw} (model + top-100 adjustment) ===")
    for pos in ["GKP", "DEF", "MID", "FWD"]:
        top = nxt[nxt["position"] == pos].nlargest(8, "xpts")
        print(f"\n{pos}:")
        print(top[show + ["opp", "p_play", "model", "elite", "xpts"]].round(2).to_string(index=False))

    nxt["captain_score"] = nxt["xpts"] + nxt["cap_bonus"]
    print(f"\nCaptain ranking GW{gw}:")
    print(nxt.nlargest(5, "captain_score")[show + ["xpts", "cap_bonus", "captain_score"]]
          .round(2).to_string(index=False))

    tot = out.groupby(["element", "position"] + show, as_index=False)["xpts"].sum()
    tot["xpts_per_m"] = tot["xpts"] / tot["price"]
    print(f"\n=== Best over GW{gw}-{gw + HORIZON - 1} ===")
    print(tot.nlargest(20, "xpts")[show + ["position", "xpts", "xpts_per_m"]].round(2).to_string(index=False))


if __name__ == "__main__":
    run()
