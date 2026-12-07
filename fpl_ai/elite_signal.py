"""Top-100 adjustment on top of the ML model.

The ML model already learns from the whole crowd (overall ownership and transfers, 3 seasons of history).
This layer adds what the current top 100 managers are doing:
  - start_frac: share of the top 100 starting the player last gameweek
  - net_frac:   their net transfers in (in minus out) / 100
  - cap_frac:   share who captained him (used only for the captaincy choice)

How much each signal is worth is LEARNED from your own logged predictions: every run saves the model's
pre-deadline prediction and the elite signals for the coming gameweek. Once those gameweeks are played,
we fit   actual points - model points  ~  start_frac + net_frac.
Until enough gameweeks are logged, the learned weights are blended with a conservative prior.

Why not learn from the top 100's past picks directly? Today's top 100 are top 100 partly *because* their
past picks scored. Training on those picks would overstate how much following them helps. Logging the
signal before each deadline avoids that bias.
"""
import json

import numpy as np
import pandas as pd

from fpl_ai.fetch import connect

PRIOR = {"start_frac": 0.6, "net_frac": 3.0}   # xPts per unit: +0.6 if all 100 start him; +0.3 per 10 net buys
CAP_BONUS = 1.0                                # extra captain value if all 100 captain him
DECAY = [1.0, 0.7, 0.5, 0.35, 0.25]            # elite signal fades over the planning horizon
SHRINK_K = 4                                   # logged gameweeks before learned weights count as much as the prior
MIN_P_PLAY = 0.3
SIGNALS = list(PRIOR)
WEIGHTS_FILE = "data/elite_weights.json"


def elite_features(gw):
    """Elite signals for gameweek gw, from the top 100's squads in gw-1 (the newest visible)."""
    db = connect()
    try:
        s = pd.read_sql("SELECT * FROM elite_summary WHERE gw = ?", db, params=(gw - 1,))
    except Exception:
        s = pd.DataFrame()
    db.close()
    if s.empty:
        print(f"! No top-100 data for GW{gw - 1}. Run `python -m fpl_ai.elite` first. Using model only.")
        return pd.DataFrame(columns=["element", "own_frac", "start_frac", "cap_frac", "net_frac"])
    owned = s[s["owners"] > 0].iloc[0]
    n = round(owned["owners"] * 100 / owned["own_pct"])          # number of managers in the sample
    return pd.DataFrame({"element": s["element"], "own_frac": s["owners"] / n, "start_frac": s["starters"] / n,
                         "cap_frac": s["captains"] / n, "net_frac": s["net_transfers"] / n})


def learn_weights():
    """Fit how much the elite signals explain what the model missed, on logged past gameweeks."""
    db = connect()
    try:
        log = pd.read_sql("SELECT * FROM xpts_log", db)
        actual = pd.read_sql("SELECT element, round AS gw, SUM(total_points) AS actual "
                             "FROM player_history GROUP BY element, round", db)
    except Exception:
        log = pd.DataFrame()
    db.close()

    learned, n_gw, n_rows = None, 0, 0
    if not log.empty:
        d = log.merge(actual, on=["element", "gw"])
        d = d[d["p_play"] >= MIN_P_PLAY]
        n_gw, n_rows = d["gw"].nunique(), len(d)
        if n_gw >= 2:
            from sklearn.linear_model import Ridge
            r = Ridge(alpha=5.0).fit(d[SIGNALS], d["actual"] - d["xpts_model"])
            learned = dict(zip(SIGNALS, r.coef_))

    w = n_gw / (n_gw + SHRINK_K)
    coef = {}
    for k in SIGNALS:
        est = learned[k] if learned else PRIOR[k]
        coef[k] = float(np.clip(w * est + (1 - w) * PRIOR[k], -2 * abs(PRIOR[k]), 3 * abs(PRIOR[k])))
    info = {"gameweeks_logged": n_gw, "rows": n_rows, "learned_weight": round(w, 2),
            "learned": learned, "prior": PRIOR, "used": coef}
    with open(WEIGHTS_FILE, "w") as f:
        json.dump(info, f, indent=2, default=float)
    return coef, info


def log_predictions(rows, gw):
    """Save this run's pre-deadline prediction for gw, so it can be scored once gw is played."""
    nxt = (rows[rows["event"] == gw].groupby("element")
             .agg(xpts_model=("xpts_model", "sum"), p_play=("p_play", "mean"),
                  **{k: (k, "first") for k in SIGNALS + ["cap_frac"]})
             .reset_index().assign(gw=gw, logged_at=pd.Timestamp.now(tz="UTC").isoformat()))
    db = connect()
    db.execute("CREATE TABLE IF NOT EXISTS xpts_log (gw INT, element INT, xpts_model REAL, p_play REAL, "
               "start_frac REAL, net_frac REAL, cap_frac REAL, logged_at TEXT)")
    db.execute("DELETE FROM xpts_log WHERE gw = ?", (gw,))
    nxt[["gw", "element", "xpts_model", "p_play", "start_frac", "net_frac", "cap_frac", "logged_at"]] \
        .to_sql("xpts_log", db, if_exists="append", index=False)
    db.commit()
    db.close()


def apply_elite(rows, gw):
    feats = elite_features(gw)
    rows = rows.merge(feats, on="element", how="left")
    for c in ["own_frac", "start_frac", "cap_frac", "net_frac"]:
        rows[c] = rows[c].fillna(0.0)

    coef, info = learn_weights()
    ahead = (rows["event"] - gw).clip(0, len(DECAY) - 1).astype(int)
    decay = np.asarray(DECAY)[ahead]
    signal = sum(coef[k] * rows[k] for k in SIGNALS)
    rows["elite_adj"] = signal * decay * rows["avail"]          # no boost for unavailable players
    rows["xpts"] = (rows["xpts_model"] + rows["elite_adj"]).clip(lower=0)
    rows["cap_bonus"] = np.where(rows["event"] == gw, CAP_BONUS * rows["cap_frac"], 0.0)

    log_predictions(rows, gw)
    print(f"\nTop-100 weights: start {coef['start_frac']:+.2f}, net transfers {coef['net_frac']:+.2f} "
          f"({info['gameweeks_logged']} gameweeks learned, {info['learned_weight']:.0%} learned / "
          f"{1 - info['learned_weight']:.0%} prior)")
    return rows
