"""Does MINT hold up? Compares it with raw EPA, fantasy points and ablations.

    .venv/bin/python scripts/validate_mint.py

1. Repeatability: correlation of per-game value with the same player's next
   season (8+ games in both), overall and for players who changed teams.
2. Team forecast: how well last season's per-game values of the players who
   actually played predict a team's points per game this season.
   Scored leave-one-season-out, so no season helps predict itself.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app" / "utils"))
import mint  # noqa: E402

RNG = np.random.default_rng(7)


def repeat(o, m, movers=False, pos=None):
    d = o[o["games"] >= 8]
    if pos:
        d = d[d["position"] == pos]
    n = d[["player_id", "season", "team", m]].assign(season=d["season"] - 1)
    j = d.merge(n, on=["player_id", "season"], suffixes=("", "_n"))
    if movers:
        j = j[j["team"] != j["team_n"]]
    if not pos:                                  # within-position only
        for c in (m, m + "_n"):
            g = j.groupby("position")[c]
            j[c] = (j[c] - g.transform("mean")) / g.transform("std")
    return j[m].corr(j[m + "_n"]), len(j)


def team_table(o, w, sched, metrics):
    g = sched[(sched["game_type"] == "REG") & sched["home_score"].notna()]
    pts = pd.concat([
        pd.DataFrame(dict(season=g.season, team=g.home_team, p=g.home_score)),
        pd.DataFrame(dict(season=g.season, team=g.away_team, p=g.away_score))])
    t = pts.groupby(["season", "team"])["p"].agg(["mean", "size"]).reset_index()
    t.columns = ["season", "team", "ppg", "tg"]
    used = w[(w["n_pass"] + w["n_rec"] + w["n_rush"]) > 0]
    # A QB "game" counts by his share of the team's dropbacks.
    used = used.assign(share=np.where(
        used["position"] == "QB", used["n_pass"] / used.groupby(
            ["season", "week", "recent_team"])["n_pass"].transform("sum").clip(lower=1), 1.0))
    ros = used.groupby(["season", "recent_team", "player_id"])["share"].sum().reset_index()
    prev = o[["player_id", "season", "games"] + metrics].assign(season=o["season"] + 1)
    prev[metrics] = prev[metrics].mul(prev["games"] / (prev["games"] + 2), axis=0)
    ros = ros.merge(prev, on=["player_id", "season"], how="left").fillna(0)
    for m in metrics:
        ros[m] *= ros["share"]
    s = ros.groupby(["season", "recent_team"])[metrics].sum().reset_index()
    t = t.merge(s, left_on=["season", "team"], right_on=["season", "recent_team"])
    for m in metrics:
        t[m] /= t["tg"]
    last = t[["season", "team", "ppg"]].assign(season=t["season"] + 1).rename(columns={"ppg": "last_ppg"})
    return t.merge(last, on=["season", "team"], how="inner")


def loso(t, cols):
    d = t.copy()
    for c in cols + ["ppg"]:
        d[c] = d[c] - d.groupby("season")[c].transform("mean")
    err = pd.Series(0.0, index=d.index)
    for s in d["season"].unique():
        a, b = d[d["season"] != s], d[d["season"] == s]
        k = np.linalg.lstsq(a[cols].to_numpy(), a["ppg"].to_numpy(), rcond=None)[0]
        err[b.index] = b["ppg"] - b[cols].to_numpy() @ k
    return 1 - (err**2).sum() / (d["ppg"] ** 2).sum(), err**2


def main():
    weekly = pd.read_csv(ROOT / "data/raw/weekly.csv", low_memory=False)
    sched = pd.read_csv(ROOT / "data/raw/schedules.csv")
    w = mint._prep(weekly)
    o, info = mint.build_mint(weekly, sched)
    raw = [c for c in o if c.startswith("raw_")]
    o["epa_pg"] = o[raw].fillna(0).sum(axis=1) / o["games"]
    o["ppr_pg"] = o["ppr"] / o["games"]
    ids = ["season", "player_id"]
    for name, kw in {"no_credit_pg": dict(credit=False),
                     "epa_only_pg": dict(blend=dict(rec=1, rush=1)),
                     }.items():
        a, _ = mint.build_mint(weekly, sched, **kw)
        o = o.merge(a[ids + ["mint_pg"]].rename(columns={"mint_pg": name}), on=ids)
    ms = ["mint_pg", "no_credit_pg", "epa_only_pg", "epa_pg", "ppr_pg"]
    print("1. REPEATABILITY (r with next season)")
    rows = []
    for m in ms:
        r = {"metric": m, "all": repeat(o, m)[0], "movers": repeat(o, m, True)[0]}
        r.update({p: repeat(o, m, pos=p)[0] for p in mint.POS})
        rows.append(r)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("pairs:", repeat(o, ms[0])[1], "movers:", repeat(o, ms[0], True)[1])

    o["tgt_pg"] = o["n_rec"].fillna(0) / o["games"]
    for c in ("pass", "rec", "rush"):
        o["m_" + c] = o["value_" + c] / o["games"]
    t = team_table(o, w, sched, ms + ["tgt_pg", "m_pass", "m_rec", "m_rush"])
    print("\n2. TEAM FORECAST (out-of-sample R2 for points per game), team-seasons:", len(t))
    base = None
    for cols in [[m] for m in ms] + [["last_ppg"], ["mint_pg", "last_ppg"], ["mint_pg", "epa_pg"],
                                     ["mint_pg", "ppr_pg"], ["mint_pg", "tgt_pg"], ["m_pass", "m_rec", "m_rush"]]:
        r2, e = loso(t, cols)
        base = e if base is None else base
        dif = (e - base).to_numpy()
        bs = [dif[RNG.integers(0, len(dif), len(dif))].mean() for _ in range(2000)]
        print(f"  {'+'.join(cols):28s} R2={r2:6.3f}   P(worse than MINT)={np.mean(np.array(bs) > 0):.2f}")
    d = t - t.groupby("season").transform("mean", numeric_only=True) if False else t
    X = np.column_stack([np.ones(len(d)), d[["m_pass", "m_rec", "m_rush"]]])
    k, *_ = np.linalg.lstsq(X, d["ppg"], rcond=None)
    print("  points per MINT point by channel (pass, rec, rush):", k[1:].round(2))


if __name__ == "__main__":
    main()
