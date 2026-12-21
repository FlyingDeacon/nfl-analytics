"""MINT Classic: a season-total version of MINT for QBs before 1999.

There is no play-by-play before 1999 in our data, so MINT Classic works from a
QB's season line (NFL.com) instead of every snap:

1. Box-score points. A regression fitted on 1999-2025 QB seasons turns a line
   (attempts, completions, yards, TDs, INTs, sacks, sack yards; carries, rush
   yards, rush TDs) into the expected points it usually adds.
2. Missing sacks. Sack counts exist from 1968 on. For 1947-1967 only yards lost
   to sacks were kept, so counts are estimated from those yards; before 1947
   there is no sack record and the model without sack terms is used.
3. Era. Each season's rate is centred on that season's league average (the top
   50 passers), so a 1950s line is judged against 1950s passers.
4. Replacement. As in MINT: the average rate of passers ranked below the
   league's starting jobs (one per team, from the team count that season).
5. Shrinkage. A rate is pulled toward average by sample size, by the same
   signal-to-noise ratio MINT's model estimated for modern QBs.
6. Calibration. Steps 1-5 are run on 1999-2025 too, and a single scale factor
   maps them onto real MINT, so Classic and Modern share one points scale.

Not covered: receivers and opponents (no play-level data), fumbles (NFL.com
gives total fumbles, not lost ones), and the down/distance context EPA uses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PASS_X = ["att", "cmp", "yds", "td", "int", "sk", "sky"]
PASS_X_NOSACK = ["att", "cmp", "yds", "td", "int"]
RUSH_X = ["car", "ryds", "rtd"]
SHRINK_K = 255.0   # dropbacks; MINT's modern noise/player variance ratio (1.437^2 / 0.09^2)

# Teams in the leagues NFL.com counts that season (NFL, plus AFL 1960-69 and
# AAFC 1946-49), i.e. starting QB jobs. Close enough for a replacement line.
TEAMS = {**{y: 8 for y in range(1932, 1933)}, **{y: 10 for y in range(1933, 1943)},
         1943: 8, 1944: 10, 1945: 10, **{y: 18 for y in range(1946, 1950)},
         1950: 13, **{y: 12 for y in range(1951, 1960)}, 1960: 21,
         **{y: 22 for y in range(1961, 1966)}, 1966: 24, 1967: 25, 1968: 26, 1969: 26,
         **{y: 26 for y in range(1970, 1976)}, **{y: 28 for y in range(1976, 1995)},
         **{y: 30 for y in range(1995, 1999)}, **{y: 32 for y in range(1999, 2100)}}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.replace("t", ""), errors="coerce").fillna(0.0)


# ── Inputs ───────────────────────────────────────────────────────────────────
def modern_lines(history: pd.DataFrame, weekly: pd.DataFrame | None = None) -> pd.DataFrame:
    """1999+ QB season lines in Classic's shape, plus their real EPA."""
    w = history if weekly is None else pd.concat(
        [history, weekly[weekly["season"] > history["season"].max()]], ignore_index=True)
    w = w[(w["season_type"] == "REG") & (w["position"] == "QB")]
    g = w.groupby(["season", "player_id"]).agg(
        player=("player_display_name", "last"), team=("recent_team", "last"),
        games=("week", "nunique"),
        att=("attempts", "sum"), cmp=("completions", "sum"), yds=("passing_yards", "sum"),
        td=("passing_tds", "sum"), int=("interceptions", "sum"), sk=("sacks", "sum"),
        sky=("sack_yards", "sum"), car=("carries", "sum"), ryds=("rushing_yards", "sum"),
        rtd=("rushing_tds", "sum"), pass_epa=("passing_epa", "sum"),
        rush_epa=("rushing_epa", "sum")).reset_index()
    return g[g["att"] > 0]


def classic_lines(raw_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(QB season lines from career pages, season top-50 passing lines), pre-1999."""
    d = Path(raw_dir) / "nflcom_history"
    lead = pd.read_csv(d / "season_passing_leaders.csv")
    lead = pd.DataFrame(dict(
        season=lead["season"], slug=lead["slug"], player=lead["Player"],
        att=_num(lead["Att"]), cmp=_num(lead["Cmp"]), yds=_num(lead["Pass Yds"]),
        td=_num(lead["TD"]), int=_num(lead["INT"]), sk=_num(lead["Sck"]),
        sky=-_num(lead["SckY"]).abs()))     # nflverse stores yards lost as negative
    p = pd.read_csv(d / "qb_career_passing.csv")
    p = pd.DataFrame(dict(
        slug=p["slug"], season=_num(p["YEAR"]).astype(int), team=p["TEAM"], games=_num(p["G"]),
        att=_num(p["ATT"]), cmp=_num(p["COMP"]), yds=_num(p["YDS"]), td=_num(p["TD"]),
        int=_num(p["INT"]), sk=_num(p["SCK"]), sky=-_num(p["SCKY"]).abs()))
    r = pd.read_csv(d / "qb_career_rushing.csv")
    r = pd.DataFrame(dict(slug=r["slug"], season=_num(r["YEAR"]).astype(int), car=_num(r["ATT"]),
                          ryds=_num(r["YDS"]), rtd=_num(r["TD"])))
    # A season split between teams is two rows; keep the last team, sum the rest.
    agg = {c: "sum" for c in ["games", "att", "cmp", "yds", "td", "int", "sk", "sky"]}
    p = p.groupby(["slug", "season"]).agg({**agg, "team": "last"}).reset_index()
    r = r.groupby(["slug", "season"])[["car", "ryds", "rtd"]].sum().reset_index()
    q = p.merge(r, on=["slug", "season"], how="left").fillna({"car": 0, "ryds": 0, "rtd": 0})
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from collect_nflcom_history import wanted_slugs
    raw_lead = pd.read_csv(d / "season_passing_leaders.csv")
    # Career pages start in 1950, and some carry no table at all, so any
    # (passer, season) the career pages lack comes from the leaderboards.
    have = pd.MultiIndex.from_frame(q[["slug", "season"]])
    cand = lead[lead["slug"].isin(wanted_slugs(raw_lead))]
    fb = cand[~pd.MultiIndex.from_frame(cand[["slug", "season"]]).isin(have)]
    fb = fb.drop(columns="player").assign(
        team="—", games=np.nan, car=0.0, ryds=0.0, rtd=0.0, no_career=True)
    q = pd.concat([q.assign(no_career=False), fb], ignore_index=True)
    names = lead.drop_duplicates("slug").set_index("slug")["player"]
    q["player"] = q["slug"].map(names).fillna(q["slug"].str.replace("-", " ").str.title())
    q = q[(q["season"] < 1999) & (q["att"] > 0)]
    return q, lead[lead["season"] < 1999]


# ── Model ────────────────────────────────────────────────────────────────────
def _fit(df: pd.DataFrame, xs: list[str], y: str) -> np.ndarray:
    X = np.column_stack([df[c].to_numpy(float) for c in xs])
    return np.linalg.lstsq(X, df[y].to_numpy(float), rcond=None)[0]


def fit_box(modern: pd.DataFrame) -> dict:
    """Season-level box-score -> EPA weights, fitted on 1999+ QBs."""
    return {"pass": _fit(modern, PASS_X, "pass_epa").tolist(),
            "pass_nosack": _fit(modern, PASS_X_NOSACK, "pass_epa").tolist(),
            "rush": _fit(modern, RUSH_X, "rush_epa").tolist(),
            "yds_per_sack": float(modern["sky"].sum() / modern["sk"].sum())}   # negative, like sky


def _fill_sacks(df: pd.DataFrame, yps: float) -> pd.DataFrame:
    """Sack counts from yards lost (1947-67); flag seasons with no sack record."""
    df = df.copy()
    # Per line: a count if there is one; else estimate it from yards lost; a
    # season where nobody has yards lost (pre-1947) has no sack record.
    season_has_sky = df.groupby("season")["sky"].transform(lambda v: (v != 0).any())
    est = (df["sk"] <= 0) & (df["sky"] != 0)
    df.loc[est, "sk"] = df.loc[est, "sky"] / yps
    df["sack_data"] = np.where(est, "estimated",
                               np.where(df["sk"] > 0, "counted",
                                        np.where(season_has_sky, "counted", "none")))
    return df


def _points(df: pd.DataFrame, box: dict) -> pd.DataFrame:
    df = df.copy()
    full = df[PASS_X].to_numpy(float) @ np.array(box["pass"])
    nos = df[PASS_X_NOSACK].to_numpy(float) @ np.array(box["pass_nosack"])
    df["pass_pts"] = np.where(df["sack_data"] == "none", nos, full)
    df["db"] = df["att"] + np.where(df["sack_data"] == "none", 0, df["sk"])
    df["rush_pts"] = df[RUSH_X].to_numpy(float) @ np.array(box["rush"]) if "car" in df else 0.0
    return df


def raw_classic(q: pd.DataFrame, league: pd.DataFrame, box: dict, qb_rush: pd.DataFrame) -> pd.DataFrame:
    """Steps 1-5: points above replacement before the modern calibration."""
    q, league = _points(q, box), _points(league.assign(car=0, ryds=0, rtd=0), box)
    league["rate"] = league["pass_pts"] / league["db"].clip(lower=1)
    avg = league.groupby("season").apply(lambda g: np.average(g["rate"], weights=g["db"]))
    league["c"] = league["rate"] - league["season"].map(avg)
    league["rank"] = league.groupby("season")["db"].rank(ascending=False, method="first")
    bench = league[league["rank"] > league["season"].map(TEAMS)]
    repl = np.average(bench["c"], weights=bench["db"])
    # Rushing, centred on the average QB carry that season (from QB rows).
    qr = qb_rush.assign(rr=qb_rush["rush_pts"] / qb_rush["car"].clip(lower=1))
    ravg = qr[qr["car"] > 0].groupby("season").apply(lambda g: np.average(g["rr"], weights=g["car"]))
    q["rate"] = q["pass_pts"] / q["db"].clip(lower=1) - q["season"].map(avg)
    shrink = q["db"] / (q["db"] + SHRINK_K)
    q["rate_s"] = q["rate"] * shrink
    q["rush_rate"] = (q["rush_pts"] / q["car"].clip(lower=1) - q["season"].map(ravg).fillna(0)) \
        * q["car"] / (q["car"] + SHRINK_K)
    q["raw"] = q["db"] * (q["rate_s"] - repl * shrink) + q["car"] * q["rush_rate"].where(q["car"] > 0, 0)
    q["above_avg_raw"] = q["db"] * q["rate_s"] + q["car"] * q["rush_rate"].where(q["car"] > 0, 0)
    return q


def build_classic(raw_dir, derived_dir, history: pd.DataFrame, weekly: pd.DataFrame,
                  modern_mint: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """MINT Classic for every collected pre-1999 QB season, on MINT's scale."""
    modern = _fill_sacks(modern_lines(history, weekly).assign(sack_data="counted"), 1)
    modern["sack_data"] = "counted"
    box = fit_box(modern)
    # League tables for modern seasons: top 50 passers by yards, as NFL.com shows.
    mleague = modern.sort_values("yds", ascending=False).groupby("season").head(50)
    mraw = raw_classic(modern, mleague, box, _points(modern, box))
    # Calibrate on QB seasons with real MINT.
    m = mraw.merge(modern_mint[["season", "player_id", "mint"]], on=["season", "player_id"])
    m = m[m["att"] >= 100]
    scale = float((m["raw"] * m["mint"]).sum() / (m["raw"] ** 2).sum())
    r = float(np.corrcoef(m["raw"], m["mint"])[0, 1])
    q, league = classic_lines(raw_dir)
    q, league = _fill_sacks(q, box["yds_per_sack"]), _fill_sacks(league, box["yds_per_sack"])
    out = raw_classic(q, league, box, _points(q, box))
    out["mint"] = out["raw"] * scale
    out["above_avg"] = out["above_avg_raw"] * scale
    out["epa_db"] = out["rate_s"] * scale       # points per dropback vs average, MINT scale
    info = {"scale": scale, "r_modern": r, "n_modern": int(len(m)),
            "yds_per_sack": box["yds_per_sack"]}
    keep = ["season", "slug", "player", "team", "games", "att", "cmp", "yds", "td", "int",
            "sk", "sack_data", "no_career", "car", "ryds", "rtd", "db", "epa_db", "above_avg", "mint"]
    out = out[keep].sort_values("mint", ascending=False)
    der = Path(derived_dir)
    out.to_parquet(der / "mint_classic.parquet", index=False)
    (der / "mint_classic.json").write_text(json.dumps(info, indent=1))
    return out, info
