"""Refresh the 2026 schedule and 2026 depth charts from nflverse.

Two independent updates, both writing into data/raw/ in the exact schemas the
Streamlit pages already consume:

  1. schedules.csv  — append the 2026 season games (Schedule page).
  2. depth_charts.csv — rebuild the custom offense/defense depth chart from the
     latest 2026 nflverse snapshot (reflects offseason moves), with 2025
     regular-season GP + PPR points merged in (Team Profile page).
  3. weekly.csv — append the in-progress 2026 player game logs, which is what
     next year's retrain and the big-board grading will be measured against.

Sources (nflverse-data / nfldata):
  - https://github.com/nflverse/nfldata/raw/master/data/games.csv
  - https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_2026.csv
  - https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_2026.csv

Run:  .venv/bin/python scripts/update_2026_data.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

GAMES_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
DEPTH_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "depth_charts/depth_charts_2026.csv"
)

SEASON = 2026

# Legacy → canonical abbreviations (mirror data_loader.ABBR_MAP + WSH).
ABBR_MAP = {"LA": "LAR", "STL": "LAR", "OAK": "LV", "SD": "LAC", "WSH": "WAS"}


def _norm_abbr(s: pd.Series) -> pd.Series:
    return s.map(lambda x: ABBR_MAP.get(str(x).strip(), str(x).strip()) if pd.notna(x) else x)


def _normalize_name(name: str) -> str:
    name = str(name).lower().strip()
    name = re.sub(r"\s+(jr\.?|sr\.?|ii|iii|iv)$", "", name)
    name = re.sub(r"[.\-']", "", name)
    return re.sub(r"\s+", " ", name).strip()


# ── 1. Schedule ──────────────────────────────────────────────────────────────
def update_schedule() -> None:
    path = RAW / "schedules.csv"
    existing = pd.read_csv(path, low_memory=False)
    existing.columns = [c.lower().strip() for c in existing.columns]

    games = pd.read_csv(GAMES_URL, low_memory=False)
    games.columns = [c.lower().strip() for c in games.columns]

    new = games[games["season"] == SEASON].copy()
    # Keep only the columns the existing file already has, in the same order.
    cols = [c for c in existing.columns if c in new.columns]
    new = new[cols]

    # Drop any prior 2026 rows (idempotent) then append the fresh ones.
    kept = existing[existing["season"] != SEASON]
    out = pd.concat([kept, new], ignore_index=True)
    out.to_csv(path, index=False)
    print(f"schedules.csv: +{len(new)} games for {SEASON} "
          f"(total {len(out)} rows, seasons "
          f"{int(out['season'].min())}–{int(out['season'].max())})")


# ── 2. Depth chart ───────────────────────────────────────────────────────────
OFF_POS = {"QB", "RB", "WR", "TE"}
DL_POS = {"LDE", "RDE", "NT", "LDT", "RDT", "DE", "DT"}
LB_POS = {"WLB", "SLB", "MLB", "LILB", "RILB", "LOLB", "ROLB", "ILB", "OLB", "LB"}
DB_POS = {"LCB", "RCB", "NB", "SS", "FS", "CB", "S", "DB"}


def _season_stats() -> pd.DataFrame:
    """2025 regular-season GP + PPR points, keyed by gsis id and normalized name."""
    w = pd.read_csv(RAW / "weekly.csv", low_memory=False)
    w.columns = [c.lower().strip() for c in w.columns]
    w = w[w["season"] == 2025]
    if "season_type" in w.columns:
        w = w[w["season_type"] == "REG"]
    g = w.groupby(["player_id", "player_display_name"]).agg(
        GP=("week", "nunique"),
        fantasy_pts=("fantasy_points_ppr", "sum"),
    ).reset_index()
    g["fantasy_pts"] = g["fantasy_pts"].round(1)
    g["_key"] = g["player_display_name"].map(_normalize_name)
    by_id = g[["player_id", "GP", "fantasy_pts"]].rename(columns={"player_id": "gsis_id"})
    by_name = g[["_key", "GP", "fantasy_pts"]].drop_duplicates("_key", keep=False)
    return by_id, by_name


def update_depth_chart() -> None:
    dc = pd.read_csv(DEPTH_URL, low_memory=False)
    dc["dt"] = pd.to_datetime(dc["dt"])
    # Latest snapshot per team.
    snap = dc[dc["dt"] == dc.groupby("team")["dt"].transform("max")].copy()
    snap = snap.dropna(subset=["player_name"])
    snap["team"] = _norm_abbr(snap["team"])

    rows = []
    for team, tdf in snap.groupby("team"):
        # Offense: QB/RB/WR/TE, depth_order = pos_rank within position.
        off = tdf[(tdf["pos_grp"] == "3WR 1TE") & (tdf["pos_abb"].isin(OFF_POS))]
        for _, r in off.iterrows():
            rows.append((team, r["pos_abb"], int(r["pos_rank"]),
                         r["player_name"], r["gsis_id"], "offense"))

        # Defense: collapse detailed positions into DL / LB / DB buckets.
        dfn = tdf[tdf["pos_grp"].isin(["Base 3-4 D", "Base 4-3 D"])]
        for bucket, pos_set in (("DL", DL_POS), ("LB", LB_POS), ("DB", DB_POS)):
            b = dfn[dfn["pos_abb"].isin(pos_set)].sort_values(["pos_rank", "pos_slot"])
            for order, (_, r) in enumerate(b.iterrows(), start=1):
                rows.append((team, bucket, order, r["player_name"], r["gsis_id"], "defense"))

    out = pd.DataFrame(rows, columns=["team", "position", "depth_order",
                                      "player_name", "gsis_id", "side"])
    out["season"] = SEASON
    out["jersey_number"] = 0

    # Merge 2025 stats on gsis id (robust to nicknames / team changes),
    # then fill any id-less gaps by normalized name.
    by_id, by_name = _season_stats()
    out = out.merge(by_id, on="gsis_id", how="left")
    miss = out["GP"].isna()
    if miss.any():
        fill = out.loc[miss, ["player_name"]].assign(
            _key=out.loc[miss, "player_name"].map(_normalize_name)
        ).merge(by_name, on="_key", how="left")
        out.loc[miss, "GP"] = fill["GP"].values
        out.loc[miss, "fantasy_pts"] = fill["fantasy_pts"].values
    out["GP"] = out["GP"].fillna(0).astype(int)
    out["fantasy_pts"] = out["fantasy_pts"].fillna(0.0)

    out = out[["team", "season", "position", "depth_order", "player_name",
               "gsis_id", "jersey_number", "side", "GP", "fantasy_pts"]]
    out = out.sort_values(["team", "side", "position", "depth_order"]).reset_index(drop=True)
    out.to_csv(RAW / "depth_charts.csv", index=False)
    print(f"depth_charts.csv: rebuilt for {SEASON} — {len(out)} rows, "
          f"{out['team'].nunique()} teams "
          f"(offense {int((out['side'] == 'offense').sum())}, "
          f"defense {int((out['side'] == 'defense').sum())})")


# ── 3. Defensive box stats ───────────────────────────────────────────────────
DEF_STATS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "stats_player/stats_player_week_2025.csv"
)

DEF_COLS = [
    "player_id", "player_display_name", "position", "team", "week",
    "def_tackles_solo", "def_tackle_assists", "def_tackles_for_loss",
    "def_fumbles_forced", "def_sacks", "def_qb_hits", "def_interceptions",
    "def_pass_defended", "def_tds", "def_fumble_recovery_opp",
]


def update_def_stats() -> None:
    """Save 2025 regular-season per-defender box stats for the record model."""
    df = pd.read_csv(DEF_STATS_URL, low_memory=False)
    df.columns = [c.lower().strip() for c in df.columns]
    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"]
    for c in DEF_COLS:
        if c not in df.columns:
            df[c] = 0
    out = df[DEF_COLS].copy()
    # Keep only rows with any defensive production.
    stat_cols = [c for c in DEF_COLS if c.startswith("def_")]
    out = out[out[stat_cols].fillna(0).abs().sum(axis=1) > 0]
    out["team"] = _norm_abbr(out["team"])
    out.to_csv(RAW / "weekly_def.csv", index=False)
    print(f"weekly_def.csv: {len(out)} defender-weeks, "
          f"{out['player_id'].nunique()} defenders")


# ── 4. Headshots ─────────────────────────────────────────────────────────────
ROSTER_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    f"rosters/roster_{SEASON}.csv"
)


def update_headshots() -> None:
    """Save current-season headshots and jersey numbers keyed by gsis id.

    The app previously read headshot_url straight out of weekly.csv, which only
    runs through 2025 — so every picture was the last one taken before a player's
    most recent logged game. Players who changed teams in the offseason showed up
    in their old uniform, and rookies with no NFL snaps had no picture at all.
    The roster release is keyed to the current season and carries both.
    """
    df = pd.read_csv(ROSTER_URL, low_memory=False)
    df = df.dropna(subset=["headshot_url", "gsis_id"])
    # Weekly roster rows: keep each player's latest, which is his current club.
    if "week" in df.columns:
        df = df.sort_values("week")
    out = (df.groupby("gsis_id")
             .agg(player_name=("full_name", "last"),
                  team=("team", "last"),
                  position=("position", "last"),
                  headshot_url=("headshot_url", "last"),
                  jersey_number=("jersey_number", "last"))
             .reset_index())
    out["team"] = _norm_abbr(out["team"])
    out["season"] = SEASON
    # Jersey numbers print as the "No." on the back of each player card
    out["jersey_number"] = pd.to_numeric(out["jersey_number"], errors="coerce").astype("Int64")
    out = out[["gsis_id", "season", "player_name", "team", "position", "headshot_url",
               "jersey_number"]]
    out = out.sort_values("player_name").reset_index(drop=True)
    out.to_csv(RAW / "headshots.csv", index=False)
    print(f"headshots.csv: {len(out)} players for {SEASON}")


# ── 5. Weekly player logs ────────────────────────────────────────────────────
WEEKLY_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    f"stats_player/stats_player_week_{SEASON}.csv"
)

# The release renamed four columns that weekly.csv still carries under their old
# names. `passing_interceptions` matters most: as `interceptions` it is a live QB
# model feature (model.projection.POSITION_FEATURES), so dropping the rename
# would feed the 2027 retrain a column of zeros for QB picks.
WEEKLY_RENAMES = {
    "team": "recent_team",
    "passing_interceptions": "interceptions",
    "sacks_suffered": "sacks",
    "sack_yards_lost": "sack_yards",
}


def update_weekly() -> None:
    """Append the in-progress SEASON player game logs to weekly.csv.

    This is the raw material for next year's retrain and for grading the frozen
    big board in data/snapshots/, neither of which can be reconstructed later —
    the nflverse release is a live file, so the only record of what a season
    looked like is the copy taken from it.

    Safe to run mid-season and repeatedly: SEASON's rows are dropped and
    replaced wholesale, so a re-run after Week 9 corrects Week 8's stat
    revisions rather than double-counting them.

    Note this moves numbers on every page that reads weekly.csv. The Fantasy
    Predictions board is deliberately insulated — it cuts to seasons before
    PREDICTION_YEAR — but player and team pages will start showing SEASON.
    """
    path = RAW / "weekly.csv"
    existing = pd.read_csv(path, low_memory=False)
    existing.columns = [c.lower().strip() for c in existing.columns]

    src = pd.read_csv(WEEKLY_URL, low_memory=False)
    src.columns = [c.lower().strip() for c in src.columns]
    src = src.rename(columns=WEEKLY_RENAMES)
    src = src[src["season"] == SEASON].copy()
    if src.empty:
        print(f"weekly.csv: no {SEASON} rows upstream yet, left unchanged")
        return

    for c in ("recent_team", "opponent_team"):
        if c in src.columns:
            src[c] = _norm_abbr(src[c])

    # Match weekly.csv's schema exactly, in order. Anything the release no
    # longer publishes is written empty rather than omitted, so the column
    # layout stays stable for every existing reader.
    missing = [c for c in existing.columns if c not in src.columns]
    for c in missing:
        src[c] = pd.NA
    new = src[list(existing.columns)]

    kept = existing[existing["season"] != SEASON]
    out = pd.concat([kept, new], ignore_index=True)
    out.to_csv(path, index=False)

    weeks = sorted(new["week"].dropna().unique().astype(int))
    print(f"weekly.csv: +{len(new)} player-weeks for {SEASON} "
          f"(weeks {weeks[0]}–{weeks[-1]}, total {len(out)} rows)"
          + (f"; empty columns: {', '.join(missing)}" if missing else ""))


PBP_URL = ("https://github.com/nflverse/nflverse-data/releases/download/"
           "pbp/play_by_play_{yr}.parquet")

# The receiver as play-by-play text names him: "pass incomplete short left to
# 83-E.Edwards", "pass intended for 85-D.Tyree INTERCEPTED", "pass to 11-L.Fitzgerald".
_TARGET_RE = re.compile(
    r"pass (?:incomplete )?(?:(?:short|deep) )?(?:(?:left|right|middle) )?(?:to|intended for) "
    r"(\d{1,2})-([A-Za-z][A-Za-z'.\-]*[A-Za-z])")


def _pbp_receiving(yr: int) -> pd.DataFrame:
    """Targets and receiving EPA per player-game, rebuilt from nflverse play-by-play.

    For 2003-2008 nflverse ties only completions to a receiver: incompletions and
    interceptions have no receiver_player_id, so its weekly stats count no targets
    and sum receiving EPA over catches alone (about 4x the true total). The play
    description still names the intended receiver, by jersey and short name, so
    each one is matched to the id that name carries on that team's catches: the
    same game first, then the season. Checked on 2002 and 2009, where the ids are
    complete, this reproduces nflverse's own targets and receiving EPA (r > 0.998).
    """
    cols = ["game_id", "season", "week", "season_type", "posteam", "defteam", "pass_attempt",
            "sack", "two_point_attempt", "receiver_player_id", "desc", "epa"]
    p = pd.read_parquet(PBP_URL.format(yr=yr), columns=cols)
    p = p[(p["pass_attempt"] == 1) & (p["sack"] != 1) & (p["two_point_attempt"] != 1)].copy()
    p[["jersey", "name"]] = p["desc"].str.extract(_TARGET_RE)
    known = p[p["receiver_player_id"].notna() & p["name"].notna()]
    p["rid"] = p["receiver_player_id"]
    for k in (["game_id", "posteam", "jersey", "name"], ["season", "posteam", "jersey", "name"],
              ["season", "posteam", "name"], ["season", "posteam", "jersey"]):
        ids = known.groupby(k)["receiver_player_id"]
        lut = ids.first()[ids.nunique() == 1].rename("cand").reset_index()   # unambiguous only
        miss = p["rid"].isna() & p["name"].notna()
        p.loc[miss, "rid"] = p.loc[miss, k].merge(lut, on=k, how="left")["cand"].to_numpy()
    return (p[p["rid"].notna()]
            .groupby(["rid", "season", "week", "season_type", "posteam", "defteam"])
            .agg(targets=("epa", "size"), receiving_epa=("epa", "sum")).reset_index()
            .rename(columns={"rid": "player_id", "posteam": "recent_team",
                             "defteam": "opponent_team"}))


def _patch_missing_targets(h: pd.DataFrame) -> pd.DataFrame:
    """Swap in play-by-play targets and receiving EPA where a season has none.

    A season counts as broken when it has fewer targets than receptions. A target
    with no row in the weekly file (a catchless game) gets one, copying name,
    position and headshot from the player's other rows, as nflverse does for the
    seasons it records fully.
    """
    reg = h[h["season_type"] == "REG"].groupby("season")[["targets", "receptions"]].sum()
    bad = reg.index[reg["targets"] < reg["receptions"]].tolist()
    if not bad:
        return h
    r = pd.concat([_pbp_receiving(yr) for yr in bad], ignore_index=True)
    for c in ("recent_team", "opponent_team"):
        r[c] = _norm_abbr(r[c])
    key = ["player_id", "season", "week", "season_type"]
    h = h.copy()
    h.loc[h["season"].isin(bad), ["targets", "receiving_epa"]] = 0.0
    h = h.merge(r, on=key, how="outer", suffixes=("", "_pbp"), indicator=True)
    new = h["_merge"] == "right_only"
    for c in ("targets", "receiving_epa"):
        h[c] = h[c + "_pbp"].combine_first(h[c])
    for c in ("recent_team", "opponent_team"):
        h.loc[new, c] = h.loc[new, c + "_pbp"]
    who = (h.loc[~new].sort_values("season")
           .drop_duplicates("player_id", keep="last")
           .set_index("player_id")[["player_display_name", "position", "headshot_url"]])
    for c in who.columns:
        h.loc[new, c] = h.loc[new, "player_id"].map(who[c])
    stats = [c for c in h.columns if c not in key + list(who.columns) + [
        "recent_team", "opponent_team", "_merge"] and not c.endswith("_pbp")]
    h.loc[new, stats] = h.loc[new, stats].fillna(0.0)
    h = h[~new | h["position"].notna()]          # a lineman or defender: not MINT's
    h = h.drop(columns=[c for c in h.columns if c.endswith("_pbp")] + ["_merge"])
    print(f"targets rebuilt from play-by-play for {bad}: {int(new.sum())} catchless games added")
    return h.sort_values(["season", "week", "player_id"], ignore_index=True)


def update_mint_history(first: int = 1999) -> None:
    """Rewrite data/raw/mint_history.parquet: every completed season from nflverse.

    MINT's frozen input (see utils/mint.history_path for why it is a separate
    file). Run once a year, after SEASON's playoffs, so the finished season
    moves from weekly.csv into the history at the new release's EPA scale.
    """
    import sys
    sys.path.insert(0, str(ROOT / "app"))
    from utils.mint import CHANNELS, history_path
    num = sorted({c for ch in CHANNELS.values() for c in ch["box"] + [ch["epa"]]})
    keep = ["player_id", "player_display_name", "position", "headshot_url", "recent_team",
            "season", "week", "season_type", "opponent_team", "fantasy_points_ppr"] + num
    frames = []
    for yr in range(first, SEASON):
        d = pd.read_csv(WEEKLY_URL.replace(f"_{SEASON}.csv", f"_{yr}.csv"), low_memory=False)
        d.columns = [c.lower().strip() for c in d.columns]
        d = d.rename(columns=WEEKLY_RENAMES)
        frames.append(d[d["position"].isin(["QB", "RB", "FB", "HB", "WR", "TE"])][keep])
    h = pd.concat(frames, ignore_index=True)
    for c in ("recent_team", "opponent_team"):
        h[c] = _norm_abbr(h[c])
    h = _patch_missing_targets(h)
    for c in num + ["fantasy_points_ppr"]:
        h[c] = pd.to_numeric(h[c], errors="coerce").astype("float32")
    h["season"], h["week"] = h["season"].astype("int16"), h["week"].astype("int8")
    h.to_parquet(history_path(RAW), index=False, compression="zstd")
    print(f"mint_history.parquet: {first}-{SEASON - 1}, {len(h)} player-weeks")


def update_mint() -> None:
    """Refit MINT and save it to data/derived/mint.parquet.

    The Historical Player Stats page reads that file; without a fresh copy the
    first visitor after a data change waits for the fit (a minute or more on a
    small server). Uses the app's loaders so team codes match what it sees.
    """
    import sys
    sys.path.insert(0, str(ROOT / "app"))
    from utils.data_loader import load_weekly, load_schedules
    from utils.mint import load_or_build
    out, _ = load_or_build(RAW, ROOT / "data" / "derived", load_weekly(), load_schedules())
    print(f"mint.parquet: {len(out)} player-seasons")


if __name__ == "__main__":
    update_schedule()
    update_def_stats()
    update_depth_chart()
    update_headshots()
    update_weekly()
    update_mint()
