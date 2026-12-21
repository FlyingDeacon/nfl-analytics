from pathlib import Path
from typing import Optional
import pandas as pd
import streamlit as st
import urllib.request
import urllib.error

# Normalisation rules live in nfl_data_core so the Streamlit pages and the MCP
# server (which cannot import streamlit) apply exactly the same ones.
from utils.nfl_data_core import (
    ABBR_MAP,
    ACTIVE_32,
    get_base_dir,
    norm_abbr as _norm_abbr,
    normalize_name as _normalize_name,
    file_mtime as _file_mtime,
)


# ── Loaders ──────────────────────────────────────────────────────────────────
# Copy-on-write: a copy shares its data with the original until one of them is
# changed, and a change never reaches the other. pandas 3 (what Streamlit Cloud
# installs) always works this way; turning it on for pandas 2 keeps local runs
# the same, and it is what lets the loaders below hand out cheap copies.
if int(pd.__version__.split(".")[0]) < 3:
    pd.set_option("mode.copy_on_write", True)


def _by_file(relpath: str):
    """Cache a loader once per file version and hand each caller a cheap copy.

    Keyed on the file's modified time, whatever the caller passes: pages call
    these as load_weekly(), load_weekly(mtime) or with their own key, and each
    different argument used to get its own cached copy.

    One shared table (st.cache_resource) instead of st.cache_data, which unpickles
    a full new copy for every call on every page run: about 100 MB each time for
    weekly.csv, and on Streamlit Cloud that churn is what pushed the app past its
    memory limit. Callers get copy(deep=False): under copy-on-write it costs
    nothing, and anything a page changes stays in its own copy.
    """
    import functools

    def deco(fn):
        cached = st.cache_resource(show_spinner=False, max_entries=2)(fn)

        @functools.wraps(fn)
        def load(mtime: float = 0.0):
            out = cached(_file_mtime(get_base_dir() / relpath))
            if isinstance(out, pd.DataFrame):
                return out.copy(deep=False)
            return dict(out) if isinstance(out, dict) else out
        load.clear = cached.clear
        return load
    return deco

@_by_file("data/processed/team_ratings.csv")
def load_ratings(mtime: float = 0.0) -> pd.DataFrame:
    path = get_base_dir() / "data" / "processed" / "team_ratings.csv"
    if not path.exists():
        st.error(f"team_ratings.csv not found at {path}.")
        st.stop()
    df = pd.read_csv(path)
    if "team" in df.columns:
        df["team"] = _norm_abbr(df["team"])
    return df


@_by_file("data/raw/teams.csv")
def load_teams(mtime: float = 0.0) -> pd.DataFrame:
    path = get_base_dir() / "data" / "raw" / "teams.csv"
    if not path.exists():
        st.error(f"teams.csv not found at {path}.")
        st.stop()
    df = pd.read_csv(path)
    # Normalise abbreviations
    if "team_abbr" in df.columns:
        df["team_abbr"] = _norm_abbr(df["team_abbr"])
    # Drop relocated/legacy franchises; keep only active 32
    if "team_abbr" in df.columns:
        df = df[df["team_abbr"].isin(ACTIVE_32)]
    # Drop any remaining duplicates (keep last = most recent entry)
    df = df.drop_duplicates(subset=["team_abbr"], keep="last")
    return df


@_by_file("data/raw/schedules.csv")
def load_schedules(mtime: float = 0.0) -> pd.DataFrame:
    path = get_base_dir() / "data" / "raw" / "schedules.csv"
    if not path.exists():
        st.error(f"schedules.csv not found at {path}.")
        st.stop()
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.lower().strip() for c in df.columns]
    # Normalise team abbreviations in every relevant column
    for col in ("home_team", "away_team", "team", "posteam", "defteam"):
        if col in df.columns:
            df[col] = _norm_abbr(df[col])
    return df


@_by_file("data/raw/weekly.csv")
def load_weekly(mtime: float = 0.0) -> pd.DataFrame:
    path = get_base_dir() / "data" / "raw" / "weekly.csv"
    if not path.exists():
        raw_dir = path.parent
        existing = list(raw_dir.iterdir()) if raw_dir.exists() else []
        st.warning(
            f"weekly.csv not found at {path}. "
            f"Base dir: {get_base_dir()}. "
            f"Files in data/raw/: {[f.name for f in existing]}"
        )
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.lower().strip() for c in df.columns]
    for col in ("recent_team", "team", "opponent_team"):
        if col in df.columns:
            df[col] = _norm_abbr(df[col])
    return df


@_by_file("data/raw/weekly_def.csv")
def load_weekly_def(mtime: float = 0.0) -> pd.DataFrame:
    """Load 2025 per-defender box stats used by the record model's defense side."""
    path = get_base_dir() / "data" / "raw" / "weekly_def.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.lower().strip() for c in df.columns]
    if "team" in df.columns:
        df["team"] = _norm_abbr(df["team"])
    return df


def get_logo(team_abbr: str, teams_df: pd.DataFrame) -> Optional[str]:
    abbr_col = "team_abbr" if "team_abbr" in teams_df.columns else "team"
    for col in ["team_logo_espn", "team_logo_wikipedia", "team_logo_squared", "team_logo"]:
        if col in teams_df.columns:
            match = teams_df[teams_df[abbr_col] == team_abbr]
            if not match.empty:
                val = match.iloc[0][col]
                return val if pd.notna(val) and str(val).strip() else None
    return None


def load_preseason_rankings() -> pd.DataFrame:
    path = get_base_dir() / "data" / "raw" / "preseason_rankings.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    return df


@_by_file("data/raw/headshots.csv")
def load_headshots(mtime: float = 0.0) -> dict:
    """Map normalized player name → current-season headshot URL.

    weekly.csv carries a headshot per game row, but it only runs through the last
    completed season, so reading it gives every player the picture attached to his
    most recent game: last year's uniform for anyone who moved in the offseason,
    and nothing at all for rookies who have not played. data/raw/headshots.csv is
    keyed to the current season and fixes both — refresh it with
    scripts/update_2026_data.py.

    Returns {} if the file is missing so callers can fall back to weekly.csv.
    """
    path = get_base_dir() / "data" / "raw" / "headshots.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if df.empty or not {"player_name", "headshot_url"} <= set(df.columns):
        return {}
    df = df.dropna(subset=["player_name", "headshot_url"])
    return dict(zip(df["player_name"].map(_normalize_name), df["headshot_url"]))


@_by_file("data/raw/headshots.csv")
def load_jerseys(mtime: float = 0.0) -> dict:
    """Map gsis id and normalized player name → current jersey number (str).

    Read from data/raw/headshots.csv, which scripts/update_2026_data.py fills
    from the current-season roster. Returns {} if the file or column is missing.
    """
    path = get_base_dir() / "data" / "raw" / "headshots.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if "jersey_number" not in df.columns:
        return {}
    df = df.dropna(subset=["jersey_number"])
    nums = df["jersey_number"].astype(int).astype(str)
    out = dict(zip(df["player_name"].map(_normalize_name), nums))
    out.update(zip(df["gsis_id"], nums))
    return out


@_by_file("data/raw/depth_charts.csv")
def load_depth_charts(mtime: float = 0.0) -> pd.DataFrame:
    """Load depth charts from local cache or nflverse GitHub releases.

    Data source: https://github.com/nflverse/nflverse-data
    Falls back to local CSV if network fetch fails.
    """
    base_dir = get_base_dir()
    local_path = base_dir / "data" / "raw" / "depth_charts.csv"

    # Try local cache first
    if local_path.exists():
        try:
            df = pd.read_csv(local_path)
            if not df.empty:
                return df
        except Exception:
            pass

    # Try fetching from nflverse GitHub release
    try:
        url = "https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_2025.csv"
        with urllib.request.urlopen(url, timeout=10) as response:
            df = pd.read_csv(response)
            df.to_csv(local_path, index=False)
            return df
    except (urllib.error.URLError, urllib.error.HTTPError, Exception) as e:
        st.warning(f"Could not fetch latest depth charts: {e}. Using local cache if available.")
        if local_path.exists():
            return pd.read_csv(local_path)
        return pd.DataFrame()


@_by_file("data/raw/nfl_divisions.csv")
def load_divisions(mtime: float = 0.0) -> pd.DataFrame:
    """Load NFL divisions and conference structure (canonical 32-team reference)."""
    path = get_base_dir() / "data" / "raw" / "nfl_divisions.csv"
    if not path.exists():
        st.warning(f"nfl_divisions.csv not found at {path}.")
        return pd.DataFrame()
    return pd.read_csv(path)


def add_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Add overall / offense / defense rank columns to a season slice."""
    out = df.copy()
    out["overall_rank"] = out["net_ppg"].rank(ascending=False, method="min").astype(int)
    out["offense_rank"] = out["ppg"].rank(ascending=False,  method="min").astype(int)
    out["defense_rank"] = out["oppg"].rank(ascending=True,   method="min").astype(int)
    return out
