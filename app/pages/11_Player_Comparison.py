from __future__ import annotations

import sys
import subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from utils.styles import (NFL_CSS, TEAM_COLORS, PLOTLY_LAYOUT, CARD_PALETTES,
                          DEFAULT_CARD_PALETTE)
from utils.helmets import helmet_img
from utils.data_loader import (
    load_weekly, load_teams, load_headshots, get_logo, get_base_dir,
    _file_mtime, _normalize_name,
)
from utils.nav import render_sidebar_nav, render_last_updated
from utils.filters import filter_bar

st.set_page_config(page_title="Player Comparison · NFL", page_icon="⚔️", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)

render_sidebar_nav(current_page="11_Player_Comparison")

if st.button("← Back to Fantasy Football", key="pc_back_btn"):
    st.switch_page("pages/5_Fantasy.py")

st.markdown("""
<div class="nfl-page-header">
    <div class="icon">⚔️</div>
    <div>
        <div class="title">Player Comparison</div>
        <div class="subtitle">Head-to-head: model projections, ESPN consensus, and last season's real production</div>
    </div>
</div>
<div class="gold-rule"></div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE STYLES — the VS arena
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
/* ── The VS arena: two card fronts, each printed in its team's card palette ── */
.pc-arena {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 96px minmax(0, 1fr);
    align-items: stretch;
    margin: 0.4rem 0 1.8rem;
}
.pc-side {
    position: relative; text-align: center;
    background: var(--cs); background-image: var(--grain);
    border: 3px solid var(--ink); border-radius: 12px;
    padding: 12px; box-shadow: 7px 7px 0 var(--ink);
}
.pc-frame {
    border: 2.5px solid var(--ci); border-radius: 6px;
    padding: 0 14px 14px; height: 100%; box-sizing: border-box;
}
/* Slanted team banner across the top, as on the 80s fronts */
.pc-banner {
    font-family: var(--font-display); text-transform: uppercase; line-height: 1;
    font-size: clamp(1.3rem, 2.4vw, 1.9rem); color: #ffffff; background: var(--ca);
    margin: 10px -16px 16px; padding: 8px 14px 6px; transform: skewY(-3deg);
    border-top: 3px solid var(--ci); border-bottom: 3px solid var(--ci);
    text-shadow: 2px 2px 0 var(--ci);
}
.pc-side.left .pc-banner { text-align: left; transform-origin: left; }
.pc-side.right .pc-banner { text-align: right; transform-origin: right; transform: skewY(3deg); }

/* ── Headshot in a white circle, helmet badge facing the VS ── */
.pc-bubble { position: relative; width: 148px; height: 148px; margin: 0 auto; }
.pc-face {
    width: 148px; height: 148px; border-radius: 50%; overflow: hidden; box-sizing: border-box;
    background: #ffffff; border: 4px solid var(--ci); box-shadow: 4px 4px 0 var(--ci);
    display: flex; align-items: flex-end; justify-content: center;
}
.pc-face img { width: 100%; height: 100%; object-fit: cover; object-position: top center;
    filter: saturate(0.9) contrast(1.05) sepia(0.08); }
.pc-face .pc-initials {
    font-family: var(--font-display); font-size: 2.6rem; color: var(--ci);
    align-self: center; opacity: 0.6;
}
.pc-helmet {
    position: absolute; bottom: -4px; width: 64px; height: 64px; border-radius: 50%;
    background: #ffffff; border: 3px solid var(--ci); box-shadow: 2px 2px 0 var(--ci);
    display: flex; align-items: center; justify-content: center;
}
.pc-side.left .pc-helmet { right: -14px; }
.pc-side.right .pc-helmet { left: -14px; }
.pc-helmet img { width: 46px; height: auto; }

/* ── Identity ── */
.pc-name {
    font-family: var(--font-script); font-size: clamp(1.8rem, 3vw, 2.4rem); line-height: 1.05;
    color: var(--ci); transform: rotate(-3deg); margin: 1rem 0 0.2rem;
    text-shadow: 2px 2px 0 var(--cl);
}
.pc-pills { display: flex; gap: 6px; justify-content: center; flex-wrap: wrap; margin-top: 8px; }
.pc-pill {
    font-family: var(--font-label); font-weight: 700; font-size: 0.74rem;
    letter-spacing: 0.12em; text-transform: uppercase; line-height: 1.3;
    padding: 2px 9px; border-radius: 3px; border: 2px solid var(--ci);
    background: var(--ci); color: var(--cl);
}
.pc-pill.ghost { background: var(--cl); color: var(--ci); }
.pc-pill.warn { background: var(--mustard); color: var(--ink); border-color: var(--ink); }

/* ── Team line ── */
.pc-teamcard {
    margin: 0.9rem auto 0; font-family: var(--font-label); text-transform: uppercase;
    color: var(--ci); line-height: 1.2;
}
.pc-teamcard .tn { font-weight: 700; font-size: 0.92rem; letter-spacing: 0.08em; }
.pc-teamcard .td { font-size: 0.7rem; letter-spacing: 0.16em; opacity: 0.85; }

/* ── Headline projection ── */
.pc-headline {
    margin: 1rem auto 0; padding: 8px 12px 9px; width: fit-content; min-width: 60%;
    background: var(--cl); border: 2.5px solid var(--ci); border-radius: 4px;
    box-shadow: 3px 3px 0 var(--ci);
}
.pc-headline .big {
    font-family: var(--font-display); font-size: 2.5rem; line-height: 1; color: var(--ci);
    text-shadow: 2px 2px 0 var(--ca);
}
.pc-headline .cap {
    font-family: var(--font-label); font-weight: 700; font-size: 0.7rem;
    text-transform: uppercase; letter-spacing: 0.16em; color: var(--ci); margin-top: 6px;
}

/* ── Mini stat strip: a little box score ── */
.pc-mini {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin-top: 1rem;
    border: 2.5px solid var(--ci); border-radius: 4px; background: var(--cl); overflow: hidden;
}
.pc-mini > div { padding: 7px 2px 6px; border-right: 1.5px solid var(--ci); min-width: 0; }
.pc-mini > div:last-child { border-right: none; }
.pc-mini .v { font-family: var(--font-display); font-size: 1.1rem; color: var(--ci); line-height: 1; }
.pc-mini .k {
    font-family: var(--font-label); font-weight: 600; font-size: 0.62rem;
    text-transform: uppercase; letter-spacing: 0.1em; color: var(--ci); margin-top: 5px;
}

/* ── 2026 season-so-far strip ── */
.pc-now { margin-top: 0.7rem; border: 2.5px solid var(--ci); border-radius: 4px; overflow: hidden; background: var(--cs); }
.pc-now .hd {
    background: var(--ci); color: var(--cl); font-family: var(--font-label); font-weight: 700;
    font-size: 0.64rem; letter-spacing: 0.16em; text-transform: uppercase; padding: 4px 6px;
    border-bottom: 3px solid var(--ca);
}
.pc-now .row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); }
.pc-now .row > div { padding: 7px 2px 6px; border-right: 1.5px dotted var(--ci); min-width: 0; }
.pc-now .row > div:last-child { border-right: none; }
.pc-now .v { font-family: var(--font-display); font-size: 1.1rem; color: var(--ci); line-height: 1; }
.pc-now .k {
    font-family: var(--font-label); font-weight: 600; font-size: 0.62rem;
    text-transform: uppercase; letter-spacing: 0.1em; color: var(--ci); margin-top: 5px;
}
.pc-now .none { font-family: var(--font-label); font-size: 0.8rem; color: var(--ci); padding: 8px; opacity: 0.8; }

/* ── Center VS column ── */
.pc-center { display: flex; flex-direction: column; align-items: center; justify-content: center; }
.pc-center .line { flex: 1; width: 0; border-left: 3px dashed var(--ink); opacity: 0.5; }
.pc-vs {
    width: 64px; height: 64px; border-radius: 50%; margin: 10px 0;
    display: flex; align-items: center; justify-content: center;
    font-family: var(--font-display); font-size: 1.35rem; color: #f8f0dc;
    background: var(--red); border: 3px solid var(--ink); box-shadow: 4px 4px 0 var(--ink);
    transform: rotate(-8deg); text-shadow: 2px 2px 0 var(--ink);
}

/* ── Verdict: an old stadium scoreboard ── */
.pc-verdict {
    display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 16px;
    padding: 10px 14px; margin: 0.3rem 0 1.2rem;
    background: var(--ink); border: 3px solid var(--ink); border-radius: 8px;
    box-shadow: 0 0 0 3px var(--mustard), 6px 6px 0 3px var(--ink);
}
.pc-verdict .score {
    font-family: var(--font-display); font-size: 1.9rem; line-height: 1; min-width: 58px;
    text-align: center; padding: 6px 8px 4px; background: #13100c; color: var(--mustard);
    border: 2px solid #5a4a36; border-radius: 4px; text-shadow: 0 0 8px rgba(232,180,58,.55);
}
.pc-verdict .txt {
    text-align: center; font-family: var(--font-label); font-weight: 600; font-size: 0.95rem;
    letter-spacing: 0.12em; text-transform: uppercase; color: #f8f0dc;
}
.pc-verdict .txt b { color: var(--mustard); font-weight: 700; }

/* ── Metric comparison rows ── */
.pc-group {
    position: relative; margin: 1.8rem auto 1.6rem; max-width: 820px;
    background: var(--stock-light); background-image: var(--grain);
    border: 3px solid var(--ink); border-radius: 10px; box-shadow: 6px 6px 0 var(--ink);
    padding: 18px 18px 8px;
}
.pc-group-title {
    position: absolute; top: -15px; left: 16px;
    font-family: var(--font-label); font-weight: 700; font-size: 0.8rem;
    letter-spacing: 0.16em; text-transform: uppercase;
    background: var(--red); color: #f8f0dc; border: 2px solid var(--ink); border-radius: 3px;
    padding: 2px 12px; box-shadow: 2px 2px 0 var(--ink);
}
.pc-row {
    display: grid; grid-template-columns: 96px minmax(0, 1fr) 96px;
    align-items: center; gap: 16px; padding: 10px 4px;
    border-bottom: 1.5px dashed #b9a57e;
}
.pc-row:last-child { border-bottom: none; }
.pc-val {
    font-family: var(--font-display); font-size: 1.15rem; color: var(--muted);
    line-height: 1.1; white-space: nowrap;
}
.pc-val.left  { text-align: right; }
.pc-val.right { text-align: left; }
.pc-val.win { font-size: 1.35rem; color: var(--wc); }
.pc-val .tick { font-size: 0.75rem; margin: 0 4px; }
.pc-mid { min-width: 0; }
.pc-label {
    text-align: center; font-family: var(--font-label); font-weight: 600; font-size: 0.78rem;
    text-transform: uppercase; letter-spacing: 0.12em; color: var(--ink);
    margin-bottom: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.pc-bar {
    display: flex; height: 14px; overflow: hidden; background: var(--stock);
    border: 2px solid var(--ink); border-radius: 3px;
}
.pc-bar span { display: block; height: 100%; transition: width 0.3s ease; }
.pc-bar span + span { border-left: 2px solid var(--ink); }

/* ── Picker VS ── */
.pc-pickvs {
    text-align: center; padding-top: 4.6rem; font-family: var(--font-display);
    font-size: 1.2rem; color: var(--red); text-shadow: 2px 2px 0 var(--ink);
}

/* ── Phones ── */
@media (max-width: 768px) {
    .pc-arena { grid-template-columns: minmax(0, 1fr); }
    .pc-center { flex-direction: row; padding: 14px 0; }
    .pc-center .line { flex: 1; width: auto; height: 0; border-left: none; border-top: 3px dashed var(--ink); }
    .pc-vs { margin: 0 12px; width: 54px; height: 54px; font-size: 1.1rem; }
    .pc-pickvs { padding-top: 0; }
    .pc-verdict { gap: 8px; padding: 8px; }
    .pc-verdict .score { font-size: 1.4rem; min-width: 42px; }
    .pc-verdict .txt { font-size: 0.74rem; letter-spacing: 0.06em; }
    .pc-group { padding: 16px 10px 6px; }
    .pc-row { grid-template-columns: 66px minmax(0, 1fr) 66px; gap: 8px; }
    .pc-val { font-size: 0.95rem; }
    .pc-val.win { font-size: 1.05rem; }
    .pc-val .tick { display: none; }
    .pc-label { font-size: 0.66rem; letter-spacing: 0.06em; }
    .pc-headline .big { font-size: 2rem; }
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BIG_BOARD_DIR = ROOT_DIR / "data" / "derived"
BUILD_SCRIPT = ROOT_DIR / "scripts" / "build_big_boards.py"
SCORING_FORMATS = ["PPR", "Half PPR", "Standard"]
LAST_SEASON = 2025

SCORING_COL = {"PPR": "fantasy_points_ppr", "Standard": "fantasy_points", "Half PPR": "__half"}

# Renders under the gold rule above — nothing between draws to the page. The
# comparison mixes model projections with last season's real production, so the
# stamp covers both the boards and the weekly log.
render_last_updated(*BIG_BOARD_DIR.glob("big_board_*.parquet"),
                    ROOT_DIR / "data" / "raw" / "weekly.csv")


def _board_path(scoring: str) -> Path:
    return BIG_BOARD_DIR / f"big_board_{scoring.replace(' ', '_')}.parquet"


# The module that actually produces the board. Its hand-maintained expert dicts
# (injury flags, games overrides, player multipliers) are inputs to every number
# in the parquet, so a board older than this file was built by superseded code.
_PIPELINE_SRC = ROOT_DIR / "app" / "pages" / "7_Fantasy_Predictions.py"


def _ensure_board(scoring: str) -> Path | None:
    """Return the big-board parquet, rebuilding it when missing or superseded.

    Existence alone is not enough. The parquet is gitignored, so a deployed
    instance keeps whatever copy is already on its disk across redeploys and
    would serve projections from older code indefinitely.
    """
    path = _board_path(scoring)
    fresh = path.exists() and not (
        _PIPELINE_SRC.exists()
        and path.stat().st_mtime < _PIPELINE_SRC.stat().st_mtime
    )
    if fresh:
        return path
    with st.spinner(f"Building your {scoring} big board…"):
        try:
            subprocess.run(
                [sys.executable, str(BUILD_SCRIPT), "--scoring", scoring],
                cwd=str(ROOT_DIR), check=True, capture_output=True, timeout=300,
            )
        except Exception:
            return None
    return path if path.exists() else None


@st.cache_data(show_spinner=False)
def _load_board(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_parquet(path).sort_values("vor", ascending=False).reset_index(drop=True)
    df["model_rank"] = range(1, len(df) + 1)
    df["pos_rank"] = df.groupby("pos")["vor"].rank(ascending=False, method="first").astype(int)
    df["espn_rank"] = pd.to_numeric(df["espn_overall"], errors="coerce").rank(
        method="first", ascending=True
    ).astype("Int64")
    df["name_key"] = df["player"].map(_normalize_name)
    return df


CUR_SEASON = 2026


@st.cache_data(show_spinner=False)
def _current_season_ranks(scoring: str, mtime: float) -> pd.DataFrame:
    """Where each player stands in the 2026 season so far: overall and
    positional rank by points scored, with points, games and per-game."""
    wk = load_weekly(mtime=mtime)
    df = wk[(wk["season"] == CUR_SEASON) & (wk["season_type"] == "REG")].copy()
    df = df[df["position"].isin(["QB", "RB", "WR", "TE", "K"])]
    if df.empty:
        return pd.DataFrame(columns=["name_key"])
    col = SCORING_COL[scoring]
    if col == "__half":
        df["__half"] = (df["fantasy_points"] + df["fantasy_points_ppr"]) / 2
    g = df.groupby("player_display_name")
    out = pd.DataFrame({
        "cur_pos": g["position"].last(),
        "cur_pts": g[col].sum().round(1),
        "cur_games": g[col].count(),
    }).reset_index()
    out["cur_week"] = int(df["week"].max())  # the league's latest week, same for everyone
    out["cur_ppg"] = (out["cur_pts"] / out["cur_games"].replace(0, np.nan)).round(1)
    out["cur_rank"] = out["cur_pts"].rank(ascending=False, method="min").astype(int)
    out["cur_pos_rank"] = out.groupby("cur_pos")["cur_pts"].rank(ascending=False, method="min").astype(int)
    out["name_key"] = out["player_display_name"].map(_normalize_name)
    return out.drop(columns=["player_display_name"]).drop_duplicates("name_key")


@st.cache_data(show_spinner=False)
def _last_season_stats(scoring: str, mtime: float) -> pd.DataFrame:
    """Per-player 2025 production, consistency and finish ranks."""
    wk = load_weekly(mtime=mtime)
    if wk.empty:
        return pd.DataFrame()
    df = wk[(wk["season"] == LAST_SEASON) & (wk["season_type"] == "REG")].copy()
    df = df[df["position"].isin(["QB", "RB", "WR", "TE", "K"])]
    if df.empty:
        return pd.DataFrame()

    col = SCORING_COL[scoring]
    if col == "__half":
        df["__half"] = (df["fantasy_points"] + df["fantasy_points_ppr"]) / 2

    df["__boom"] = (df[col] >= 20).astype(int)
    df["__bust"] = (df[col] < 5).astype(int)

    g = df.groupby("player_display_name")
    out = pd.DataFrame({
        "position":  g["position"].last(),
        "last_pts":  g[col].sum().round(1),
        "games":     g[col].count(),
        "std":       g[col].std(),
        "best":      g[col].max().round(1),
        "boom":      g["__boom"].sum(),
        "bust":      g["__bust"].sum(),
        "headshot":  g["headshot_url"].last(),
        "__att":     g["attempts"].sum(),
        "__carries": g["carries"].sum(),
        "__targets": g["targets"].sum(),
    }).reset_index().rename(columns={"player_display_name": "player"})

    out["last_ppg"] = (out["last_pts"] / out["games"].replace(0, np.nan)).round(1)

    # Opportunities per game — the workload a player is actually handed. Passers
    # are measured on dropbacks + runs, everyone else on targets + carries, so
    # the number means "chances to score" in both cases.
    opps = np.where(
        out["position"] == "QB",
        out["__att"] + out["__carries"],
        out["__targets"] + out["__carries"],
    )
    out["opp_pg"] = (opps / out["games"].replace(0, np.nan)).round(1)
    out = out.drop(columns=["__att", "__carries", "__targets"])

    # Consistency 0–100: how little a player's weekly output swings around his own
    # average (100 = identical every week). Needs a real sample to mean anything.
    cv = out["std"] / out["last_ppg"].replace(0, np.nan)
    out["consistency"] = (100 * (1 - cv)).clip(0, 100).round(0)
    out.loc[out["games"] < 4, "consistency"] = np.nan

    # Finish ranks — overall and within position, by total points scored.
    out["finish"] = out["last_pts"].rank(ascending=False, method="first").astype(int)
    out["pos_finish"] = out.groupby("position")["last_pts"].rank(
        ascending=False, method="first"
    ).astype(int)

    out["name_key"] = out["player"].map(_normalize_name)
    return out


@st.cache_data(show_spinner=False)
def _team_meta(mtime: float) -> dict:
    teams_df = load_teams(mtime=mtime)
    meta = {}
    for _, r in teams_df.iterrows():
        abbr = str(r["team_abbr"])
        meta[abbr] = {
            "name": r.get("team_name", abbr),
            "div":  r.get("team_division", ""),
            "logo": get_logo(abbr, teams_df) or "",
        }
    return meta


@st.cache_data(show_spinner=False)
def _weekly_log(scoring: str, mtime: float) -> pd.DataFrame:
    """2025 week-by-week fantasy points, used for the trend chart."""
    wk = load_weekly(mtime=mtime)
    if wk.empty:
        return pd.DataFrame()
    df = wk[(wk["season"] == LAST_SEASON) & (wk["season_type"] == "REG")].copy()
    col = SCORING_COL[scoring]
    if col == "__half":
        df["__half"] = (df["fantasy_points"] + df["fantasy_points_ppr"]) / 2
    return df[["player_display_name", "week", col]].rename(
        columns={"player_display_name": "player", col: "pts"}
    )


@st.cache_data(show_spinner=False)
def _season_totals(scoring: str, mtime: float) -> pd.DataFrame:
    """Regular-season fantasy point totals for the last three seasons."""
    wk = load_weekly(mtime=mtime)
    if wk.empty:
        return pd.DataFrame()
    df = wk[
        (wk["season"].between(LAST_SEASON - 2, LAST_SEASON))
        & (wk["season_type"] == "REG")
    ].copy()
    col = SCORING_COL[scoring]
    if col == "__half":
        df["__half"] = (df["fantasy_points"] + df["fantasy_points_ppr"]) / 2
    out = df.groupby(["player_display_name", "season"])[col].sum().round(1).reset_index()
    out["name_key"] = out["player_display_name"].map(_normalize_name)
    return out.rename(columns={col: "pts"})


# ── Filters (on the page, in the filter bar) ─────────────────────────────────
with filter_bar("pc"):
    sel_scoring = st.radio("Scoring Format", SCORING_FORMATS, key="pc_scoring", horizontal=True)
POSITIONS = ["All", "QB", "RB", "WR", "TE", "K", "DEF"]

board_path = _ensure_board(sel_scoring)
if board_path is None:
    st.error("Big board unavailable. Open the 2026 Fantasy Predictions page once to build it.")
    st.stop()

_weekly_mtime = _file_mtime(get_base_dir() / "data" / "raw" / "weekly.csv")
board = _load_board(str(board_path), _file_mtime(board_path))
last = _last_season_stats(sel_scoring, _weekly_mtime)
tmeta = _team_meta(_file_mtime(get_base_dir() / "data" / "raw" / "teams.csv"))
_CUR_HEADSHOTS = load_headshots(
    mtime=_file_mtime(get_base_dir() / "data" / "raw" / "headshots.csv"))

data = board.merge(
    last.drop(columns=["player", "position"], errors="ignore"), on="name_key", how="left"
).merge(_current_season_ranks(sel_scoring, _weekly_mtime), on="name_key", how="left")

# ── Player pickers ───────────────────────────────────────────────────────────
def _names_for(pos: str) -> list[str]:
    pool = data if pos == "All" else data[data["pos"] == pos]
    return pool.sort_values("model_rank")["player"].tolist()


RANK_BY_PLAYER = dict(zip(data["player"], data["model_rank"]))


def _label(name: str) -> str:
    return f"#{RANK_BY_PLAYER[name]} {name}"


pick1, pick_mid, pick2 = st.columns([5, 1, 5])
with pick1:
    pos1 = st.selectbox("Position A", POSITIONS, key="pc_pos1")
    names1 = _names_for(pos1)
with pick_mid:
    st.markdown("<div class='pc-pickvs'>VS</div>", unsafe_allow_html=True)
with pick2:
    pos2 = st.selectbox("Position B", POSITIONS, key="pc_pos2")
    names2 = _names_for(pos2)

if not names1 or not names2:
    st.info("No players available for one of the selected positions.")
    st.stop()

with pick1:
    p1 = st.selectbox(
        "Player A", names1, index=0, format_func=_label, key=f"pc_p1_{pos1}"
    )
with pick2:
    p2 = st.selectbox(
        "Player B", names2, index=min(1, len(names2) - 1),
        format_func=_label, key=f"pc_p2_{pos2}",
    )

A = data[data["player"] == p1].iloc[0]
B = data[data["player"] == p2].iloc[0]


# ══════════════════════════════════════════════════════════════════════════════
# METRIC DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

def _num(v):
    """Coerce a cell to float, or None when it's missing."""
    if v is None or pd.isna(v):
        return None
    return float(v)


def _text(v) -> str:
    """Trimmed string for a cell, empty when the cell is missing."""
    return "" if v is None or pd.isna(v) else str(v).strip()


def _rgb(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _mix_white(hex_color: str, weight: float) -> str:
    """Blend a hex colour toward white — `weight` is how much colour remains."""
    r, g, b = _rgb(hex_color)
    return "#%02x%02x%02x" % tuple(
        int(round(c * weight + 255 * (1 - weight))) for c in (r, g, b)
    )


def _rgba(hex_color: str, alpha: float) -> str:
    return "rgba(%d,%d,%d,%.2f)" % (*_rgb(hex_color), alpha)


def _readable(hex_color: str) -> str:
    """Darken a team colour until it reads cleanly as text on the light theme.

    Several team colours (LAR gold, PIT yellow, LV silver) are far too light
    for body text, so they get progressively dimmed toward black.
    """
    r, g, b = _rgb(hex_color)
    while (0.2126 * r + 0.7152 * g + 0.0722 * b) > 120:
        r, g, b = (int(c * 0.85) for c in (r, g, b))
    return "#%02x%02x%02x" % (r, g, b)


def _flat(html: str) -> str:
    """Collapse generated markup to a single line.

    Streamlit renders through CommonMark, where a blank (or whitespace-only)
    line closes an HTML block and the indented remainder becomes a code block.
    """
    return "".join(line.strip() for line in html.splitlines())


def _fmt_rank(v):
    return "—" if v is None else f"#{int(v)}"


def _fmt_int(v):
    return "—" if v is None else f"{int(round(v))}"


def _fmt_1(v):
    return "—" if v is None else f"{v:,.1f}"


def _fmt_2(v):
    return "—" if v is None else f"{v:.2f}"


def _fmt_pct(v):
    return "—" if v is None else f"{int(round(v))}"


# (label, column, higher_is_better, formatter)
GROUPS = [
    ("2026 Outlook", [
        ("My Model Rank",     "model_rank",    False, _fmt_rank),
        ("ESPN Rank",         "espn_rank",     False, _fmt_rank),
        ("Positional Rank",   "pos_rank",      False, _fmt_rank),
        ("Expected Points",   "predicted_pts", True,  _fmt_1),
        ("Projected PPG",     "pred_ppg",      True,  _fmt_2),
        ("Projected Games",   "proj_games",    True,  _fmt_1),
        ("Value Over Repl.",  "vor",           True,  _fmt_1),
    ]),
    ("2025 Production", [
        ("Overall Finish",    "finish",        False, _fmt_rank),
        ("Positional Finish", "pos_finish",    False, _fmt_rank),
        ("Total Points",      "last_pts",      True,  _fmt_1),
        ("Points Per Game",   "last_ppg",      True,  _fmt_1),
        ("Opportunities/Game", "opp_pg",       True,  _fmt_1),
        ("Games Played",      "games",         True,  _fmt_int),
        ("Best Week",         "best",          True,  _fmt_1),
    ]),
    ("Week-to-Week Reliability", [
        ("Consistency Rating", "consistency",  True,  _fmt_pct),
        ("Boom Weeks (20+)",   "boom",         True,  _fmt_int),
        ("Bust Weeks (<5)",    "bust",         False, _fmt_int),
    ]),
]


def _split(a, b, higher_better):
    """Left/right bar widths (percent) plus which side wins the metric.

    A metric only has a winner when both players have the stat — a rookie or
    D/ST with no prior-season line shouldn't hand the other side a free win.
    """
    if a is None and b is None:
        return 50.0, 50.0, 0
    if a is None:
        return 0.0, 100.0, 0
    if b is None:
        return 100.0, 0.0, 0

    if higher_better:
        wa, wb = max(a, 0.0), max(b, 0.0)
    else:
        # Ranks and bust counts: smaller is better, so compare reciprocals.
        # The +1 keeps a zero from producing an infinitely wide bar.
        wa, wb = 1.0 / (max(a, 0.0) + 1), 1.0 / (max(b, 0.0) + 1)

    total = wa + wb
    la = 50.0 if total <= 0 else 100.0 * wa / total
    if a == b:
        winner = 0
    elif higher_better:
        winner = 1 if a > b else -1
    else:
        winner = 1 if a < b else -1
    return la, 100.0 - la, winner


LC = TEAM_COLORS.get(str(A["team"]), "#c8322b")
RC = TEAM_COLORS.get(str(B["team"]), "#1f6b37")
if LC.lower() == RC.lower():           # same team — keep the two sides distinguishable
    RC = "#2a2119"
LC_TXT, RC_TXT = _readable(LC), _readable(RC)

# Tally wins across every metric so the verdict banner has something to report.
wins_a = wins_b = 0
for _, metrics in GROUPS:
    for _, key, hib, _f in metrics:
        w = _split(_num(A.get(key)), _num(B.get(key)), hib)[2]
        wins_a += w == 1
        wins_b += w == -1


# ══════════════════════════════════════════════════════════════════════════════
# HERO — the VS arena
# ══════════════════════════════════════════════════════════════════════════════

def _now_html(row, pos) -> str:
    """The 2026-so-far strip: live overall and positional rank by points scored."""
    rank = _num(row.get("cur_rank"))
    if rank is None or pd.isna(rank):
        return ('<div class="pc-now"><div class="hd">2026 Season So Far</div>'
                '<div class="none">No 2026 games yet</div></div>')
    cells = [
        (f"#{int(rank)}", "Overall"),
        (f"{_text(row.get('cur_pos')) or pos}{int(row['cur_pos_rank'])}", "Position"),
        (_fmt_1(_num(row.get("cur_pts"))), "Points"),
        (_fmt_1(_num(row.get("cur_ppg"))), "Per Game"),
    ]
    body = "".join(f'<div><div class="v">{v}</div><div class="k">{k}</div></div>' for v, k in cells)
    wk = _num(row.get("cur_week"))
    thru = f" · thru Wk {int(wk)}" if wk is not None and not pd.isna(wk) else ""
    return (f'<div class="pc-now"><div class="hd">2026 Season So Far{thru}</div>'
            f'<div class="row">{body}</div></div>')


def _side_html(row, color, side_cls) -> str:
    name = str(row["player"])
    team = str(row["team"])
    pos = str(row["pos"])
    meta = tmeta.get(team, {"name": team, "div": "", "logo": ""})

    # Current-season picture first: it has rookies (who have no weekly rows at
    # all, so no "headshot" to carry) and shows everyone in this year's uniform.
    # The weekly value is the fallback for players off every current roster.
    shot = _CUR_HEADSHOTS.get(_normalize_name(name)) or _text(row.get("headshot"))
    if str(shot).startswith("http"):
        face = f'<img src="{shot}" alt="">'
    else:
        initials = "".join(p[0] for p in name.split()[:2]).upper()
        face = f'<div class="pc-initials">{initials}</div>'

    # Helmets face the VS badge: the left card's faces right, the right card's left
    chip = f'<div class="pc-helmet">{helmet_img(team, size=46, flip=side_cls == "right")}</div>'
    nickname = str(meta["name"]).split()[-1] if meta.get("name") else team

    pills = f'<span class="pc-pill">{pos}</span><span class="pc-pill ghost">{team}</span>'
    if _num(row.get("is_rookie")):
        pills += '<span class="pc-pill ghost">Rookie</span>'
    if _text(row.get("injury_risk")):
        pills += '<span class="pc-pill warn">Injury Risk</span>'

    proj = _num(row.get("predicted_pts"))
    mini = [
        (_fmt_rank(_num(row.get("model_rank"))), "My Rank"),
        (_fmt_rank(_num(row.get("espn_rank"))),  "ESPN"),
        (f'{pos}{int(row["pos_rank"])}',          "Pos Rank"),
        (_text(row.get("round_grade")) or "—",    "Round"),
    ]
    mini_html = "".join(
        f'<div><div class="v">{v}</div><div class="k">{k}</div></div>' for v, k in mini
    )

    # The card is printed in the team's 80s palette: stock, ink, light, accent
    cs, ci, cl, ca = CARD_PALETTES.get(team, DEFAULT_CARD_PALETTE)
    style = f"--cs:{cs};--ci:{ci};--cl:{cl};--ca:{ca};"

    return f"""
    <div class="pc-side {side_cls}" style="{style}"><div class="pc-frame">
        <div class="pc-banner">{nickname}</div>
        <div class="pc-bubble">
            <div class="pc-face">{face}</div>
            {chip}
        </div>
        <div class="pc-name">{name}</div>
        <div class="pc-pills">{pills}</div>
        <div class="pc-teamcard">
            <div class="tn">{meta['name']}</div>
            <div class="td">{_text(meta['div'])}</div>
        </div>
        <div class="pc-headline">
            <div class="big">{_fmt_1(proj)}</div>
            <div class="cap">2026 Expected Points</div>
        </div>
        <div class="pc-mini">{mini_html}</div>
        {_now_html(row, pos)}
    </div></div>"""


if wins_a > wins_b:
    verdict = f'<b>{p1}</b> wins {wins_a} of {wins_a + wins_b} contested metrics'
elif wins_b > wins_a:
    verdict = f'<b>{p2}</b> wins {wins_b} of {wins_a + wins_b} contested metrics'
else:
    verdict = f'Dead even — <b>{wins_a}</b> metrics apiece'

st.markdown(_flat(f"""
<div class="pc-verdict">
    <span class="score">{wins_a}</span>
    <span class="txt">{verdict}</span>
    <span class="score">{wins_b}</span>
</div>
<div class="pc-arena">
    {_side_html(A, LC, "left")}
    <div class="pc-center">
        <div class="line"></div>
        <div class="pc-vs">VS</div>
        <div class="line"></div>
    </div>
    {_side_html(B, RC, "right")}
</div>
"""), unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# METRIC ROWS
# ══════════════════════════════════════════════════════════════════════════════

rows_html = ""
for group_name, metrics in GROUPS:
    rows_html += f'<div class="pc-group"><div class="pc-group-title">{group_name}</div>'
    for label, key, hib, fmt in metrics:
        a, b = _num(A.get(key)), _num(B.get(key))
        la, lb, winner = _split(a, b, hib)
        a_cls = "pc-val left win" if winner == 1 else "pc-val left"
        b_cls = "pc-val right win" if winner == -1 else "pc-val right"
        a_tick = '<span class="tick">◀</span>' if winner == 1 else ""
        b_tick = '<span class="tick">▶</span>' if winner == -1 else ""
        rows_html += f"""
        <div class="pc-row">
            <div class="{a_cls}" style="--wc:{LC_TXT};">{fmt(a)}{a_tick}</div>
            <div class="pc-mid">
                <div class="pc-label">{label}</div>
                <div class="pc-bar">
                    <span style="width:{la:.1f}%;background:{LC};opacity:{1 if winner == 1 else 0.45};"></span>
                    <span style="width:{lb:.1f}%;background:{RC};opacity:{1 if winner == -1 else 0.45};"></span>
                </div>
            </div>
            <div class="{b_cls}" style="--wc:{RC_TXT};">{b_tick}{fmt(b)}</div>
        </div>"""
    rows_html += "</div>"

st.markdown(_flat(rows_html), unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# RADAR — percentile profile against the rest of the board
# ══════════════════════════════════════════════════════════════════════════════

RADAR_AXES = [
    ("Projection",  "predicted_pts", True),
    ("Volume",      "opp_pg",        True),
    ("Efficiency",  "pred_ppg",      True),
    ("Availability", "proj_games",   True),
    ("Scarcity Value", "vor",        True),
    ("Consistency", "consistency",   True),
    ("Upside",      "best",          True),
]


def _percentile(key: str, value) -> float:
    """Where a player's value sits among everyone at his position (0–100)."""
    if value is None:
        return 0.0
    pool_vals = pd.to_numeric(data.loc[data["pos"].isin([A["pos"], B["pos"]]), key],
                              errors="coerce").dropna()
    if pool_vals.empty:
        return 0.0
    return float((pool_vals <= value).mean() * 100)


left_r = [_percentile(k, _num(A.get(k))) for _, k, _hb in RADAR_AXES]
right_r = [_percentile(k, _num(B.get(k))) for _, k, _hb in RADAR_AXES]
axis_labels = [lbl for lbl, _k, _hb in RADAR_AXES]

st.markdown("#### Player Profile")
st.caption("Percentile rank against every other player at these positions — further out is better.")

radar = go.Figure()
for vals, nm, color in ((left_r, p1, LC), (right_r, p2, RC)):
    radar.add_trace(go.Scatterpolar(
        r=vals + vals[:1],
        theta=axis_labels + axis_labels[:1],
        fill="toself",
        name=nm,
        line=dict(color=color, width=2.5),
        fillcolor=_rgba(color, 0.20),
        hovertemplate=f"<b>{nm}</b><br>%{{theta}}: %{{r:.0f}}th pct<extra></extra>",
    ))
radar.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=PLOTLY_LAYOUT["font"],
    hoverlabel=PLOTLY_LAYOUT["hoverlabel"],
    margin=dict(l=90, r=90, t=96, b=70),
    height=560,
    polar=dict(
        domain=dict(x=[0.06, 0.94], y=[0.0, 0.92]),
        bgcolor="rgba(248,240,220,0.7)",
        radialaxis=dict(visible=True, range=[0, 100], gridcolor="#dccba3",
                        linecolor="#b9a57e", tickvals=[25, 50, 75, 100], ticksuffix="",
                        tickfont=dict(size=9, color="#7a6650"), angle=90, tickangle=0),
        angularaxis=dict(gridcolor="#dccba3", linecolor="#2a2119", linewidth=2,
                         tickfont=dict(family="Oswald, Arial Narrow, sans-serif",
                                       size=13, color="#2a2119")),
    ),
    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5,
                font=dict(size=13), itemsizing="constant", itemwidth=40,
                bgcolor="rgba(248,240,220,0.85)", bordercolor="#2a2119", borderwidth=2),
)
st.plotly_chart(radar, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# WEEK-TO-WEEK TREND
# ══════════════════════════════════════════════════════════════════════════════

log = _weekly_log(sel_scoring, _weekly_mtime)
log_a = log[log["player"] == p1].sort_values("week") if not log.empty else pd.DataFrame()
log_b = log[log["player"] == p2].sort_values("week") if not log.empty else pd.DataFrame()

if not log_a.empty or not log_b.empty:
    st.markdown(f"#### {LAST_SEASON} Week-by-Week")
    st.caption("Flatter lines mean a more predictable weekly starter; deep valleys are the busts.")

    trend = go.Figure()
    for lg, nm, color in ((log_a, p1, LC), (log_b, p2, RC)):
        if lg.empty:
            continue
        trend.add_trace(go.Scatter(
            x=lg["week"], y=lg["pts"].round(1),
            mode="lines+markers", name=nm,
            line=dict(color=color, width=2.6, shape="spline", smoothing=0.6),
            marker=dict(size=7, color=color, line=dict(color="#2a2119", width=1.5)),
            hovertemplate=f"<b>{nm}</b><br>Week %{{x}}: %{{y:.1f}} pts<extra></extra>",
        ))
        avg = lg["pts"].mean()
        trend.add_hline(y=avg, line=dict(color=color, width=1, dash="dot"), opacity=0.5)

    trend.update_layout(
        **PLOTLY_LAYOUT,
        title="",
        height=380,
        xaxis_title="Week", yaxis_title=f"Fantasy Points ({sel_scoring})",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        hovermode="x unified",
    )
    st.plotly_chart(trend, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# SEASON ARC — three years of production into the 2026 projection
# ══════════════════════════════════════════════════════════════════════════════

PROJ_SEASON = LAST_SEASON + 1
totals = _season_totals(sel_scoring, _weekly_mtime)

if not totals.empty:
    st.markdown(f"#### Season Totals & {PROJ_SEASON} Projection")
    st.caption(
        "Solid lines are actual finished seasons; the dotted leg is my model's "
        f"{PROJ_SEASON} expectation."
    )

    arc = go.Figure()
    for row, nm, color in ((A, p1, LC), (B, p2, RC)):
        hist = totals[totals["name_key"] == row["name_key"]].sort_values("season")
        seasons = hist["season"].tolist()
        pts = hist["pts"].tolist()
        proj = _num(row.get("predicted_pts"))

        if seasons:
            arc.add_trace(go.Scatter(
                x=seasons, y=pts, mode="lines+markers", name=nm,
                line=dict(color=color, width=2.6),
                marker=dict(size=9, color=color, line=dict(color="#2a2119", width=1.5)),
                hovertemplate=f"<b>{nm}</b><br>%{{x}}: %{{y:.1f}} pts<extra></extra>",
            ))
        if proj is not None:
            arc.add_trace(go.Scatter(
                x=(seasons[-1:] + [PROJ_SEASON]),
                y=(pts[-1:] + [proj]),
                mode="lines+markers",
                name=nm if not seasons else f"{nm} projected",
                showlegend=not seasons,
                line=dict(color=color, width=2.6, dash="dot"),
                marker=dict(size=11, color="#f8f0dc", symbol="circle",
                            line=dict(color=color, width=2.5)),
                hovertemplate=f"<b>{nm}</b><br>%{{x}}: %{{y:.1f}} pts<extra></extra>",
            ))

    arc.update_layout(
        **PLOTLY_LAYOUT,
        title="",
        height=380,
        xaxis_title="Season", yaxis_title=f"Fantasy Points ({sel_scoring})",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        hovermode="x unified",
    )
    arc.update_xaxes(tickmode="array",
                     tickvals=list(range(LAST_SEASON - 2, PROJ_SEASON + 1)))
    st.plotly_chart(arc, use_container_width=True)
