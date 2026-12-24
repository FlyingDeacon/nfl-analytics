"""Mini game: pick two players and compare their whole careers: per game, per
season or in total."""
import html
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils.styles import NFL_CSS
from utils.data_loader import load_weekly, get_base_dir, _file_mtime
from utils.helmets import helmet_img
from utils.mint import load_extras, mint_input
from utils.nav import render_sidebar_nav

st.set_page_config(page_title="Head to Head · NFL", page_icon="🆚", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)
render_sidebar_nav(current_page="20_Head_to_Head")

BASE = get_base_dir()
RAW, DERIVED = BASE / "data" / "raw", BASE / "data" / "derived"

# (column, label, decimals, which way is better: 1 more, -1 fewer, 0 neither)
STATS = [
    ("mint", "MINT", 1, 1),
    ("completions", "Completions", 1, 1), ("attempts", "Pass attempts", 1, 0),
    ("passing_yards", "Passing yards", 1, 1), ("passing_tds", "Passing TDs", 2, 1),
    ("interceptions", "Interceptions", 2, -1),
    ("carries", "Carries", 1, 0), ("rushing_yards", "Rushing yards", 1, 1),
    ("rushing_tds", "Rushing TDs", 2, 1),
    ("targets", "Targets", 1, 0), ("receptions", "Catches", 1, 1),
    ("receiving_yards", "Receiving yards", 1, 1), ("receiving_tds", "Receiving TDs", 2, 1),
    ("fumbles", "Fumbles lost", 2, -1),
]
FUMBLES = ["sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]


# Pre-1999 (MINT Classic) column names for the same stats; quarterbacks only
CLASSIC = {"cmp": "completions", "att": "attempts", "yds": "passing_yards", "td": "passing_tds",
           "int": "interceptions", "car": "carries", "ryds": "rushing_yards", "rtd": "rushing_tds"}


def _seasons() -> pd.DataFrame:
    """One row per player per season, both eras. NaN means not on file."""
    w = mint_input(RAW, load_weekly())
    w = w[w["season_type"] == "REG"].copy()
    w["fumbles"] = w[FUMBLES].fillna(0).sum(axis=1)
    cols = [c for c, *_ in STATS if c != "mint"]
    by = w.groupby(["player_id", "season"])
    modern = by[cols].sum()
    modern["games"] = by["week"].nunique()
    m = pd.read_parquet(DERIVED / "mint.parquet").set_index(["player_id", "season"])
    modern = modern.join(m[["player", "position", "team", "mint"]], how="inner").reset_index()

    path = DERIVED / "mint_classic.parquet"
    if not path.exists():
        return modern
    c = pd.read_parquet(path).rename(columns=CLASSIC)
    # the earliest seasons come from passing leaderboards: no games or rushing
    c.loc[c["no_career"], ["games", "carries", "rushing_yards", "rushing_tds"]] = float("nan")
    # One career across 1998/99: same name as a modern QB who debuted by 2001
    qbs = modern[modern["position"] == "QB"]
    debut = qbs.groupby("player")["season"].min()
    same = {n: qbs.loc[qbs["player"] == n, "player_id"].iloc[0]
            for n in c["player"].unique() if n in debut.index and debut[n] <= 2001}
    c["player_id"] = [same.get(n, "classic:" + slug) for n, slug in zip(c["player"], c["slug"])]
    c["position"], c["team"] = "QB", None
    keep = ["player_id", "season", "player", "position", "team", "games", "mint", *CLASSIC.values()]
    return pd.concat([c[keep], modern], ignore_index=True)


@st.cache_data(show_spinner=False)
def _careers(weekly_mtime: float, mint_mtime: float) -> pd.DataFrame:
    """One row per player: each stat's career total, per game and per season."""
    d = _seasons().sort_values("season")
    by = d.groupby("player_id")
    out = by.agg(player=("player", "last"), position=("position", "last"), team=("team", "last"),
                 first=("season", "min"), last=("season", "max"), seasons=("season", "nunique"),
                 games=("games", "sum"))
    ids = d["player_id"]
    games_known = d["games"].notna().groupby(ids).all()
    out["games"] = out["games"].where(games_known)
    for col, *_ in STATS:
        # a stat missing from any season would make a career number too low
        known = d[col].notna().groupby(ids).all()
        out[f"total_{col}"] = d[col].groupby(ids).sum().where(known)
        out[f"season_{col}"] = out[f"total_{col}"] / out["seasons"]
        out[f"game_{col}"] = out[f"total_{col}"] / out["games"]
    return out.sort_values("total_mint", ascending=False)


st.markdown("""<style>
.h2h { max-width: 720px; border: 3px solid var(--ink); border-radius: 12px; overflow: hidden;
  background: var(--stock-light); box-shadow: 5px 5px 0 var(--ink); margin: 0 6px 1rem 0; }
.h2h-banner { background: var(--ink); color: var(--stock-light); text-align: center; padding: 6px;
  font-family: var(--font-display); font-size: 1.05rem; text-transform: uppercase;
  letter-spacing: 0.08em; }
.h2h-top { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 8px;
  padding: 14px 10px; background: var(--mustard-soft); border-bottom: 3px solid var(--ink); }
.h2h-p { text-align: center; }
.h2h-p img.face { width: 88px; height: 88px; object-fit: contain; display: block; margin: 0 auto; }
.h2h-p b { display: block; font-family: var(--font-display); font-weight: 400; font-size: 1.15rem;
  line-height: 1.15; }
.h2h-p span { display: block; font-size: 0.8rem; }
.h2h-vs { font-family: var(--font-display); font-size: 1.6rem; }
.h2h-row { display: grid; grid-template-columns: 1fr 150px 1fr; align-items: center;
  text-align: center; padding: 7px 10px; border-top: 1px solid #2b211c33; }
.h2h-row:first-of-type { border-top: 0; }
.h2h-row b { font-size: 1.1rem; }
.h2h-row b.best { color: var(--kelly); }
.h2h-row span { font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; }
@media (max-width: 640px) {
  .h2h-row { grid-template-columns: 1fr 130px 1fr; padding: 6px 4px; }
  .h2h-p img.face { width: 64px; height: 64px; }
  .h2h-p b { font-size: 0.95rem; }
}
</style>""", unsafe_allow_html=True)

st.markdown("""
<div class="nfl-page-header">
    <div class="icon">🆚</div>
    <div>
        <div class="title">Head to Head</div>
        <div class="subtitle">Two players, whole careers</div>
    </div>
</div>
""", unsafe_allow_html=True)

table = _careers(_file_mtime(RAW / "weekly.csv"), _file_mtime(DERIVED / "mint.parquet"))

VIEWS = {"Per game": ("game_", "Career per game averages"),
         "Per season": ("season_", "Career per season averages"),
         "Career totals": ("total_", "Career totals")}
view = st.radio("Show", list(VIEWS), horizontal=True)
prefix, banner = VIEWS[view]


def _years(p: pd.Series) -> str:
    return str(p["first"]) if p["first"] == p["last"] else f"{p['first']}–{str(p['last'])[2:]}"


def _label(pid: str) -> str:
    p = table.loc[pid]
    return f"{p['player']} · {p['position']} {_years(p)}"


picked = st.multiselect("Pick two players", list(table.index), default=list(table.index[:2]),
                        max_selections=2, format_func=_label, key="h2h")
if len(picked) < 2:
    st.info("Pick two players to compare.")
    st.stop()

faces = load_extras(DERIVED)[1]
a, b = (table.loc[pid] for pid in picked)


def _top(pid: str, p: pd.Series) -> str:
    face = faces.get(pid)
    img = f'<img class="face" src="{html.escape(face)}" alt="">' if isinstance(face, str) else ""
    games = f'<span>{int(p["games"])} games</span>' if pd.notna(p["games"]) else ""
    helmet = helmet_img(p["team"], 40) if isinstance(p["team"], str) else ""
    return (f'<div class="h2h-p">{img}<b>{html.escape(p["player"])}</b>'
            f'<span>{p["position"]} · {_years(p)}</span>{games}{helmet}</div>')


# A trick-play catch or a stray throw shouldn't add a block of near-zero rows
passers = pd.Series([a["game_attempts"], b["game_attempts"]]).max() >= 1
catchers = pd.Series([a["game_receptions"], b["game_receptions"]]).max() >= 0.5
PASSING = {"completions", "attempts", "passing_yards", "passing_tds", "interceptions"}
CATCHING = {"targets", "receptions", "receiving_yards", "receiving_tds"}
rows = ""
for col, label, places, better in STATS:
    if view == "Career totals" and col != "mint":
        places = 0
    va, vb = a[prefix + col], b[prefix + col]
    if (col in PASSING and not passers) or (col in CATCHING and not catchers):
        continue
    # skip a stat neither player has
    if col != "mint" and not any(pd.notna(v) and round(v, places) for v in (va, vb)):
        continue
    # nothing to compare when one side isn't on file
    best = [better and pd.notna(x) and pd.notna(y) and round(x, places) != round(y, places)
            and (x - y) * better > 0
            for x, y in ((va, vb), (vb, va))]
    text = ["—" if pd.isna(v) else f"{v:,.{places}f}" for v in (va, vb)]
    cells = [f'<b class="best">{t}</b>' if win else f"<b>{t}</b>" for t, win in zip(text, best)]
    rows += f'<div class="h2h-row">{cells[0]}<span>{label}</span>{cells[1]}</div>'

st.markdown(f'<div class="h2h"><div class="h2h-banner">{banner}</div><div class="h2h-top">{_top(picked[0], a)}<div class="h2h-vs">VS</div>'
            f'{_top(picked[1], b)}</div><div>{rows}</div></div>', unsafe_allow_html=True)
early = [p["player"] for p in (a, b) if p["position"] != "QB" and p["first"] == 1999]
if early:
    st.caption(f"⚠️ {' and '.join(early)}: only 1999 on is counted, so any earlier seasons are missing.")
st.caption("Regular season, whole careers. Green is the better number. MINT is our rating of how "
           "much a player added above a replacement. Running backs, receivers and tight ends are "
           "counted from 1999. Before then only quarterbacks' qualifying seasons are on file. A dash "
           "means the stat isn't on file for the whole career. A season in progress counts as one.")
