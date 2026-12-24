"""Mini game: pick two players and compare one season, per game or in total."""
import html
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils.styles import NFL_CSS
from utils.data_loader import load_weekly, get_base_dir, _file_mtime
from utils.helmets import helmet_img
from utils.mint import load_extras, history_path
from utils.nav import render_sidebar_nav

st.set_page_config(page_title="Head to Head · NFL", page_icon="🆚", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)
render_sidebar_nav(current_page="20_Head_to_Head")

BASE = get_base_dir()
RAW, DERIVED = BASE / "data" / "raw", BASE / "data" / "derived"

# (column, label, decimals, which way is better: 1 more, -1 fewer, 0 neither)
STATS = [
    ("mint_pg", "MINT", 1, 1),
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


@st.cache_data(show_spinner=False)
def _season(season: int, weekly_mtime: float, mint_mtime: float) -> pd.DataFrame:
    """One row per player: games played, then MINT and every stat, both per game
    and (with a "total_" prefix) for the whole season."""
    hist = history_path(RAW)
    w = pd.read_parquet(hist, filters=[("season", "==", season)]) if hist.exists() else pd.DataFrame()
    if w.empty:                                    # the season still being played
        w = load_weekly()
        w = w[w["season"] == season]
    w = w[w["season_type"] == "REG"].copy()
    w["fumbles"] = w[FUMBLES].fillna(0).sum(axis=1)
    cols = [c for c, *_ in STATS if c != "mint_pg"]
    by = w.groupby("player_id")
    games = by["week"].nunique()
    total = by[cols].sum()
    per = total.div(games, axis=0).join(total.add_prefix("total_"))
    per["games"] = games
    m = pd.read_parquet(DERIVED / "mint.parquet")
    m = m[m["season"] == season].set_index("player_id")
    return per.join(m[["player", "position", "team", "mint", "mint_pg"]], how="inner") \
        .sort_values("mint", ascending=False)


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
        <div class="subtitle">Two players, one season, per game or in total</div>
    </div>
</div>
""", unsafe_allow_html=True)

mint_file = DERIVED / "mint.parquet"
seasons = sorted(pd.read_parquet(mint_file, columns=["season"])["season"].unique(), reverse=True)
left, right = st.columns([1, 3])
season = int(left.selectbox("Season", seasons))
view = right.radio("Show", ["Per game", "Season totals"], horizontal=True)
per_game = view == "Per game"
table = _season(season, _file_mtime(RAW / "weekly.csv"), _file_mtime(mint_file))


def _label(pid: str) -> str:
    p = table.loc[pid]
    return f"{p['player']} · {p['position']} {p['team']}"


picked = st.multiselect("Pick two players", list(table.index), default=list(table.index[:2]),
                        max_selections=2, format_func=_label, key=f"h2h_{season}")
if len(picked) < 2:
    st.info("Pick two players to compare.")
    st.stop()

faces = load_extras(DERIVED)[1]
a, b = (table.loc[pid] for pid in picked)


def _top(pid: str, p: pd.Series) -> str:
    face = faces.get(pid)
    img = f'<img class="face" src="{html.escape(face)}" alt="">' if isinstance(face, str) else ""
    games = int(p["games"])
    return (f'<div class="h2h-p">{img}<b>{html.escape(p["player"])}</b>'
            f'<span>{p["position"]} · {p["team"]} · {games} game{"s" if games != 1 else ""}</span>'
            f'{helmet_img(p["team"], 40)}</div>')


# A trick-play catch or a stray throw shouldn't add a block of near-zero rows
passers = max(a["attempts"], b["attempts"]) >= 1
catchers = max(a["receptions"], b["receptions"]) >= 0.5
PASSING = {"completions", "attempts", "passing_yards", "passing_tds", "interceptions"}
CATCHING = {"targets", "receptions", "receiving_yards", "receiving_tds"}
rows = ""
for col, label, places, better in STATS:
    key = col
    if not per_game:
        key, places = ("mint", 1) if col == "mint_pg" else (f"total_{col}", 0)
    va, vb = a[key], b[key]
    # skip a stat neither player has, so two receivers aren't shown passing lines
    if col != "mint_pg" and not (round(va, places) or round(vb, places)):
        continue
    if (col in PASSING and not passers) or (col in CATCHING and not catchers):
        continue
    best = [better and round(x, places) != round(y, places) and (x - y) * better > 0
            for x, y in ((va, vb), (vb, va))]
    cells = [f'<b class="best">{v:.{places}f}</b>' if win else f"<b>{v:.{places}f}</b>"
             for v, win in zip((va, vb), best)]
    rows += f'<div class="h2h-row">{cells[0]}<span>{label}</span>{cells[1]}</div>'

banner = "Per game averages" if per_game else "Season totals"
st.markdown(f'<div class="h2h"><div class="h2h-banner">{banner}</div><div class="h2h-top">{_top(picked[0], a)}<div class="h2h-vs">VS</div>'
            f'{_top(picked[1], b)}</div><div>{rows}</div></div>', unsafe_allow_html=True)
st.caption(("Regular season, averaged over games played. " if per_game else
            "Regular season totals. Players with more games have more chances to add up. ")
           + "Green is the better number. MINT is our rating of how much a player added above "
           "a replacement.")
