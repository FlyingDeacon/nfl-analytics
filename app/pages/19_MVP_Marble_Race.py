"""Mini game: every skill player starts with a bag of marbles and takes them
from whoever his team beats. The biggest bag leads the MVP race."""
import html
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils.styles import NFL_CSS
from utils.data_loader import load_weekly, load_schedules, get_base_dir, _file_mtime
from utils.helmets import helmet_img
from utils.nav import render_sidebar_nav

st.set_page_config(page_title="MVP Marble Race · NFL", page_icon="🔮", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)
render_sidebar_nav(current_page="19_MVP_Marble_Race")

SEASON = 2026
START = 100.0
HOME_SHARE, ROAD_SHARE = 0.20, 0.25     # of each loser's marbles; road wins pay more
SKILL = ["QB", "RB", "FB", "WR", "TE"]
BASE = get_base_dir()


@st.cache_data(show_spinner="Rolling the marbles...")
def _race(weekly_mtime: float, sched_mtime: float) -> pd.DataFrame:
    """One row per player per game: marbles won or lost and the total after it.

    In each decided game every skill player on the losing side puts a share of
    his marbles in the pot, and the winners split it by PPR points that day."""
    w = load_weekly()
    w = w[(w["season"] == SEASON) & (w["season_type"] == "REG") & w["position"].isin(SKILL)]
    box = {k: g for k, g in w.groupby(["week", "recent_team"])}
    d = load_schedules()
    d = d[(d["season"] == SEASON) & (d["game_type"] == "REG") & d["home_score"].notna()]
    bag, log = {}, []
    for g in d.sort_values(["week", "gameday"]).itertuples():
        sides = {t: box.get((g.week, t)) for t in (g.home_team, g.away_team)}
        if any(v is None for v in sides.values()):
            continue                    # no box score yet
        for side in sides.values():
            for pid in side["player_id"]:
                bag.setdefault(pid, START)
        change = {}
        if g.home_score != g.away_score:
            home_won = g.home_score > g.away_score
            win, lose = (g.home_team, g.away_team) if home_won else (g.away_team, g.home_team)
            share = HOME_SHARE if home_won or g.location == "Neutral" else ROAD_SHARE
            pts = sides[win]["fantasy_points_ppr"].clip(lower=0)
            if pts.sum() > 0:
                pot = 0.0
                for pid in sides[lose]["player_id"]:
                    change[pid] = -bag[pid] * share
                    pot -= change[pid]
                for pid, p in zip(sides[win]["player_id"], pts):
                    change[pid] = pot * p / pts.sum()
        for team, side in sides.items():
            opp = g.away_team if team == g.home_team else g.home_team
            mine, theirs = ((g.home_score, g.away_score) if team == g.home_team
                            else (g.away_score, g.home_score))
            result = "W" if mine > theirs else "L" if mine < theirs else "T"
            for r in side.itertuples():
                bag[r.player_id] += change.get(r.player_id, 0.0)
                log.append((r.player_id, r.player_display_name, r.position, team,
                            r.headshot_url, int(g.week), opp,
                            f"{result} {int(mine)}-{int(theirs)}", r.fantasy_points_ppr,
                            change.get(r.player_id, 0.0), bag[r.player_id]))
    return pd.DataFrame(log, columns=["player_id", "player", "position", "team", "face",
                                      "week", "opp", "result", "ppr", "change", "marbles"])


def _standings(log: pd.DataFrame, week: int) -> pd.DataFrame:
    """Latest row per player through `week`, biggest bag first."""
    s = log[log["week"] <= week].groupby("player_id", as_index=False).last()
    s = s.sort_values("marbles", ascending=False).reset_index(drop=True)
    s["rank"] = s.index + 1
    return s


@st.cache_data(show_spinner=False)
def _mint_ranks(mtime: float) -> dict:
    t = pd.read_parquet(BASE / "data" / "derived" / "mint.parquet")
    t = t[t["season"] == SEASON]
    return dict(zip(t["player_id"], t["mint"].rank(ascending=False, method="min").astype(int)))


st.markdown("""<style>
.mr-row { display: grid; grid-template-columns: 34px 52px 44px minmax(0, 1fr) 86px;
  align-items: center; gap: 10px; border: 2px solid var(--ink); border-radius: 8px;
  background: var(--stock-light); padding: 6px 12px; margin-bottom: 6px;
  box-shadow: 3px 3px 0 var(--ink); }
.mr-rank { font-family: var(--font-display); font-size: 1.25rem; text-align: center; }
.mr-face { width: 52px; height: 52px; object-fit: cover; border-radius: 50%; }
.mr-name { font-family: var(--font-display); text-transform: uppercase; line-height: 1.2; }
.mr-sub { font-size: 0.75rem; opacity: 0.75; }
.mr-track { height: 12px; margin-top: 4px; }
.mr-bar { height: 100%; border-radius: 6px; min-width: 12px;
  background: radial-gradient(circle at 6px 4px, #fff8 0 2px, transparent 3px) 0 0 / 12px 12px,
              radial-gradient(circle at 6px 6px, var(--red) 0 5px, transparent 6px) 0 0 / 12px 12px; }
.mr-total { font-family: var(--font-display); font-size: 1.35rem; text-align: right;
  line-height: 1.1; }
.mr-total small { display: block; font-size: 0.75rem; }
@media (max-width: 640px) {
  .mr-row { grid-template-columns: 26px 44px minmax(0, 1fr) 60px; gap: 6px; padding: 6px 8px; }
  .mr-row .helmet { display: none; }
  .mr-face { width: 44px; height: 44px; }
}
</style>""", unsafe_allow_html=True)

st.markdown("""
<div class="nfl-page-header">
    <div class="icon">🔮</div>
    <div>
        <div class="title">MVP Marble Race</div>
        <div class="subtitle">Win the game, take their marbles. Biggest bag wins the race</div>
    </div>
</div>
<div class="gold-rule"></div>
""", unsafe_allow_html=True)

log = _race(_file_mtime(BASE / "data" / "raw" / "weekly.csv"),
            _file_mtime(BASE / "data" / "raw" / "schedules.csv"))
if log.empty:
    st.info(f"The race starts after the first {SEASON} games.")
    st.stop()

with st.expander("House rules"):
    st.markdown(f"""
- Every quarterback, running back, receiver and tight end starts with **{START:.0f} marbles**.
- When a team loses, each of its players who got on the stat sheet gives up
  **{HOME_SHARE:.0%}** of his marbles, or **{ROAD_SHARE:.0%}** if the winner was on the road.
- The winners split that pot by the **PPR points** each scored in the game, so the
  player who did the most takes the most.
- Ties, byes and games you miss leave your bag alone.
""")

c1, c2 = st.columns(2)
weeks = sorted(log["week"].unique())
week = c1.select_slider("Through week", options=weeks, value=weeks[-1]) if len(weeks) > 1 else weeks[0]
group = c2.radio("Who's racing", ["Everyone", "QB", "RB", "WR", "TE"], horizontal=True)

table = _standings(log, week)
before = _standings(log, week - 1)
was = dict(zip(before["player_id"], before["rank"]))
mint = _mint_ranks(_file_mtime(BASE / "data" / "derived" / "mint.parquet"))
shown = table if group == "Everyone" else table[table["position"] == group]
shown = shown.head(15)

top = shown["marbles"].max()
rows = ""
for place, r in enumerate(shown.itertuples(), 1):
    moved = was.get(r.player_id, r.rank) - r.rank
    arrow = f"▲{moved}" if moved > 0 else f"▼{-moved}" if moved < 0 else "–"
    color = "#2e6b3a" if moved > 0 else "var(--red)" if moved < 0 else "inherit"
    face = (f'<img class="mr-face" src="{html.escape(r.face)}" alt="">'
            if isinstance(r.face, str) and r.face else "<span></span>")
    # MINT ranks the whole season, so only show it beside the latest standings
    note = (f" · MINT #{mint[r.player_id]}"
            if week == weeks[-1] and r.player_id in mint else "")
    rows += (f'<div class="mr-row"><div class="mr-rank">{place}</div>{face}'
             f'{helmet_img(r.team, size=44)}'
             f'<div><div class="mr-name">{html.escape(r.player)}</div>'
             f'<div class="mr-sub">{r.position} · {r.team}{note}</div>'
             f'<div class="mr-track"><div class="mr-bar" style="width:{r.marbles / top:.0%}"></div></div></div>'
             f'<div class="mr-total">{r.marbles:.0f}<small style="color:{color}">{arrow}</small></div></div>')
st.markdown(rows, unsafe_allow_html=True)

st.subheader("Open a bag")
names = dict(zip(shown["player_id"], shown["player"]))
who = st.selectbox("Player", list(names), format_func=names.get)
games = log[(log["player_id"] == who) & (log["week"] <= week)]
st.dataframe(
    games[["week", "opp", "result", "ppr", "change", "marbles"]],
    hide_index=True, use_container_width=True,
    column_config={
        "week": "Week", "opp": "Opponent", "result": "Result",
        "ppr": st.column_config.NumberColumn("PPR points", format="%.1f"),
        "change": st.column_config.NumberColumn("Marbles won or lost", format="%+.0f"),
        "marbles": st.column_config.NumberColumn("Bag after", format="%.0f"),
    })
