"""Mini game: every skill player antes marbles into each game's pot and wins them
back by playing well, with a smaller prize for winning. The biggest bag leads
the MVP race."""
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
ANTE = 0.10         # of every player's bag, each time his team plays
# How each game's pot is split. Winning is only a slice, so a great game in a
# loss still pays and a passenger on a good team does not get rich.
PRIZES = {"production": 0.45, "impact": 0.45, "winning": 0.10}
EPA = ["passing_epa", "rushing_epa", "receiving_epa"]
SKILL = ["QB", "RB", "FB", "WR", "TE"]
BASE = get_base_dir()


@st.cache_data(show_spinner="Rolling the marbles...")
def _race(weekly_mtime: float, sched_mtime: float) -> pd.DataFrame:
    """One row per player per team game: ante paid, each prize won and the total.

    Both teams ante, including players who sat out. Production is shared by PPR
    points, impact by expected points added (EPA), and the winning prize goes to
    the winners by PPR points (to everyone in a tie)."""
    w = load_weekly()
    w = w[(w["season"] == SEASON) & (w["season_type"] == "REG") & w["position"].isin(SKILL)]
    w = w.assign(epa=w[EPA].fillna(0).sum(axis=1), pts=w["fantasy_points_ppr"].fillna(0))
    box = {k: g for k, g in w.groupby(["week", "recent_team"])}
    d = load_schedules()
    d = d[(d["season"] == SEASON) & (d["game_type"] == "REG") & d["home_score"].notna()]
    bag, who, log = {}, {}, []
    for g in d.sort_values(["week", "gameday"]).itertuples():
        home, away = box.get((g.week, g.home_team)), box.get((g.week, g.away_team))
        if home is None or away is None:
            continue                    # no box score yet
        played = {r.player_id: r for r in pd.concat([home, away]).itertuples()}
        for pid, r in played.items():
            bag.setdefault(pid, START)
            who[pid] = (r.player_display_name, r.position, r.recent_team, r.headshot_url)
        margin = {g.home_team: g.home_score - g.away_score,
                  g.away_team: g.away_score - g.home_score}
        ante = {pid: bag[pid] * ANTE for pid, info in who.items() if info[2] in margin}
        pot = sum(ante.values())
        pts = {pid: max(r.pts, 0.0) for pid, r in played.items()}
        claims = {
            "production": pts,
            "impact": {pid: max(r.epa, 0.0) for pid, r in played.items()},
            "winning": {pid: p for pid, p in pts.items() if margin[who[pid][2]] >= 0},
        }
        won = {}
        for prize, claim in claims.items():
            total = sum(claim.values())
            won[prize] = {pid: pot * PRIZES[prize] * c / total for pid, c in claim.items()} if total else {}
        for pid, paid in ante.items():
            name, pos, team, face = who[pid]
            got = [won[prize].get(pid, 0.0) for prize in PRIZES]
            bag[pid] += sum(got) - paid
            m, r = margin[team], played.get(pid)
            score = (g.home_score, g.away_score) if team == g.home_team else (g.away_score, g.home_score)
            log.append((pid, name, pos, team, face, int(g.week),
                        g.away_team if team == g.home_team else g.home_team,
                        f"{'W' if m > 0 else 'L' if m < 0 else 'T'} {int(score[0])}-{int(score[1])}",
                        r.pts if r else None, r.epa if r else None, -paid, *got, bag[pid]))
    return pd.DataFrame(log, columns=["player_id", "player", "position", "team", "face", "week",
                                      "opp", "result", "ppr", "epa", "ante", *PRIZES, "marbles"])


def _standings(log: pd.DataFrame, week: int) -> pd.DataFrame:
    """Latest row per player through `week`, biggest bag first."""
    log = log[log["week"] <= week]
    s = log.groupby("player_id", as_index=False).last()
    s = s.drop(columns=list(PRIZES)).merge(
        log.groupby("player_id", as_index=False)[list(PRIZES)].sum(), on="player_id")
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
.mr-bar { height: 100%; display: flex; min-width: 12px; }
.mr-bar i, .mr-key i { display: block; height: 12px;
  background: radial-gradient(circle at 5px 4px, #fffa 0 1.5px, transparent 2.5px) 0 0 / 12px 12px,
              radial-gradient(circle at 6px 6px, var(--c) 0 5px, transparent 6px) 0 0 / 12px 12px; }
.mr-key { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 0.85rem; margin-bottom: 8px; }
.mr-key span { display: flex; align-items: center; gap: 6px; }
.mr-key i { width: 12px; }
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
        <div class="subtitle">Ball out, take their marbles. Biggest bag wins the race</div>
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
- Each time his team plays, he antes **{ANTE:.0%}** of his bag into that game's pot, even if
  he sits out. Both teams' marbles go in, so beating loaded opponents pays more.
- **Production ({PRIZES["production"]:.0%} of the pot)** is shared by PPR points, win or lose.
- **Impact ({PRIZES["impact"]:.0%})** is shared by expected points added (EPA): how much his plays
  helped his team score. A game below zero earns none of it.
- **Winning ({PRIZES["winning"]:.0%})** goes only to the winning team, shared by PPR points.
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

COLORS = {"production": "#b83a30", "impact": "#c98a14", "winning": "#2e6b3a"}
st.markdown('<div class="mr-key"><b>Winnings from</b>' + "".join(
    f'<span><i style="--c:{c}"></i>{k.capitalize()}</span>' for k, c in COLORS.items())
    + "</div>", unsafe_allow_html=True)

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
    bar = "".join(f'<i style="--c:{c};flex:{getattr(r, k):.2f} 0 0"></i>' for k, c in COLORS.items())
    rows += (f'<div class="mr-row"><div class="mr-rank">{place}</div>{face}'
             f'{helmet_img(r.team, size=44)}'
             f'<div><div class="mr-name">{html.escape(r.player)}</div>'
             f'<div class="mr-sub">{r.position} · {r.team}{note}</div>'
             f'<div class="mr-track"><div class="mr-bar" style="width:{r.marbles / top:.0%}">{bar}</div></div></div>'
             f'<div class="mr-total">{r.marbles:.0f}<small style="color:{color}">{arrow}</small></div></div>')
st.markdown(rows, unsafe_allow_html=True)

st.subheader("Open a bag")
names = dict(zip(shown["player_id"], shown["player"]))
who = st.selectbox("Player", list(names), format_func=names.get)
games = log[(log["player_id"] == who) & (log["week"] <= week)]
st.dataframe(
    games[["week", "opp", "result", "ppr", "epa", "ante", *PRIZES, "marbles"]],
    hide_index=True, use_container_width=True,
    column_config={
        "week": "Week", "opp": "Opponent", "result": "Result",
        "ppr": st.column_config.NumberColumn("PPR points", format="%.1f"),
        "epa": st.column_config.NumberColumn("EPA", format="%.1f"),
        "ante": st.column_config.NumberColumn("Ante", format="%.0f"),
        **{k: st.column_config.NumberColumn(k.capitalize(), format="%+.0f") for k in PRIZES},
        "marbles": st.column_config.NumberColumn("Bag after", format="%.0f"),
    })
