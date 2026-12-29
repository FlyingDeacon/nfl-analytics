"""Mini game: every game hands out a pot of marbles to the players who played
best, with a smaller share for winning. Crowns add a bonus at season's end, and
the biggest bag leads the MVP race."""
import base64
import html
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils.styles import NFL_CSS
from utils.data_loader import load_weekly, load_schedules, load_divisions, get_base_dir, _file_mtime
from utils.helmets import helmet_img
from utils.awards import MVP, career_legend_icon, honors_icon, legend_icon
from utils.mint import load_extras
from utils.nav import render_sidebar_nav

st.set_page_config(page_title="MVP Marble Race · NFL", page_icon="🔮", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)
render_sidebar_nav(current_page="19_MVP_Marble_Race")

SEASONS = list(range(2026, 2014, -1))
# Every game pays out the same, so a week 1 game counts as much as a week 18 one
POT = 300.0
# How each game's pot is split. Winning is only a slice, so a great game in a
# loss still pays and a passenger on a good team does not get rich.
PRIZES = {"production": 0.45, "impact": 0.45, "winning": 0.10}
# Column headings that say how each prize is worked out
HEADINGS = {"production": "Production (Yds+TD−TO)", "impact": "Impact (EPA)",
            "winning": "Winning (Team W)"}
EPA = ["passing_epa", "rushing_epa", "receiving_epa"]
# Production score: what each stat is worth. Passing yards count half because
# the receiver shares the credit for them.
SCORE = {"passing_yards": 0.5, "rushing_yards": 1, "receiving_yards": 1,
         "passing_tds": 20, "rushing_tds": 20, "receiving_tds": 20,
         "interceptions": -45, "sack_fumbles_lost": -45,
         "rushing_fumbles_lost": -45, "receiving_fumbles_lost": -45}
# End-of-season bonus for leading the league in one of these
CROWN = 25
CROWNS = {"passing_yards": "Passing yards", "passing_tds": "Passing TDs",
          "rushing_yards": "Rushing yards", "rushing_tds": "Rushing TDs",
          "receiving_yards": "Receiving yards", "receiving_tds": "Receiving TDs"}
# The (yards, touchdowns) each position is judged on for the honors icons
POSITION_STATS = {"QB": ("passing_yards", "passing_tds"), "RB": ("rushing_yards", "rushing_tds"),
                  "WR": ("receiving_yards", "receiving_tds"),
                  "TE": ("receiving_yards", "receiving_tds")}
# How well the voters did, by where their MVP finished in marbles (worst place, grade)
GRADES = [(1, "Nailed it", "good"), (3, "Near miss", "near"), (6, "Big miss", "bad"),
          (10**6, "Egregious", "bad")]
# One wisecrack a year, aimed at the voters
QUIPS = {
    2015: "Forty-five touchdowns, a 15-1 record and a whole lot of dabbing. Tom Brady edged him "
          "by a whisker in marbles, but nobody ever did his dance at a wedding.",
    2016: "Dak Prescott was a rookie, and the marbles had him ahead of Matt Ryan. The voters "
          "apparently asked to see some ID.",
    2017: "The voters took Tom Brady. The marbles took Carson Wentz, who missed the last three "
          "games and still finished 33 ahead.",
    2018: "Fifty touchdown passes. A golden retriever could have filled out this ballot.",
    2019: "He led the league in touchdown passes and ran like the building was on fire. "
          "Even the voters couldn't mess this one up.",
    2020: "Forty-eight touchdowns, five picks. Patrick Mahomes finished 69 marbles clear, but "
          "nobody is going to riot over that.",
    2021: "Brady led the league in passing yards and touchdowns. The voters looked at that and "
          "said, \"Yes, but have you considered the other guy?\"",
    2022: "Most yards, most touchdowns, most marbles. It was an open-book test and they passed.",
    2023: "Dak Prescott threw a league-best 36 touchdowns. The winner threw 24. "
          "Math is hard, and so is voting.",
    2024: "Lamar Jackson threw 41 touchdowns and four interceptions. The voters must have been "
          "holding the box score upside down.",
    2025: "They took the guy who led the league in yards and touchdowns. How original. "
          "The marbles had a crush on the kid.",
}
SKILL = ["QB", "RB", "FB", "WR", "TE"]
# Marks a week paid as rest credit
REST = "🛌"
# 2015's schedule file has no playoff games to read these from
PLAYOFFS_2015 = ["NE", "DEN", "CIN", "HOU", "KC", "PIT", "CAR", "ARI", "MIN", "WAS", "SEA", "GB"]
BASE = get_base_dir()


@st.cache_data(show_spinner="Rolling the marbles...")
def _race(season: int, weekly_mtime: float, sched_mtime: float) -> pd.DataFrame:
    """One row per player per team game: each prize won and the running total.

    Players who sat out still get a row, with nothing won, except in the final week:
    on a playoff team they get their average week as rest credit. Production is shared by
    production score, impact by expected points added (EPA), and the winning
    prize goes to the winners by production score (to everyone in a tie)."""
    w = _stats(season)
    w = w[(w["season"] == season) & (w["season_type"] == "REG") & w["position"].isin(SKILL)]
    w = w.assign(epa=w[EPA].fillna(0).sum(axis=1), pts=w[list(SCORE)].fillna(0).mul(pd.Series(SCORE)).sum(axis=1))
    box = {k: g for k, g in w.groupby(["week", "recent_team"])}
    # who played for whom, so a traded player never gets two rows in one week
    suited = dict(zip(zip(w["week"], w["player_id"]), w["recent_team"]))
    d = _games(season)
    d = d[(d["season"] == season) & (d["game_type"] == "REG") & d["home_score"].notna()]
    bag, who, log, form = {}, {}, [], {}
    every = _games(season)
    every = every[every["season"] == season]
    final_week = every.loc[every["game_type"] == "REG", "week"].max()
    post = every[every["game_type"] != "REG"]
    playoffs = set(PLAYOFFS_2015) if season == 2015 else set(post["home_team"]) | set(post["away_team"])
    for g in d.sort_values(["week", "gameday"]).itertuples():
        home, away = box.get((g.week, g.home_team)), box.get((g.week, g.away_team))
        if home is None or away is None:
            continue                    # no box score yet
        played = {r.player_id: r for r in pd.concat([home, away]).itertuples()}
        for pid, r in played.items():
            bag.setdefault(pid, 0.0)
            who[pid] = (r.player_display_name, r.position, r.recent_team, r.headshot_url)
        margin = {g.home_team: g.home_score - g.away_score,
                  g.away_team: g.away_score - g.home_score}
        rostered = [pid for pid, info in who.items()
                    if info[2] in margin and suited.get((g.week, pid), info[2]) == info[2]]
        pts = {pid: max(r.pts, 0.0) for pid, r in played.items()}
        claims = {
            "production": pts,
            "impact": {pid: max(r.epa, 0.0) for pid, r in played.items()},
            "winning": {pid: p for pid, p in pts.items() if margin[who[pid][2]] >= 0},
        }
        won = {}
        for prize, claim in claims.items():
            total = sum(claim.values())
            won[prize] = {pid: POT * PRIZES[prize] * c / total for pid, c in claim.items()} if total else {}
        for pid in rostered:
            name, pos, team, face = who[pid]
            got = [won[prize].get(pid, 0.0) for prize in PRIZES]
            m, r = margin[team], played.get(pid)
            rest = 0.0
            if r:
                form.setdefault(pid, []).append(sum(got))
            elif g.week == final_week and team in playoffs and form.get(pid):
                rest = sum(form[pid]) / len(form[pid])
            bag[pid] += sum(got) + rest
            score = (g.home_score, g.away_score) if team == g.home_team else (g.away_score, g.home_score)
            log.append((pid, name, pos, team, face, int(g.week),
                        g.away_team if team == g.home_team else g.home_team,
                        f"{'W' if m > 0 else 'L' if m < 0 else 'T'} {int(score[0])}-{int(score[1])}",
                        r.pts if r else None, r.epa if r else None, bag[pid] - sum(got) - rest, *got,
                        rest, bag[pid]))
    return pd.DataFrame(log, columns=["player_id", "player", "position", "team", "face", "week",
                                      "opp", "result", "score", "epa", "start",
                                      *PRIZES, "rest", "marbles"])


def _stats(season: int) -> pd.DataFrame:
    """One season's weekly player stats. The site's main files start in 2016, so
    2015 comes from the MINT history file."""
    if season >= 2016:
        w = load_weekly()
        return w[w["season"] == season]
    return pd.read_parquet(BASE / "data" / "raw" / "mint_history.parquet",
                           filters=[("season", "==", season)])


def _games(season: int) -> pd.DataFrame:
    """One season's schedule and scores (2015 has its own small file)."""
    if season >= 2016:
        d = load_schedules()
        return d[d["season"] == season]
    return pd.read_csv(BASE / "data" / "raw" / f"schedules_{season}.csv")


@st.cache_data(show_spinner=False)
def _crowns(season: int, weekly_mtime: float, sched_mtime: float) -> tuple:
    """({stat: (leading total, [player ids])}, {player id: (led yards, led TDs)}
    among players at the same position, whether the regular season is over)."""
    w = _stats(season)
    w = w[(w["season"] == season) & (w["season_type"] == "REG") & w["position"].isin(SKILL)]
    sums = w.groupby("player_id")[list(CROWNS)].sum()
    spot = w.groupby("player_id")["position"].last().replace("FB", "RB")
    led = {}
    for pos, stats in POSITION_STATS.items():
        peers = sums[spot == pos]
        for n, stat in enumerate(stats):
            for pid in peers.index[peers[stat] == peers[stat].max()]:
                led.setdefault(pid, [False, False])[n] = True
    d = _games(season)
    d = d[(d["season"] == season) & (d["game_type"] == "REG")]
    return ({k: (int(sums[k].max()), list(sums.index[sums[k] == sums[k].max()])) for k in CROWNS},
            {pid: tuple(v) for pid, v in led.items()},
            bool(d["home_score"].notna().all()))


@st.cache_data(show_spinner=False)
def _season_stats(season: int, weekly_mtime: float) -> pd.DataFrame:
    """Regular-season totals per player, with turnovers and EPA added up."""
    w = _stats(season)
    w = w[(w["season_type"] == "REG") & w["position"].isin(SKILL)]
    t = w.groupby("player_id")[[*SCORE, *EPA]].sum()
    t["turnovers"] = t[[k for k, v in SCORE.items() if v < 0]].sum(axis=1)
    t["epa"] = t[EPA].sum(axis=1)
    return t


def _division_winner(teams: list, games: pd.DataFrame, conf: set) -> str:
    """First place under the NFL's division tiebreakers, down to strength of schedule."""
    def pct(team, versus=None, table=games):
        g = table[(table["team"] == team) & (True if versus is None else table["opp"].isin(versus))]
        return g["won"].mean() if len(g) else 0.0

    foes = {t: list(games.loc[games["team"] == t, "opp"]) for t in teams}
    beat = {t: list(games.loc[(games["team"] == t) & (games["won"] == 1), "opp"]) for t in teams}
    overall = games.groupby("team")["won"].mean()
    left = list(teams)
    tests = [lambda t: pct(t), lambda t: pct(t, [x for x in left if x != t]), lambda t: pct(t, teams),
             lambda t: pct(t, set.intersection(*(set(foes[x]) for x in left))),
             lambda t: pct(t, conf),
             lambda t: overall[beat[t]].mean() if beat[t] else 0.0,
             lambda t: overall[foes[t]].mean()]
    n = 0
    while len(left) > 1 and n < len(tests):
        got = {t: round(tests[n](t), 6) for t in left}
        ahead = [t for t in left if got[t] == max(got.values())]
        # Once a tie shrinks, the teams still level start again from head-to-head
        n = 1 if len(ahead) < len(left) and n else n + 1
        left = ahead
    return left[0]


@st.cache_data(show_spinner=False)
def _team_crowns(season: int, sched_mtime: float) -> tuple:
    """({division: leading team}, [teams with the best record], {team: "14-3"})."""
    d = _games(season)
    d = d[(d["game_type"] == "REG") & d["home_score"].notna()]
    home = pd.DataFrame({"team": d["home_team"], "opp": d["away_team"], "by": d["home_score"] - d["away_score"]})
    away = pd.DataFrame({"team": d["away_team"], "opp": d["home_team"], "by": d["away_score"] - d["home_score"]})
    games = pd.concat([home, away], ignore_index=True)
    games["won"] = (games["by"] > 0) + 0.5 * (games["by"] == 0)
    if games.empty:
        return {}, [], {}
    record = {}
    for team, by in games.groupby("team")["by"]:
        w, l, t = int((by > 0).sum()), int((by < 0).sum()), int((by == 0).sum())
        record[team] = f"{w}-{l}" + (f"-{t}" if t else "")
    divs = load_divisions()
    champs = {}
    for (conf, div), g in divs.groupby(["conference", "division"]):
        champs[div] = _division_winner(list(g["team_abbr"]), games,
                                       set(divs.loc[divs["conference"] == conf, "team_abbr"]))
    pct = games.groupby("team")["won"].mean().round(6)
    return champs, list(pct.index[pct == pct.max()]), record


def _by_week(log: pd.DataFrame) -> pd.DataFrame:
    """Marbles after every week, one row per player; a bye carries the bag over."""
    return log.pivot_table(index="player_id", columns="week", values="marbles",
                           aggfunc="last").ffill(axis=1)


def _face(url, cls: str, title: str = "") -> str:
    if not (isinstance(url, str) and url):
        return f'<span class="{cls}"></span>'
    return f'<img class="{cls}" src="{html.escape(url)}" alt="{html.escape(title)}" title="{html.escape(title)}">'


@st.cache_data(show_spinner=False)
def _mint_ranks(season: int, mtime: float) -> dict:
    t = pd.read_parquet(BASE / "data" / "derived" / "mint.parquet")
    t = t[t["season"] == season]
    return dict(zip(t["player_id"], t["mint"].rank(ascending=False, method="min").astype(int)))


st.markdown("""<style>
.lb-wrap { border: 3px solid var(--ink); border-radius: 10px; box-shadow: 5px 5px 0 var(--ink);
  overflow-x: auto; background: var(--stock-light); margin: 0 6px 1.4rem 0; }
.lb-wrap table { border-collapse: separate; border-spacing: 0; width: 100%; margin: 0 !important;
  table-layout: fixed; min-width: 940px; display: table !important; overflow: visible !important;
  border: 0 !important; box-shadow: none !important; }
.lb-wrap th, .lb-wrap td { border: 0 !important; border-bottom: 1px solid #2b211c33 !important;
  border-right: 1px solid #2b211c1f !important; padding: 3px 0 !important; text-align: center;
  height: 42px; font-size: 0.85rem; background: var(--stock-light); color: var(--ink); }
.lb-wrap thead th { background: #2e6b3a; color: #fff !important; height: 34px;
  font-family: var(--font-display); font-weight: 400; }
.lb-wrap tr:last-child td { border-bottom: 0 !important; }
.lb-wrap td { height: 58px; }
.lb-wrap .place { position: sticky; left: 0; z-index: 2; width: 44px;
  font-family: var(--font-display); font-size: 1.1rem; border-right: 3px solid var(--ink) !important; }
.lb-wrap .now { position: sticky; right: 0; z-index: 2; width: 180px; text-align: left;
  padding: 3px 8px !important; border-left: 3px solid var(--ink) !important; }
.lb-wrap tbody tr:first-child td { background: var(--mustard-soft); }
.lb-c { transition: opacity 0.15s; cursor: default; }
.lb-c span { display: block; font-size: 0.72rem; font-weight: 600; line-height: 1.1;
  white-space: nowrap; }
.lb-c span b { font-size: 0.6rem; margin-left: 1px; }
.cr-row { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px;
  margin: 0 6px 1.2rem 0; }
.cr { border: 2px solid var(--ink); border-radius: 8px; background: var(--stock-light);
  box-shadow: 3px 3px 0 var(--ink); padding: 8px; text-align: center; }
.cr small { display: block; font-weight: 600; }
.cr-f { display: flex; flex-wrap: wrap; justify-content: center; gap: 4px; margin: 4px 0; }
.cr .lb-face { width: 44px; height: 44px; margin: 0; }
.cr b { display: block; font-family: var(--font-display); font-weight: 400; font-size: 0.9rem;
  line-height: 1.15; }
.cr span { font-size: 0.85rem; }
.cr-row.cr-teams { grid-template-columns: 1fr 3fr; }
.cr-t { display: flex; flex-wrap: wrap; justify-content: space-evenly; gap: 6px 10px; margin-top: 4px; }
.cr-t > div { min-width: 62px; }
.cr-t span { white-space: nowrap; }
@media (max-width: 900px) { .cr-row.cr-teams { grid-template-columns: 1fr !important; } .cr-row { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.vs-row { display: grid; grid-template-columns: repeat(auto-fill, minmax(205px, 1fr)); gap: 14px;
  margin: 0 6px 1rem 0; }
@media (max-width: 640px) {           /* side by side, swipe for more */
  .vs-row { display: flex; overflow-x: auto; padding: 0 6px 8px 0; margin-right: 0; }
  .vs { flex: 0 0 225px; }
}
.vs { border: 3px solid var(--ink); border-radius: 10px; background: var(--stock-light);
  box-shadow: 4px 4px 0 var(--ink); overflow: hidden; display: flex; flex-direction: column; }
.vs-top { display: flex; align-items: center; gap: 6px; padding: 8px; background: var(--mustard-soft);
  border-bottom: 3px solid var(--ink); min-height: 76px; }
.vs-top em { font-family: var(--font-display); font-style: normal; font-size: 1.05rem; }
.vs-top .lb-face { width: 50px; height: 50px; margin: 0; flex: none; }
.vs-top > div { flex: 1; min-width: 0; }
.vs-top b { display: block; font-family: var(--font-display); font-weight: 400; font-size: 0.92rem;
  line-height: 1.1; }
.vs-top span, .vs-bag span, .vs-won span { font-size: 0.78rem; }
.vs-top .lb-mvp { height: 42px; flex: none; }
.vs-bag { text-align: center; padding: 8px 8px 4px; }
.vs-bag b { font-family: var(--font-display); font-weight: 400; font-size: 1.7rem; line-height: 1; }
.vs-bag span { display: block; }
.vs-won { text-align: center; padding: 4px 8px 8px; line-height: 1.3; min-height: 62px; }
.vs table { width: 100%; margin: 0 !important; border-collapse: collapse; display: table !important;
  border: 0 !important; box-shadow: none !important; margin-top: auto !important; }
.vs td { border: 0 !important; border-top: 1px solid #2b211c33 !important; padding: 4px 8px !important;
  font-size: 0.85rem; background: transparent !important; color: var(--ink); height: 28px; }
.vs td:first-child { white-space: nowrap; }
.vs td:nth-child(2) { text-align: right; white-space: nowrap; padding: 0 !important; }
.vs td:nth-child(3) { text-align: right; font-weight: 700; width: 58px; }
.vs td.up { color: var(--kelly) !important; }
.lb-c { position: relative; }
.lb-mvp { height: 20px; width: auto; }
.lb-c .lb-mvp { position: absolute; top: -3px; right: 1px; }
.lb-now .lb-mvp { position: static; height: 26px; }
.lb-rest { font-style: normal; font-size: 0.95rem; line-height: 1; cursor: default; }
.lb-c .lb-rest { position: absolute; top: -3px; left: 1px; }
.lb-now .lb-won .lb-rest { position: static; }
.bg-w i.rest { background: var(--mustard); }
.lb-crown { height: 17px; width: auto; vertical-align: middle; }
.lb-won { flex: none; margin-left: auto; display: flex; flex-direction: column; align-items: center;
  gap: 2px; text-align: center; }
.lb-won .lb-crown { display: block; margin: 0 auto; }
.lb-verdict { display: flex; align-items: center; gap: 14px; border: 3px solid var(--ink);
  border-radius: 10px; box-shadow: 5px 5px 0 var(--ink); background: var(--stock-light);
  padding: 10px 16px; margin: 0 6px 1rem 0; }
.lb-verdict .lb-mvp { height: 56px; flex: none; }
.lb-verdict p { margin: 4px 0 0; font-style: italic; }
.lb-stamp { flex: none; margin-left: auto; transform: rotate(-4deg); text-align: center;
  font-family: var(--font-display); font-size: 1.35rem; line-height: 1.1; text-transform: uppercase;
  color: var(--c); border: 3px solid var(--c); border-radius: 8px; padding: 6px 14px; }
.lb-stamp small { display: block; font-size: 0.65rem; }
.lb-stamp.good { --c: var(--kelly); } .lb-stamp.near { --c: var(--orange); }
.lb-stamp.bad { --c: var(--red); }
@media (max-width: 640px) {
  .lb-verdict { flex-wrap: wrap; }
  .lb-verdict > div:not(.lb-stamp) { flex: 1 1 200px; }
  .lb-stamp { margin: 0 auto; }
}
.lb-now { display: flex; align-items: center; gap: 6px; }
.lb-now .lb-face { margin: 0 auto; flex: none; }
.lb-stack { flex: none; text-align: center; }
.lb-hon { height: 18px; width: auto; vertical-align: middle; }
.lb-now b { display: block; font-family: var(--font-display); font-weight: 400; font-size: 0.85rem;
  line-height: 1.1; }
.lb-face { width: 36px; height: 36px; object-fit: contain; display: block; margin: 0 auto 2px; }
.lb-key { font-size: 0.85rem; margin-bottom: 8px; }
.bg-chart { display: flex; align-items: flex-end; gap: 6px; border: 3px solid var(--ink);
  border-radius: 10px; box-shadow: 5px 5px 0 var(--ink); background: var(--stock-light);
  padding: 12px 12px 6px; margin: 0 6px 1.2rem 0; overflow-x: auto; }
.bg-w { flex: 1 0 30px; text-align: center; }
.bg-w span, .bg-w small { display: block; font-size: 0.75rem; font-weight: 600; }
.bg-w i { display: block; border-radius: 4px 4px 0 0; background: var(--mustard); }
.bg-w i.gain { background: var(--kelly); } .bg-w i.loss { background: var(--red); }
.bg-w i.idle { background: var(--border); }
.bg-steps { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px;
  margin: 0 6px 0.6rem 0; }
.bg-step { border: 2px solid var(--ink); border-radius: 8px; background: var(--stock-light);
  box-shadow: 3px 3px 0 var(--ink); padding: 8px 10px; }
.bg-step.end { background: var(--mustard-soft); }
.bg-step small { display: block; font-weight: 600; }
.bg-step b { display: block; font-family: var(--font-display); font-weight: 400;
  font-size: 1.5rem; line-height: 1.25; }
.bg-step.gain b { color: var(--kelly); } .bg-step.loss b { color: var(--red); }
.bg-step span { display: block; font-size: 0.78rem; line-height: 1.25; }
@media (max-width: 900px) { .bg-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.up { color: var(--kelly); } .down { color: var(--red); }
@media (max-width: 640px) {
  .lb-wrap table { min-width: 880px; }
  .lb-wrap .place { width: 32px; }
  .lb-wrap .now { width: 136px; padding: 3px 5px !important; }
  .lb-now { gap: 4px; } .lb-now .lb-face { width: 28px; height: 28px; }
  .lb-now b { font-size: 0.68rem; } .lb-now span { font-size: 0.65rem; }
}
</style>""", unsafe_allow_html=True)

st.markdown("""
<div class="nfl-page-header">
    <div class="icon">🔮</div>
    <div>
        <div class="title">MVP Marble Race</div>
        <div class="subtitle">Ball out, stack up marbles. Biggest bag wins the race</div>
    </div>
</div>
<div class="gold-rule"></div>
""", unsafe_allow_html=True)

SEASON = st.columns([1, 3])[0].selectbox("Season", SEASONS)
log = _race(SEASON, _file_mtime(BASE / "data" / "raw" / "weekly.csv"),
            _file_mtime(BASE / "data" / "raw" / "schedules.csv"))
if log.empty:
    st.info(f"The race starts after the first {SEASON} games.")
    st.stop()

bags = _by_week(log)
info = log.groupby("player_id").last()
# MINT's headshots are cropped to the face, which reads better this small
crops = load_extras(BASE / "data" / "derived")[1]
info["face"] = [crops.get(pid) or url for pid, url in info["face"].items()]
weeks = list(bags.columns)
# The full regular season (17 weeks before 2021); weeks not played yet stay blank
WEEKS = range(1, 19 if SEASON >= 2021 else 18)
POSITIONS = ["QB", "RB", "WR", "TE"]
PLACES = 10
# Crowns are paid once, after the last game; until then they are only "on track"
crowns, led, season_over = _crowns(SEASON, _file_mtime(BASE / "data" / "raw" / "weekly.csv"),
                                   _file_mtime(BASE / "data" / "raw" / "schedules.csv"))
champs, best_teams, records = _team_crowns(SEASON, _file_mtime(BASE / "data" / "raw" / "schedules.csv"))
bonus = pd.Series(0, index=bags.index)
if season_over:
    for _, holders in crowns.values():
        bonus[holders] += CROWN
    # Team crowns go to everyone on the team (a traded player's last one)
    bonus += CROWN * info["team"].isin(champs.values()).astype(int)
    bonus += CROWN * info["team"].isin(best_teams).astype(int)
totals = bags[weeks[-1]] + bonus
# Who really won the AP award; empty until it is voted on
winners = set(info.index[info["player"].isin(MVP.get(SEASON, ((), (), ()))[0])])
CROWN_ICON = '<img class="lb-crown" alt="Crowns" src="data:image/svg+xml;base64,' + base64.b64encode(
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 38"><g stroke="#2b211c" stroke-width="3" '
    b'stroke-linejoin="round"><path d="M7 27 4 11l11 7 9-13 9 13 11-7-3 16z" fill="#e8b43a"/>'
    b'<path d="M7 27h34v7H7z" fill="#c8322b"/><circle cx="4" cy="10" r="2.5" fill="#e8b43a"/>'
    b'<circle cx="24" cy="5" r="3" fill="#e8b43a"/><circle cx="44" cy="10" r="2.5" fill="#e8b43a"/>'
    b'</g></svg>').decode() + '">'
TROPHY = f'<img class="lb-mvp" src="{career_legend_icon("mvp", 48)}" alt="AP MVP" title="AP MVP">'


def _example() -> None:
    """Work through the leader's latest winning game, one step at a time."""
    paid = log[(log[list(PRIZES)] > 0).all(axis=1)]
    mine = paid[paid["player_id"] == totals.idxmax()]
    x = (mine if len(mine) else paid).iloc[-1]
    w = _stats(SEASON)
    line = w[(w["week"] == x["week"])
             & (w["player_id"] == x["player_id"])].iloc[0]
    sums = "\n".join(
        f"| {stat.replace('_', ' ').replace('tds', 'touchdowns').capitalize()} | {line[stat]:.0f} "
        f"| × {each:g} | {line[stat] * each:+.1f} |"
        for stat, each in SCORE.items() if pd.notna(line[stat]) and line[stat])
    size = {k: POT * v for k, v in PRIZES.items()}
    share = {k: x[k] / size[k] for k in PRIZES}
    who = x["player"].split()[-1] if not x["player"].endswith((".", "II", "III")) else x["player"]
    st.markdown(f"""
---

**Worked example: {x["player"]}, week {x["week"]} ({x["result"]} vs {x["opp"]})**

**1. Open the pot.** {who} started the week with {x["start"]:.1f} marbles. This game's pot,
like every game's, was **{POT:.0f}**. It splits into {size["production"]:.0f} for production,
{size["impact"]:.0f} for impact and {size["winning"]:.0f} for winning.

**2. Add up production points.**

| Stat | Total | Worth | Points |
|---|---|---|---|
{sums}
| **Total** | | | **{x["score"]:.1f}** |

**3. Share the production prize.** All players on both teams had
{x["score"] / share["production"]:,.1f} production points between them. {who} had {x["score"]:.1f}
of those, or {share["production"]:.1%}. So {who} won {share["production"]:.1%} of
{size["production"]:.1f} = **{x["production"]:.1f} marbles**.

**4. Share the impact prize.** Players who helped their team score had
{x["epa"] / share["impact"]:.1f} EPA between them. {who} had {x["epa"]:.1f} of it, or {share["impact"]:.1%}. That share of
{size["impact"]:.1f} = **{x["impact"]:.1f} marbles**.

**5. Share the winning prize.** Only {x["team"]} players count here. They had
{x["score"] / share["winning"]:,.1f} production points, and {who} had {share["winning"]:.1%} of
them. That share of {size["winning"]:.1f} = **{x["winning"]:.1f} marbles**.

**6. Close the bag.** {x["start"]:.1f} + {x["production"]:.1f} +
{x["impact"]:.1f} + {x["winning"]:.1f} = **{x["marbles"]:.1f} marbles**.

Players with a score below zero count as zero when the totals are added up. Numbers are
rounded, so a sum can be off by a tenth or so.
""")


with st.expander("House rules"):
    st.markdown(f"""
**The goal:** finish the season with the most marbles.

**Every game pays out {POT:.0f} marbles** to the players in it. Nothing is ever taken away, and a
great game in week 1 counts as much as one in the last week.

**The pot is paid out as three prizes:**

| Prize | Share of pot | Who can win it | Split by |
|---|---|---|---|
| Production | {PRIZES["production"]:.0%} | Both teams | Yards, touchdowns and turnovers |
| Impact | {PRIZES["impact"]:.0%} | Both teams | How much your plays helped your team score (EPA) |
| Winning | {PRIZES["winning"]:.0%} | The winning team | Yards, touchdowns and turnovers |

The better your game, the bigger your slice. A bad game, or sitting out, wins nothing, apart from the rest credit below.

**{REST} Rest credit (final week only):** playoff teams often rest their stars. A player who sits
out the last game of the regular season, on a team that made the playoffs, gets their average
week instead. It is added once the playoff games are on the schedule.

**Production points:** 1 per rushing or receiving yard, ½ per passing yard, 20 per touchdown,
minus 45 per turnover.

**Crowns:** when the regular season ends, each crown pays a **{CROWN}-marble** bonus.

- **Stat crowns** go to the league leader in passing, rushing and receiving yards, and in
  passing, rushing and receiving touchdowns.
- **Team crowns** go to every player on a team that won its division, and to every player on the
  team with the best record in the NFL. A player who was traded counts for their last team.

Ties each get the full {CROWN}.
""")
    _example()

st.subheader("Leaderboard")
final = totals
pick = info["player"][final.idxmax()]
if winners:
    lines = []
    for pid in winners:
        place = int(final.rank(ascending=False, method="min")[pid])
        lines.append(f"<b>{html.escape(info['player'][pid])}</b> won the {SEASON} AP MVP and "
                     + (f"won the marble race too, with {final[pid]:.0f} marbles."
                        if place == 1 else
                        f"finished #{place} in the marble race with {final[pid]:.0f} marbles. "
                        f"The marbles picked <b>{html.escape(pick)}</b> ({final.max():.0f})."))
    verdict = " ".join(lines)
else:
    verdict = (f"The {SEASON} AP MVP has not been awarded yet. Right now the marbles pick "
               f"<b>{html.escape(pick)}</b>.")
stamp = quip = ""
if winners:
    best = int(min(final.rank(ascending=False, method="min")[pid] for pid in winners))
    grade, tone = next((g, t) for floor, g, t in GRADES if best <= floor)
    stamp = f'<div class="lb-stamp {tone}"><small>Voters\' grade</small>{grade}</div>'
    quip = f'<p>{html.escape(QUIPS.get(SEASON, ""))}</p>'
st.markdown(f'<div class="lb-verdict">{TROPHY}<div>{verdict}{quip}</div>{stamp}</div>',
            unsafe_allow_html=True)
group = st.radio("Who's racing", ["Everyone", *POSITIONS], horizontal=True)
pool = bags if group == "Everyone" else bags[bags.index.map(info["position"]) == group]
# week -> the ten biggest bags, in order
board = {w: list(pool[w].nlargest(PLACES).index) for w in weeks}
last = weeks[-1]
# player -> (week, marbles) of their rest credit
rested = {r.player_id: (r.week, r.rest) for r in log[log["rest"] > 0].itertuples()}


def _rest_mark(pid: str) -> str:
    return (f'<i class="lb-rest" title="Rest credit, +{rested[pid][1]:.0f} marbles">{REST}</i>'
            if pid in rested else "")

st.markdown('<div class="lb-key">Each face is who held that place after the week, with their '
            'marbles below. <span><b class="up">▲</b> up or <b class="down">▼</b> down from the '
            'week before.</span> <span>Hover or tap a face to follow that player.</span>'
            + (" <span>The trophy marks the real MVP.</span>" if winners else "")
            + f' <span>Under a face in the last column: <img class="lb-hon" src="{legend_icon("yards", 22)}" '
              f'alt=""> {"led" if season_over else "leads"} their position in yards, '
              f'<img class="lb-hon" src="{legend_icon("tds", 22)}" alt=""> in touchdowns.</span>'
            + (f' <span>{CROWN_ICON} is how many crowns they won, worth {CROWN} marbles each.</span>'
               if season_over else "")
            + (f' <span>{REST} is rest credit: sat out the final week on a playoff team, so was '
               f'paid an average week.</span>' if rested else "") + "</div>",
            unsafe_allow_html=True)

finish = list(totals[pool.index].nlargest(PLACES).index)     # crowns included
seen = {}                               # player -> class used by the follow effect
rows = ""
for place in range(PLACES):
    cells = ""
    for w in WEEKS:
        if w not in weeks or place >= len(board[w]):
            cells += "<td></td>"
            continue
        pid = board[w][place]
        cls = seen.setdefault(pid, f"f{len(seen)}")
        old = board.get(w - 1, [])
        move = ""
        if old:
            was = old.index(pid) if pid in old else PLACES
            move = ('<b class="up">▲</b>' if was > place
                    else '<b class="down">▼</b>' if was < place else "")
        name = f'{info["player"][pid]}, {pool[w][pid]:.0f} marbles'
        cells += (f'<td><div class="lb-c {cls}">{_face(info["face"][pid], "lb-face", name)}'
                  f'{TROPHY if pid in winners else ""}'
                  f'{_rest_mark(pid) if rested.get(pid, (0, 0))[0] == w else ""}'
                  f'<span>{pool[w][pid]:.0f}{move}</span></div></td>')
    now = ""
    if place < len(finish):
        pid = finish[place]
        p = info.loc[pid]
        n = bonus[pid] // CROWN
        won = TROPHY if pid in winners else ""
        if n:
            won += (f'<div title="{n} crown{"s" if n > 1 else ""}, +{bonus[pid]} marbles">'
                    f'{CROWN_ICON}<b>{n}</b></div>')
        if pid in rested:
            won += f"<div>{_rest_mark(pid)}</div>"
        honors = honors_icon(0, *led[pid], px=22, cell=22) if pid in led else None
        badge = f'<img class="lb-hon" src="{honors}" alt="Led their position">' if honors else ""
        now = (f'<div class="lb-c lb-now {seen.setdefault(pid, f"f{len(seen)}")}">'
               f'<div class="lb-stack">{_face(p["face"], "lb-face")}{badge}</div>'
               f'<div><b>{html.escape(p["player"])}</b>'
               f'<span>{totals[pid]:.0f} marbles</span></div>'
               + (f'<div class="lb-won">{won}</div>' if won else "") + '</div>')
    rows += f'<tr><td class="place">{place + 1}</td>{cells}<td class="now">{now}</td></tr>'
heads = "".join(f"<th>{w}</th>" for w in WEEKS)
follow = "".join(f".lb-wrap:has(.{c}:hover) .lb-c:not(.{c}){{opacity:.18}}" for c in seen.values())
st.markdown(f'<style>{follow}</style><div class="lb-wrap"><table><thead><tr>'
            f'<th class="place">#</th>{heads}<th class="now">{"Final" if season_over else "Now"}</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)

def _versus(pid: str, stats: pd.DataFrame, best: dict) -> str:
    """One player's comparison card: marbles, crowns, then the raw season stats."""
    p, line = info.loc[pid], stats.loc[pid]
    yards, tds = POSITION_STATS.get("RB" if p["position"] == "FB" else p["position"], ("", ""))
    led_yards, led_tds = led.get(pid, (False, False))
    rows = ""
    for k, label in {**CROWNS, "turnovers": "Turnovers", "epa": "EPA"}.items():
        icons = ""
        if (k == yards and led_yards) or (k == tds and led_tds):
            icons += (f'<img class="lb-hon" src="{legend_icon("yards" if k == yards else "tds", 22)}" '
                      f'alt="Led their position" title="Led their position">')
        if k in crowns and pid in crowns[k][1]:
            icons += CROWN_ICON
        top = ' class="up"' if len(best) and line[k] == best[k] and (line[k] or k == "turnovers") else ""
        rows += (f"<tr><td>{label}</td><td>{icons}</td>"
                 f"<td{top}>{line[k]:,.0f}</td></tr>")
    won = ([CROWNS[k] for k, (_, holders) in crowns.items() if pid in holders]
           + [f"{d} winner" for d, t in champs.items() if t == p["team"]]
           + (["Best record in the NFL"] if p["team"] in best_teams else []))
    crown = (f'{CROWN_ICON} <b>{len(won)}</b> <span>{", ".join(won)}</span>' if won
             else "<span>No crowns</span>")
    place = int(totals.rank(ascending=False, method="min")[pid])
    return (f'<div class="vs"><div class="vs-top"><em>#{place}</em>{_face(p["face"], "lb-face", p["player"])}'
            f'<div><b>{html.escape(p["player"])}</b><span>{p["position"]} · {p["team"]}</span></div>'
            f'{TROPHY if pid in winners else helmet_img(p["team"], 34)}</div>'
            f'<div class="vs-bag"><b>{totals[pid]:.0f}</b> marbles'
            f'<span>{bags[last][pid]:.0f} from games + {bonus[pid]} from crowns</span>'
            + (f'<span>{REST} includes {rested[pid][1]:.0f} rest credit</span>' if pid in rested else "")
            + '</div>'
            f'<div class="vs-won">{crown}</div><table>{rows}</table></div>')


if season_over:
    with st.expander("Compare players"):
        names = dict(zip(finish, info["player"][finish]))
        chosen = st.pills("Pick from the final top 10", finish, selection_mode="multi", default=finish[:4],
                          format_func=names.get, key=f"versus_{SEASON}_{group}")
        chosen = [pid for pid in finish if pid in chosen]        # biggest bag first
        if chosen:
            stats = _season_stats(SEASON, _file_mtime(BASE / "data" / "raw" / "weekly.csv"))
            shown = stats.loc[chosen].round(0)
            best = {**shown.max(), "turnovers": shown["turnovers"].min()} if len(chosen) > 1 else {}
            st.markdown(
                f'<div class="lb-key"><span class="up"><b>Green</b></span> is the best of the players shown. '
                f'{CROWN_ICON} led the league. <img class="lb-hon" src="{legend_icon("yards", 22)}" alt=""> '
                f'and <img class="lb-hon" src="{legend_icon("tds", 22)}" alt=""> led their position in '
                f'yards and touchdowns. EPA is the expected points a player added.</div><div class="vs-row">'
                + "".join(_versus(pid, stats.round(0), best) for pid in chosen) + "</div>",
                unsafe_allow_html=True)
        else:
            st.info("Pick at least one player.")

st.subheader("Crowns")
cards = ""
for k, (lead, holders) in crowns.items():
    names = ", ".join(html.escape(info["player"][p]) for p in holders)
    faces = "".join(_face(info["face"][p], "lb-face", info["player"][p]) for p in holders)
    cards += (f'<div class="cr"><small>{CROWNS[k]}</small><div class="cr-f">{faces}</div>'
              f'<b>{names}</b><span>{lead:,}</span></div>')
def _team(team: str, note: str) -> str:
    return f'<div>{helmet_img(team, 44)}<b>{team}</b><span>{note}</span></div>'


team_cards = (
    '<div class="cr"><small>Best record in the NFL</small><div class="cr-t">'
    + "".join(_team(t, records[t]) for t in best_teams)
    + f'</div></div><div class="cr"><small>Division {"winners" if season_over else "leaders"}</small>'
    '<div class="cr-t">' + "".join(_team(t, div) for div, t in champs.items()) + "</div></div>")
st.markdown('<div class="lb-key">' + (
    f"Each crown paid <b>{CROWN} marbles</b> after the final week. They count in the Final column. "
    "Team crowns went to every player on the team." if season_over else
    f"On track for <b>{CROWN} marbles</b> each. Nothing is paid until the regular season ends. "
    "Team crowns go to every player on the team.")
    + f'</div><div class="cr-row">{cards}</div><div class="cr-row cr-teams">{team_cards}</div>', unsafe_allow_html=True)

st.subheader("Open a bag")
# The real MVP can be opened even from outside the top ten
who = st.selectbox("Player", finish + [p for p in winners if p in pool.index and p not in finish],
                   format_func=info["player"].get)
mint = _mint_ranks(SEASON, _file_mtime(BASE / "data" / "derived" / "mint.parquet"))
if who in mint:
    st.caption(f"{info['player'][who]} is #{mint[who]} in MINT among all players in {SEASON}.")
games = log[log["player_id"] == who].set_index("week", drop=False)

# Season progress: one bar a week
tall = max(games["marbles"].max(), totals[who], 1)
bars, held = "", 0.0
for w in WEEKS:
    if w in games.index:
        now = games.loc[w, "marbles"]
        tone = "gain" if now > held else "idle"
        held = now
        label = f"{now:.0f}"
        if games.loc[w, "rest"] > 0:
            tone, label = "rest", f"{REST} {label}"
    elif games.index.min() < w <= last:
        tone, label = "idle", "Bye"
    else:
        tone, label = "none", ""
    height = 0 if tone == "none" else held / tall * 110
    bars += (f'<div class="bg-w"><span>{label}</span><i class="{tone}" style="height:{height:.0f}px"></i>'
             f"<small>{w}</small></div>")
if bonus[who]:
    bars += (f'<div class="bg-w"><span>{totals[who]:.0f}</span>'
             f'<i style="height:{totals[who] / tall * 110:.0f}px"></i><small>Final</small></div>')
    team = info["team"][who]
    won = [CROWNS[k].lower().replace("tds", "TDs") for k, (_, holders) in crowns.items() if who in holders]
    won = [f"league lead in {x}" for x in won] + [f"{team} won the {d}" for d, t in champs.items() if t == team]
    won += [f"{team} had the NFL's best record"] if team in best_teams else []
    st.markdown(f"**Crowns ({CROWN} each):** {', '.join(won)}. So {bags[last][who]:.0f} after the last "
                f"week plus {bonus[who]} in crowns makes **{totals[who]:.0f} marbles**.")
st.markdown('<div class="lb-key"><b>Marbles after each week.</b> <span><b class="up">Green</b> weeks '
            'added marbles; tan weeks added none.'
            + (f' {REST} Gold is rest credit.' if who in rested else "") + '</span></div>'
            f'<div class="bg-chart">{bars}</div>', unsafe_allow_html=True)

week = st.selectbox("How one week was worked out", list(games.index[::-1]),
                    key=f"bag_week_{SEASON}_{who}",     # a fresh picker for each player
                    format_func=lambda w: f"Week {w}: {games.loc[w, 'result']} vs {games.loc[w, 'opp']}")
g = games.loc[week]
played = pd.notna(g["score"])


def _why(prize: str) -> str:
    """The sum behind one prize, in words."""
    size = POT * PRIZES[prize]
    if not played:
        return "Did not play"
    if prize == "winning" and g["result"].startswith("L"):
        return "Team lost"
    stat = f"{g['epa']:.1f} EPA" if prize == "impact" else f"{g['score']:.0f} production points"
    if g[prize] <= 0:
        return f"{stat}, so no share"
    return f"{stat} earned {g[prize] / size:.0%} of the {size:,.0f}-marble prize"


steps = [("", "Started with", g["start"], "", "end")]
if g["rest"] > 0:
    steps += [("+", f"{REST} Rest credit", g["rest"], "Sat out the final week, paid an average week",
               "gain")]
else:
    steps += [("+", HEADINGS[k], g[k], _why(k), "gain") for k in PRIZES]
steps += [("=", "Finished with", g["marbles"], f"{g['marbles'] - g['start']:+.0f} on the week", "end")]
st.markdown('<div class="bg-steps">' + "".join(
    f'<div class="bg-step {tone}"><small>{name}</small><b>{sign} {n:.0f}</b><span>{why}</span></div>'
    for sign, name, n, why, tone in steps) + "</div>", unsafe_allow_html=True)
st.caption(f"Every game's pot is {POT:.0f} marbles. Numbers are rounded, so a sum can look off "
           "by one.")

st.markdown("**Every week**")
st.dataframe(
    games.assign(net=games["marbles"] - games["start"])[
        ["week", "opp", "result", "start", *PRIZES, *(["rest"] if who in rested else []),
         "net", "marbles"]],
    hide_index=True, use_container_width=True,
    column_config={
        "week": "Week", "opp": "Opponent", "result": "Result",
        "start": st.column_config.NumberColumn("Started with", format="%.0f"),
        **{k: st.column_config.NumberColumn(HEADINGS[k], format="%+.0f") for k in PRIZES},
        "rest": st.column_config.NumberColumn(f"{REST} Rest credit", format="%+.0f"),
        "net": st.column_config.NumberColumn("Change (End−Start)", format="%+.0f"),
        "marbles": st.column_config.NumberColumn("Finished with", format="%.0f"),
    })
