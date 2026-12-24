import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from utils.styles import NFL_CSS
from utils.nav import render_sidebar_nav
from utils.art import icon as art_icon, cartoon
from utils.helmets import helmet_img
from utils.data_loader import load_schedules, get_base_dir, _file_mtime
from utils.record_model import N_SIMS

st.set_page_config(
    page_title="NFL Analytics",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown(NFL_CSS, unsafe_allow_html=True)

# ── Sidebar navigation ──────────────────────────────────────────────────────
render_sidebar_nav(current_page="Home")

def _card(href, title, desc, tag, icon, color, no):
    """One mini card front: coloured frame, oval photo window, name ribbon."""
    # Flattened to one line: indented HTML after a blank line would be read by
    # Markdown as a code block.
    return "".join(line.strip() for line in f"""
    <a href="/{href}" target="_self" class="mini-link" style="--cc:{color};">
      <div class="mini-card">
        <div class="mini-inner">
          <div class="mini-top">
            <span class="mini-no">{no}</span>
            <span class="mini-tag">{tag}</span>
          </div>
          <div class="mini-oval">{art_icon(icon, 64)}</div>
          <div class="mini-ribbon">{title}</div>
          <div class="mini-desc">{desc}</div>
        </div>
      </div>
    </a>""".splitlines())


RED, ROYAL, KELLY, ORANGE, MUSTARD, INK, MAROON, TEAL = (
    "#c8322b", "#1f4f9a", "#1f6b37", "#e0702a", "#c9922a", "#2a2119", "#7a1f2b", "#11707a")

SEASON_CARDS = [
    ("Schedule", "Schedule", "Final scores and upcoming matchups, week by week.", "Results", "schedule", ORANGE),
    ("Weekly_Matchups", "Weekly Matchups", "Win probabilities and Vegas lines for every game.", "Odds", "scoreboard", ROYAL),
    ("Current_Standings", "Standings", "Divisions, seeds, clinches and eliminations.", "Race", "trophy", KELLY),
    ("Record_Predictions", "Season Projections", "Projected records and finish, set against market win totals.", "Model", "projections", ROYAL),
]
TEAM_CARDS = [
    ("Team_Ratings", "Team Ratings", "PPG, OPPG, net rating and an offense vs. defense scatter.", "Ratings", "ratings", RED),
    ("Team_Profile", "Team Profile", "One team's season, roster and results.", "Scout", "helmet", INK),
    ("Historical", "Team Trends", "Multi-season trend lines and a league-wide heatmap.", "Trends", "trends", MAROON),
]
PLAYER_CARDS = [
    ("Player_Stats", "Player Stats", "Passing, rushing and receiving leaders, plus EPA charts.", "Leaders", "jersey", KELLY),
    ("Player_Search", "Player Card", "Flip any player's card for career lines and ranks.", "Card", "card", ORANGE),
    ("Player_Comparison", "Player Comparison", "Head-to-head: model, ESPN consensus and last season.", "H2H", "versus", RED),
    ("Historical_Player_Stats", "Player History", "Best seasons and careers, graded by MINT.", "MINT", "trends", MAROON),
]
GAME_CARDS = [
    ("QB_Rankings", "QB Showdown", "Pick between two QBs until all 32 are ranked, then face MINT.", "Play", "versus", RED),
    ("MVP_Marble_Race", "MVP Marble Race", "Ball out, stack up marbles. Who has the biggest bag?", "Race", "mvp", MUSTARD),
    ("Head_to_Head", "Head to Head", "Two players, one season, every number per game.", "VS", "versus", KELLY),
]
FANTASY_CARDS = [
    ("Fantasy", "Fantasy Leaders", "Season totals, per-game averages and weekly consistency.", "PPR", "trophy", ROYAL),
    ("Fantasy_Predictions", "Fantasy Predictions", "Projected points and the draft big board.", "Board", "projections", MUSTARD),
    ("Draft_Simulator", "Draft Simulator", "Mock draft against robots from your own big board.", "Draft", "football", KELLY),
    ("Board_Report_Card", "Board Report Card", "What the preseason board predicted, and what happened.", "Grades", "report", TEAL),
]

# (heading, cards); card numbers run on from one set to the next.
CARD_SETS = [("Season", SEASON_CARDS), ("Teams", TEAM_CARDS),
             ("Players", PLAYER_CARDS), ("Mini Games", GAME_CARDS), ("Fantasy", FANTASY_CARDS)]
sets_html, _no = "", 1
for _name, _cards in CARD_SETS:
    _grid = "".join(_card(*c, no=_no + i) for i, c in enumerate(_cards))
    _no += len(_cards)
    sets_html += f'<div class="set-label"><span>{_name}</span></div><div class="mini-grid">{_grid}</div>'

st.markdown("""
<style>
.home-wrap { max-width: 100%; margin: 0 auto; padding: 0 0 3rem; box-sizing: border-box; }

/* ── Hero: the site's own card back ──
   Printed like the back of a player card: slab-lettered name,
   position line, a scouting report, a stat line and the fine print, with a
   parade of all 32 helmets marching across a strip of field. */
.hx {
    position: relative;
    background: var(--salmon);
    background-image: var(--grain);
    border: 3px solid var(--ink);
    border-radius: 12px;
    box-shadow: 8px 8px 0 var(--ink);
    padding: 12px;
    margin: 0.4rem 8px 2.6rem 0;
}
.hx-frame {
    border: 2.5px solid var(--ink);
    border-radius: 6px;
    background: var(--stock-light);
    background-image: var(--grain);
    overflow: hidden;
}
.hx-head {
    display: grid; grid-template-columns: minmax(0, 1fr) auto;
    gap: clamp(12px, 2vw, 22px); align-items: center;
    padding: clamp(14px, 2.2vw, 22px) clamp(14px, 2.6vw, 28px) 10px;
    border-bottom: 3px solid var(--ink);
}
.hx-series {
    font-family: var(--font-label); font-weight: 700; font-size: .74rem;
    letter-spacing: .2em; text-transform: uppercase; color: var(--red);
}
.hx-name {
    font-family: var(--font-display); font-weight: 400;
    font-size: clamp(2.3rem, 5.4vw, 4rem); line-height: 1;
    text-transform: uppercase; letter-spacing: .01em;
    color: var(--ink); margin: 4px 0 10px;
    text-shadow: 3px 3px 0 var(--mustard);
}
.hx-name span { color: var(--red); }
.hx-line {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    font-family: var(--font-label); font-weight: 600; font-size: .86rem;
    letter-spacing: .12em; text-transform: uppercase; color: var(--ink-soft);
}
.hx-line .pos {
    background: var(--red); color: var(--stock-light); border: 2px solid var(--ink);
    padding: 1px 8px; border-radius: 3px; letter-spacing: .14em;
}
.hx-toon {
    width: clamp(110px, 13vw, 150px);
    background: var(--mustard-soft); border: 2.5px solid var(--ink); border-radius: 6px;
    box-shadow: 4px 4px 0 var(--ink); padding: 6px; transform: rotate(3deg);
}
.hx-toon img { display: block; width: 100%; height: auto; }
.hx-body {
    display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
    gap: clamp(14px, 2.4vw, 26px);
    padding: clamp(14px, 2.2vw, 22px) clamp(14px, 2.6vw, 28px);
}
.hx-k {
    display: block; font-family: var(--font-label); font-weight: 700;
    font-size: .74rem; letter-spacing: .18em; text-transform: uppercase;
    color: var(--red); margin-bottom: 6px;
}
.hx-report p {
    margin: 0 0 .7rem; color: var(--ink); line-height: 1.55;
    font-size: clamp(.98rem, 1.25vw, 1.08rem);
}
.hx-report p b { font-weight: 700; }
.hx-cta { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 1rem; }
.hx-cta a {
    font-family: var(--font-label); font-weight: 700; font-size: .82rem;
    letter-spacing: .12em; text-transform: uppercase; text-decoration: none !important;
    color: var(--stock-light) !important; background: var(--ink);
    border: 2.5px solid var(--ink); border-radius: 5px;
    padding: 7px 14px 6px; box-shadow: 3px 3px 0 var(--red);
    transition: transform .12s ease, box-shadow .12s ease;
}
.hx-cta a.alt { background: var(--stock-light); color: var(--ink) !important; box-shadow: 3px 3px 0 var(--ink); }
.hx-cta a:hover { transform: translate(-2px, -2px); box-shadow: 5px 5px 0 var(--red); }
.hx-cta a.alt:hover { box-shadow: 5px 5px 0 var(--ink); }
.hx-stats {
    border: 2.5px solid var(--ink); border-radius: 5px; overflow: hidden;
    align-self: start; background: var(--stock);
}
.hx-stats .t {
    font-family: var(--font-label); font-weight: 700; font-size: .72rem;
    letter-spacing: .16em; text-transform: uppercase; text-align: center;
    background: var(--ink); color: var(--mustard); padding: 4px 8px;
}
.hx-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
.hx-grid div { padding: 8px 12px 9px; border-top: 2px solid var(--ink); }
.hx-grid div:nth-child(odd) { border-right: 2px solid var(--ink); }
.hx-grid div:nth-child(-n+2) { border-top: none; }
.hx-grid small {
    display: block; font-family: var(--font-label); font-weight: 600; font-size: .66rem;
    letter-spacing: .14em; text-transform: uppercase; color: var(--ink-soft);
}
.hx-grid b {
    font-family: var(--font-display); font-weight: 400; color: var(--red);
    font-size: clamp(1.5rem, 2.6vw, 2.1rem); text-shadow: 1px 1px 0 var(--ink); line-height: 1.1;
}
/* The helmet parade: all 32 marching left across a strip of field */
.hx-field {
    position: relative; overflow: hidden;
    border-top: 3px solid var(--ink);
    background:
        repeating-linear-gradient(90deg, transparent 0 58px, rgba(255,255,255,.55) 58px 61px),
        repeating-linear-gradient(90deg, var(--kelly) 0 120px, var(--kelly-light) 120px 240px);
    padding: 12px 0 10px;
}
.hx-track { display: flex; gap: 18px; width: max-content; animation: hxMarch 70s linear infinite; }
.hx-track img.helmet { display: block; width: 62px; height: auto; filter: drop-shadow(2px 3px 0 rgba(0,0,0,.35)); }
.hx-field:hover .hx-track { animation-play-state: paused; }
@keyframes hxMarch { from { transform: translateX(0); } to { transform: translateX(-50%); } }
@media (prefers-reduced-motion: reduce) { .hx-track { animation: none; } }
.hx-print {
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px;
    font-family: var(--font-label); font-size: .64rem; letter-spacing: .14em;
    text-transform: uppercase; color: var(--ink-soft);
    padding: 6px 14px; border-top: 3px solid var(--ink); background: var(--stock);
}

/* Section headers: a pennant */
.set-label {
    display: flex; align-items: center; gap: 12px;
    margin: 0 0 1.1rem;
}
.set-label span {
    font-family: var(--font-display);
    font-size: 1.25rem; text-transform: uppercase;
    color: var(--stock-light); background: var(--ink);
    padding: 4px 30px 3px 12px;
    clip-path: polygon(0 0, 100% 0, calc(100% - 14px) 50%, 100% 100%, 0 100%);
}
.set-label::after {
    content: ''; flex: 1; height: 6px;
    background: linear-gradient(var(--ink) 0 2px, transparent 2px 4px, var(--ink) 4px 6px);
}

/* Mini card fronts */
.mini-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(178px, 1fr));
    gap: 20px; margin-bottom: 2.6rem;
}
.mini-link { text-decoration: none !important; color: inherit !important; display: block; }
.mini-card {
    height: 100%; box-sizing: border-box;
    background: var(--cc);
    border: 3px solid var(--ink);
    border-radius: 10px;
    padding: 9px;
    box-shadow: 5px 5px 0 var(--ink);
    transition: transform .15s ease, box-shadow .15s ease;
}
.mini-link:nth-child(odd)  .mini-card:hover { transform: translate(-2px,-3px) rotate(-1.2deg); box-shadow: 8px 9px 0 var(--ink); }
.mini-link:nth-child(even) .mini-card:hover { transform: translate(-2px,-3px) rotate(1.2deg);  box-shadow: 8px 9px 0 var(--ink); }
.mini-inner {
    height: 100%; box-sizing: border-box;
    background: var(--stock-light);
    background-image: var(--grain);
    border: 2px solid var(--ink);
    border-radius: 4px;
    padding: 10px 12px 12px;
    display: flex; flex-direction: column; align-items: center; text-align: center;
}
.mini-top { width: 100%; display: flex; justify-content: space-between; align-items: center; }
.mini-no {
    width: 30px; height: 30px; border-radius: 50%;
    background: var(--mustard); border: 2px solid var(--ink);
    font-family: var(--font-display); font-size: 0.85rem; color: var(--ink);
    display: flex; align-items: center; justify-content: center;
}
.mini-tag {
    font-family: var(--font-label); font-weight: 700;
    font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: var(--stock-light); background: var(--cc);
    border: 2px solid var(--ink);
    padding: 1px 9px; border-radius: 999px;
}
.mini-oval {
    width: 64%; aspect-ratio: 4 / 5; margin: 8px 0 12px;
    border-radius: 50%; border: 3px solid var(--ink);
    background:
        var(--halftone) 0 0 / 6px 6px,
        radial-gradient(ellipse at 50% 35%, var(--stock-light) 0%, var(--mustard-soft) 100%);
    display: flex; align-items: center; justify-content: center;
    box-shadow: inset 0 0 0 5px var(--cc), inset 0 -16px 0 5px rgba(42,33,25,0.12);
}
.mini-oval svg { width: 58%; height: auto; filter: drop-shadow(3px 3px 0 rgba(42,33,25,0.35)); }
.mini-ribbon {
    align-self: stretch;
    font-family: var(--font-display);
    font-size: 1rem; text-transform: uppercase; line-height: 1.1;
    color: var(--stock-light); background: var(--cc);
    border: 2px solid var(--ink);
    padding: 6px 8px 5px;
    text-shadow: 1px 1px 0 var(--ink);
    margin: 0 -4px;
}
.mini-desc {
    font-size: 0.8rem; color: var(--ink-soft);
    margin-top: 9px; line-height: 1.45;
}

/* Footer: fine print */
.home-footer {
    border-top: 3px solid var(--ink); padding-top: 1rem;
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 8px;
    font-family: var(--font-label); text-transform: uppercase; letter-spacing: 0.1em;
}
.footer-brand { font-family: var(--font-display); font-size: 0.95rem; color: var(--ink); letter-spacing: 0.02em; }
.footer-brand .accent { color: var(--red); }
.footer-note { font-size: 0.7rem; color: var(--muted); }

@media (max-width: 760px) {
    .hx { padding: 8px; margin-right: 6px; }
    .hx-head { grid-template-columns: minmax(0, 1fr); }
    .hx-toon { display: none; }
    .hx-name { font-size: 2rem; white-space: nowrap; }
    .hx-line { font-size: .74rem; gap: 6px; }
    .hx-body { grid-template-columns: 1fr; }
    .hx-track img.helmet { width: 48px; }
    .mini-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
    .mini-desc { display: none; }
    .mini-ribbon { font-size: 0.82rem; }
}
</style>
""", unsafe_allow_html=True)

# ── The stat line: real counts from the data ──────────────────────────────
_sched = load_schedules(mtime=_file_mtime(get_base_dir() / "data/raw/schedules.csv"))
_played = _sched[_sched["home_score"].notna()]
_first, _last = int(_played["season"].min()), int(_played["season"].max())
HERO_STATS = [
    ("Seasons", f"{_first}–{str(_last)[2:]}"),
    ("Games logged", f"{len(_played):,}"),
    ("Teams", "32"),
    ("Sims a season", f"{N_SIMS:,}"),
]
stats_html = "".join(f"<div><small>{k}</small><b>{v}</b></div>" for k, v in HERO_STATS)

# Every team, twice over so the parade loops without a seam; facing left,
# the way they march
_TEAMS = ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET",
          "GB", "HOU", "IND", "JAX", "KC", "LAC", "LAR", "LV", "MIA", "MIN", "NE", "NO",
          "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS"]
parade_html = "".join(helmet_img(t, size=62, flip=True) for t in _TEAMS) * 2

st.markdown(f"""
<div class="home-wrap">

<div class="hx"><div class="hx-frame">
<div class="hx-head">
<div>
<div class="hx-series">★ Series {_last} · Football ★</div>
<div class="hx-name">NFL <span>Analytics</span></div>
<div class="hx-line"><span class="pos">Stats</span>Scores · Ratings · Projections · Fantasy</div>
</div>
<div class="hx-toon">{cartoon("ref_touchdown", 140)}</div>
</div>
<div class="hx-body">
<div class="hx-report">
<span class="hx-k">★ Scouting report ★</span>
<p>Every NFL team and player since {_first}, on one set of cards. Look up <b>scores, standings and team ratings</b>, pull any player's <b>career card</b>, and see what our model projects for <b>every game of the {_last} season</b>.</p>
<p>Playing fantasy? Rank players, and run a <b>mock draft</b>.</p>
<div class="hx-cta">
<a href="/Player_Search" target="_self">Pull a player card →</a>
<a href="/Current_Standings" target="_self" class="alt">Current standings</a>
<a href="/Schedule" target="_self" class="alt">This week's games</a>
</div>
</div>
<div class="hx-stats">
<div class="t">The stat line</div>
<div class="hx-grid">{stats_html}</div>
</div>
</div>
<div class="hx-field"><div class="hx-track">{parade_html}</div></div>
<div class="hx-print"><span>All 32 teams · regular season &amp; playoffs</span><span>Data via nflverse · Printed in U.S.A.</span></div>
</div></div>

  {sets_html}

  <div class="home-footer">
    <div class="footer-brand">NFL <span class="accent">Analytics</span></div>
    <div class="footer-note">© 2026 · Data via nfl_data_py · Printed in U.S.A.</div>
  </div>

</div>
""", unsafe_allow_html=True)
