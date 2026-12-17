import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from utils.styles import NFL_CSS
from utils.nav import render_sidebar_nav
from utils.art import icon as art_icon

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

LEAGUE_CARDS = [
    ("Team_Ratings", "Team Ratings", "PPG, OPPG, net rating and an offense vs. defense scatter.", "Ratings", "ratings", RED),
    ("Record_Predictions", "Season Projections", "Projected records and finish, set against market win totals.", "Model", "projections", ROYAL),
    ("Player_Stats", "Player Stats", "Passing, rushing and receiving leaders, plus EPA charts.", "Leaders", "jersey", KELLY),
    ("Schedule", "Schedule", "Final scores and upcoming matchups, week by week.", "Results", "schedule", ORANGE),
    ("Historical", "Historical Trends", "Multi-season trend lines and a league-wide heatmap.", "Trends", "trends", MAROON),
]
FANTASY_CARDS = [
    ("Fantasy", "Fantasy Football", "Season totals, per-game averages and weekly consistency.", "PPR", "trophy", ROYAL),
    ("Player_Comparison", "Player Comparison", "Head-to-head: model, ESPN consensus and last season.", "H2H", "versus", RED),
    ("Draft_Simulator", "Draft Simulator", "Mock draft against robots from your own big board.", "Draft", "football", KELLY),
    ("Board_Report_Card", "Board Report Card", "What the preseason board predicted, and what happened.", "Grades", "report", TEAL),
    ("Fantasy_Football_League", "My League", "Live standings, rosters and matchups from ESPN.", "Live", "crown", ORANGE),
]

league_html = "".join(_card(*c, no=i + 1) for i, c in enumerate(LEAGUE_CARDS))
fantasy_html = "".join(_card(*c, no=i + 6) for i, c in enumerate(FANTASY_CARDS))

st.markdown("""
<style>
.home-wrap { max-width: 100%; margin: 0 auto; padding: 0 0 3rem; box-sizing: border-box; }

/* ── Hero: one big card front ──
   Kelly-green striped border from the '86 set around a cream board, a round
   card-number badge, slab-caps headline on a red ribbon and an oval photo
   window, with the stats printed as a card-back stat strip. */
.hero-card {
    position: relative;
    background: var(--kelly);
    background-image: repeating-linear-gradient(-58deg, transparent 0 30px,
        rgba(255,255,255,0.85) 30px 38px);
    border: 3px solid var(--ink);
    border-radius: 14px;
    padding: 16px;
    box-shadow: 8px 8px 0 var(--ink);
    margin: 0.4rem 8px 2.6rem 0;
}
.hero-inner {
    position: relative;
    background: var(--stock-light);
    background-image: var(--grain);
    border: 3px solid var(--ink);
    border-radius: 6px;
    padding: clamp(1.4rem, 3.5vw, 2.6rem) clamp(1.2rem, 3.5vw, 2.8rem) clamp(1.2rem, 3vw, 2rem);
    display: grid;
    grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr);
    gap: clamp(1rem, 3vw, 2.4rem);
    align-items: center;
}
.hero-series {
    display: inline-flex; align-items: center; gap: 8px;
    font-family: var(--font-label);
    font-size: 0.8rem; font-weight: 700;
    letter-spacing: 0.18em; text-transform: uppercase;
    color: var(--ink);
    background: var(--mustard);
    border: 2px solid var(--ink);
    padding: 3px 22px 3px 10px;
    clip-path: polygon(0 0, 100% 0, calc(100% - 11px) 50%, 100% 100%, 0 100%);
    margin-bottom: 1.1rem;
}
.hero-title {
    font-family: var(--font-display);
    font-size: clamp(2rem, 5.4vw, 4.1rem); font-weight: 400;
    text-transform: uppercase;
    line-height: 0.98; letter-spacing: 0.01em;
    color: var(--ink);
    text-shadow: 3px 3px 0 var(--mustard);
}
.hero-ribbon {
    display: inline-block;
    margin-top: 0.35rem;
    font-family: var(--font-display);
    font-size: clamp(1.6rem, 4.4vw, 3.3rem);
    text-transform: uppercase;
    line-height: 1.05;
    color: var(--stock-light);
    background: var(--red);
    padding: 0.12em 1.3em 0.08em 0.4em;
    text-shadow: 2px 2px 0 var(--ink);
    clip-path: polygon(0 0, 100% 0, calc(100% - 0.6em) 50%, 100% 100%, 0 100%);
    filter: drop-shadow(4px 4px 0 var(--ink));
}
.hero-sub {
    color: var(--ink-soft); font-size: clamp(0.95rem, 1.3vw, 1.06rem);
    margin: 1.2rem 0 0; line-height: 1.6;
    max-width: 50ch;
}
.hero-sub code {
    font-family: 'Courier New', monospace;
    color: var(--ink); background: var(--mustard-soft);
    border: 1px solid var(--ink);
    padding: 0 6px; border-radius: 3px; font-size: 0.9em;
}

/* Oval photo window, 1970 style */
.hero-photo { position: relative; display: flex; justify-content: center; }
.hero-oval {
    width: min(100%, 300px); aspect-ratio: 4 / 5;
    border-radius: 50%;
    border: 4px solid var(--ink);
    background:
        var(--halftone) 0 0 / 7px 7px,
        repeating-linear-gradient(90deg, transparent 0 18%, rgba(255,255,255,0.35) 18% 19%),
        radial-gradient(ellipse at 50% 30%, #7fb8e0 0%, #2f6fb3 60%, #1f4f9a 100%);
    box-shadow: inset 0 -40px 0 var(--kelly-light), 6px 6px 0 var(--ink);
    display: flex; align-items: center; justify-content: center;
    overflow: hidden;
}
.hero-oval svg { width: 70%; height: auto; transform: rotate(-24deg); filter: drop-shadow(4px 6px 0 rgba(42,33,25,0.55)); }
.hero-no {
    position: absolute; top: -10px; right: 4%;
    width: 74px; height: 74px; border-radius: 50%;
    background: var(--mustard); border: 3px solid var(--ink);
    box-shadow: 3px 3px 0 var(--ink);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-family: var(--font-label); color: var(--ink); line-height: 1;
}
.hero-no small { font-size: 0.62rem; letter-spacing: 0.14em; font-weight: 700; }
.hero-no b { font-family: var(--font-display); font-weight: 400; font-size: 1.7rem; }
.hero-pos {
    position: absolute; bottom: 4%; left: 2%;
    font-family: var(--font-label); font-weight: 700;
    font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: var(--stock-light); background: var(--royal);
    border: 2px solid var(--ink); border-radius: 50%;
    width: 86px; height: 52px;
    display: flex; align-items: center; justify-content: center; text-align: center;
    box-shadow: 3px 3px 0 var(--ink); line-height: 1.05;
    transform: rotate(-8deg);
}

/* Stat strip, printed like the back of a card */
.stat-strip {
    grid-column: 1 / -1;
    border: 2px solid var(--ink);
    border-radius: 4px;
    overflow: hidden;
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    background: var(--stock);
}
.stat-strip .h {
    font-family: var(--font-label); font-weight: 600;
    font-size: 0.74rem; letter-spacing: 0.14em; text-transform: uppercase;
    background: var(--ink); color: var(--stock-light);
    padding: 5px 12px;
}
.stat-strip .v {
    font-family: var(--font-display);
    font-size: clamp(1.6rem, 3.2vw, 2.4rem);
    color: var(--red); padding: 6px 12px 8px;
    text-shadow: 1px 1px 0 var(--ink);
}
.stat-strip .h + .h, .stat-strip .v + .v { border-left: 2px solid var(--ink); }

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
    .hero-inner { grid-template-columns: 1fr; }
    .hero-photo { order: -1; }
    .hero-oval { width: 62%; }
    .hero-card { padding: 10px; margin-right: 6px; }
    .stat-strip .h { font-size: 0.62rem; letter-spacing: 0.08em; padding: 4px 8px; }
    .mini-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
    .mini-desc { display: none; }
    .mini-ribbon { font-size: 0.82rem; }
}
</style>
""", unsafe_allow_html=True)

FOOTBALL_SVG = """
<svg viewBox="0 0 200 120" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <ellipse cx="100" cy="60" rx="92" ry="52" fill="#8a4a24" stroke="#2a2119" stroke-width="6"/>
  <path d="M30 32 Q100 12 170 32" fill="none" stroke="#f8f0dc" stroke-width="7"/>
  <path d="M30 88 Q100 108 170 88" fill="none" stroke="#f8f0dc" stroke-width="7"/>
  <line x1="64" y1="60" x2="136" y2="60" stroke="#f8f0dc" stroke-width="6" stroke-linecap="round"/>
  <g stroke="#f8f0dc" stroke-width="5" stroke-linecap="round">
    <line x1="74" y1="50" x2="74" y2="70"/><line x1="88" y1="50" x2="88" y2="70"/>
    <line x1="100" y1="50" x2="100" y2="70"/><line x1="112" y1="50" x2="112" y2="70"/>
    <line x1="126" y1="50" x2="126" y2="70"/>
  </g>
</svg>"""

st.markdown(f"""
<div class="home-wrap">

  <div class="hero-card">
    <div class="hero-inner">
      <div>
        <div class="hero-series">★ Series 2026 · Football</div>
        <div class="hero-title">Your edge on</div>
        <div class="hero-ribbon">every game</div>
        <div class="hero-sub">
          Team ratings, player stats, season projections and fantasy tools,
          built on <code>nfl_data_py</code> and a decade of NFL data.
        </div>
      </div>
      <div class="hero-photo">
        <div class="hero-oval">{FOOTBALL_SVG}</div>
        <div class="hero-no"><small>NO.</small><b>1</b></div>
        <div class="hero-pos">Stats<br>Desk</div>
      </div>
      <div class="stat-strip">
        <div class="h">Teams</div><div class="h">Seasons</div><div class="h">Tools</div>
        <div class="v">32</div><div class="v">11</div><div class="v">10</div>
      </div>
    </div>
  </div>

  <div class="set-label"><span>League</span></div>
  <div class="mini-grid">{league_html}</div>

  <div class="set-label"><span>Fantasy</span></div>
  <div class="mini-grid">{fantasy_html}</div>

  <div class="home-footer">
    <div class="footer-brand">NFL <span class="accent">Analytics</span></div>
    <div class="footer-note">© 2026 · Data via nfl_data_py · Printed in U.S.A.</div>
  </div>

</div>
""", unsafe_allow_html=True)
