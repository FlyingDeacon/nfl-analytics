import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from utils.styles import NFL_CSS
from utils.nav import render_sidebar_nav

st.set_page_config(
    page_title="NFL Analytics",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown(NFL_CSS, unsafe_allow_html=True)

# ── Sidebar navigation ──────────────────────────────────────────────────────
render_sidebar_nav(current_page="Home")

st.markdown("""
<style>
.home-wrap { max-width: 100%; margin: 0 auto; padding: 0 0 3rem; box-sizing: border-box; overflow: hidden; }

/* ── Hero ──
   A dark "stadium at night" panel: two soft glows plus faint yard lines, so the
   landing page has one strong anchor while every other page stays light. */
.hero {
    position: relative; overflow: hidden;
    border-radius: 22px;
    padding: clamp(2rem, 5vw, 3.6rem) clamp(1.4rem, 4vw, 3.4rem) clamp(1.6rem, 3vw, 2.4rem);
    background:
        radial-gradient(900px 420px at 85% -10%, rgba(99,102,241,0.55), transparent 60%),
        radial-gradient(700px 380px at -10% 120%, rgba(16,185,129,0.35), transparent 60%),
        linear-gradient(160deg, #0b1124 0%, #111a35 55%, #0d1530 100%);
    box-shadow: 0 20px 40px -18px rgba(15,23,42,0.45);
    margin-bottom: 2.2rem;
}
.hero::before {
    content: ''; position: absolute; inset: 0; pointer-events: none;
    background-image: repeating-linear-gradient(90deg,
        rgba(255,255,255,0.045) 0 1px, transparent 1px 10%);
    mask-image: linear-gradient(180deg, rgba(0,0,0,0.9), transparent 85%);
    -webkit-mask-image: linear-gradient(180deg, rgba(0,0,0,0.9), transparent 85%);
}
.hero > * { position: relative; }
.hero-badge {
    display: inline-flex; align-items: center; gap: 8px;
    font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
    font-weight: 600;
    color: #c7d2fe; background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    padding: 6px 12px; border-radius: 999px;
    margin-bottom: 1.4rem;
}
.hero-badge .dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 0 0 rgba(52,211,153,0.6);
    animation: pulse 2.4s ease-out infinite;
}
@keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(52,211,153,0.55); }
    70%  { box-shadow: 0 0 0 8px rgba(52,211,153,0); }
    100% { box-shadow: 0 0 0 0 rgba(52,211,153,0); }
}
.hero-title {
    font-family: 'Inter Tight', 'Inter', sans-serif;
    font-size: clamp(2.1rem, 5.2vw, 3.8rem); font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.02; color: #ffffff;
    max-width: 14ch;
}
.hero-title .accent {
    background: linear-gradient(90deg, #a5b4fc 0%, #6ee7b7 100%);
    -webkit-background-clip: text; background-clip: text;
    color: transparent;
}
.hero-sub {
    color: #aab4cf; font-size: clamp(0.95rem, 1.3vw, 1.08rem);
    margin: 1.1rem 0 0; line-height: 1.65;
    max-width: 52ch; font-weight: 400;
}
.hero-sub code {
    color: #e0e7ff; background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.1);
    padding: 1px 7px; border-radius: 6px;
    font-size: 0.86em; font-weight: 500;
}

/* Stats row, inside the hero */
.stats-strip {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0; margin: 2.4rem 0 0;
    border-top: 1px solid rgba(255,255,255,0.1);
    padding-top: 1.4rem;
}
.strip-item { padding: 0 1.2rem 0 0; }
.strip-item + .strip-item { border-left: 1px solid rgba(255,255,255,0.1); padding-left: 1.4rem; }
.strip-num {
    font-family: 'Inter Tight', 'Inter', sans-serif;
    font-size: clamp(1.7rem, 3vw, 2.3rem); font-weight: 700;
    letter-spacing: -0.03em;
    color: #ffffff; line-height: 1;
    font-variant-numeric: tabular-nums;
}
@media (max-width: 640px) {
    .strip-item + .strip-item { padding-left: 0.9rem; }
    .strip-item { padding-right: 0.6rem; }
}
.strip-lbl {
    font-size: 0.7rem; text-transform: uppercase;
    letter-spacing: 0.09em; color: #8590b0;
    font-weight: 600; margin-top: 8px;
}

/* Section label */
.section-lbl {
    display: flex; align-items: center; gap: 10px;
    font-size: 0.72rem; text-transform: uppercase;
    letter-spacing: 0.1em; color: #667085;
    font-weight: 600;
    margin: 0 0 0.9rem; padding-left: 2px;
}
.section-lbl::after { content: ''; flex: 1; height: 1px; background: #e4e7ec; }

/* Nav cards */
.nav-card-link { text-decoration: none !important; color: inherit; display: block; height: 100%; }
.nav-card-link:hover { text-decoration: none !important; color: inherit; }

.nav-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px;
    margin-bottom: 2.2rem;
}
.nav-card {
    height: 100%; box-sizing: border-box;
    background: #ffffff;
    border: 1px solid #e4e7ec;
    border-radius: 16px;
    padding: 1.2rem 1.25rem 1.15rem;
    display: flex; flex-direction: column; gap: 0.85rem;
    position: relative;
    box-shadow: 0 1px 2px rgba(16,24,40,0.04), 0 1px 3px rgba(16,24,40,0.06);
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.nav-card:hover {
    transform: translateY(-2px);
    border-color: var(--nc-accent);
    box-shadow: 0 12px 24px -8px rgba(16,24,40,0.12), 0 0 0 3px color-mix(in srgb, var(--nc-accent) 12%, transparent);
}
.nav-card .arrow {
    position: absolute; top: 1.15rem; right: 1.15rem;
    color: #98a2b3; font-size: 1rem; line-height: 1;
    transition: transform .2s ease, color .2s ease;
}
.nav-card:hover .arrow { transform: translate(2px,-2px); color: var(--nc-accent); }
.nav-icon {
    width: 40px; height: 40px; border-radius: 11px;
    background: var(--nc-icon-bg);
    border: 1px solid color-mix(in srgb, var(--nc-accent) 18%, transparent);
    display: flex; align-items: center; justify-content: center;
    font-size: 18px; flex-shrink: 0;
}
.nav-title {
    font-family: 'Inter Tight', 'Inter', sans-serif;
    font-size: 1.02rem; font-weight: 700; letter-spacing: -0.015em;
    color: #0f172a; line-height: 1.2;
}
.nav-desc {
    font-size: 0.83rem; color: #475467;
    margin-top: 5px; line-height: 1.5;
}
.nav-tag {
    display: inline-block; font-size: 0.66rem;
    text-transform: uppercase; letter-spacing: 0.06em;
    font-weight: 600;
    padding: 3px 8px; border-radius: 999px; margin-top: auto;
    background: var(--nc-icon-bg);
    color: var(--nc-tag-color, var(--nc-accent));
    align-self: flex-start;
}

/* Footer */
.home-footer {
    border-top: 1px solid #e4e7ec; padding-top: 1.3rem;
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 8px;
}
.footer-brand {
    font-family: 'Inter Tight', 'Inter', sans-serif;
    font-size: 0.88rem; font-weight: 700; letter-spacing: -0.01em;
    color: #667085;
}
.footer-brand .accent { color: #4f46e5; }
.footer-note { font-size: 0.75rem; color: #98a2b3; }
</style>

<div class="home-wrap">

  <!-- Hero -->
  <div class="hero">
    <div class="hero-badge"><span class="dot"></span>2016 – 2026 Season Data</div>
    <div class="hero-title">Your edge on <span class="accent">every</span> game.</div>
    <div class="hero-sub">
        Team ratings, player stats, season projections and fantasy tools,
        built on <code>nfl_data_py</code> and a decade of NFL data.
    </div>
    <div class="stats-strip">
      <div class="strip-item"><div class="strip-num">32</div><div class="strip-lbl">Teams tracked</div></div>
      <div class="strip-item"><div class="strip-num">11</div><div class="strip-lbl">Seasons of data</div></div>
      <div class="strip-item"><div class="strip-num">10</div><div class="strip-lbl">Analytics tools</div></div>
    </div>
  </div>

  <!-- League -->
  <div class="section-lbl">League</div>
  <div class="nav-grid">
    <a href="/Team_Ratings" target="_self" class="nav-card-link" style="--nc-accent:#4f46e5; --nc-icon-bg:#eef2ff;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">📊</div>
        <div>
          <div class="nav-title">Team Ratings</div>
          <div class="nav-desc">PPG, OPPG, net rating, and an offense vs. defense scatter with team logos.</div>
        </div>
        <span class="nav-tag">Rankings · Scatter</span>
      </div>
    </a>
    <a href="/Record_Predictions" target="_self" class="nav-card-link" style="--nc-accent:#7c3aed; --nc-icon-bg:#f5f3ff;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">🔮</div>
        <div>
          <div class="nav-title">Season Projections</div>
          <div class="nav-desc">Projected records and expected finish, set against market win totals.</div>
        </div>
        <span class="nav-tag">Model · Market</span>
      </div>
    </a>
    <a href="/Player_Stats" target="_self" class="nav-card-link" style="--nc-accent:#2563eb; --nc-icon-bg:#eff6ff;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">🏃</div>
        <div>
          <div class="nav-title">Player Stats</div>
          <div class="nav-desc">Season leaders in passing, rushing, and receiving, plus EPA charts.</div>
        </div>
        <span class="nav-tag">Leaders · EPA</span>
      </div>
    </a>
    <a href="/Schedule" target="_self" class="nav-card-link" style="--nc-accent:#059669; --nc-icon-bg:#ecfdf5;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">📅</div>
        <div>
          <div class="nav-title">Schedule</div>
          <div class="nav-desc">Full game results with scores and upcoming matchups by week.</div>
        </div>
        <span class="nav-tag">Results · Upcoming</span>
      </div>
    </a>
    <a href="/Historical" target="_self" class="nav-card-link" style="--nc-accent:#d97706; --nc-icon-bg:#fffbeb;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">📈</div>
        <div>
          <div class="nav-title">Historical Trends</div>
          <div class="nav-desc">Multi-season trend lines and a league-wide performance heatmap.</div>
        </div>
        <span class="nav-tag">Trends · Heatmap</span>
      </div>
    </a>
  </div>

  <!-- Fantasy -->
  <div class="section-lbl">Fantasy</div>
  <div class="nav-grid">
    <a href="/Fantasy" target="_self" class="nav-card-link" style="--nc-accent:#7c3aed; --nc-icon-bg:#f5f3ff;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">🏆</div>
        <div>
          <div class="nav-title">Fantasy Football</div>
          <div class="nav-desc">Season totals, per-game averages, and weekly consistency.</div>
        </div>
        <span class="nav-tag">PPR · Leaders · Weekly</span>
      </div>
    </a>
    <a href="/Player_Comparison" target="_self" class="nav-card-link" style="--nc-accent:#db2777; --nc-icon-bg:#fdf2f8;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">⚔️</div>
        <div>
          <div class="nav-title">Player Comparison</div>
          <div class="nav-desc">Head-to-head: model projections, ESPN consensus, and last season.</div>
        </div>
        <span class="nav-tag">Head-to-head</span>
      </div>
    </a>
    <a href="/Draft_Simulator" target="_self" class="nav-card-link" style="--nc-accent:#ea580c; --nc-icon-bg:#fff7ed;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">🏈</div>
        <div>
          <div class="nav-title">Draft Simulator</div>
          <div class="nav-desc">Practice against robot drafters while you pick from your own big board.</div>
        </div>
        <span class="nav-tag">Mock draft</span>
      </div>
    </a>
    <a href="/Board_Report_Card" target="_self" class="nav-card-link" style="--nc-accent:#0891b2; --nc-icon-bg:#ecfeff;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">📋</div>
        <div>
          <div class="nav-title">Board Report Card</div>
          <div class="nav-desc">What the frozen preseason board predicted, what happened, and why.</div>
        </div>
        <span class="nav-tag">Accuracy · Grades</span>
      </div>
    </a>
    <a href="/Fantasy_Football_League" target="_self" class="nav-card-link" style="--nc-accent:#ca8a04; --nc-icon-bg:#fefce8;">
      <div class="nav-card"><span class="arrow">↗</span>
        <div class="nav-icon">👑</div>
        <div>
          <div class="nav-title">My League</div>
          <div class="nav-desc">Live standings, rosters and matchups from your ESPN league.</div>
        </div>
        <span class="nav-tag">ESPN · Live</span>
      </div>
    </a>
  </div>

  <!-- Footer -->
  <div class="home-footer">
    <div class="footer-brand">NFL <span class="accent">Analytics</span></div>
    <div class="footer-note">Data via nfl_data_py &nbsp;·&nbsp; Built with Streamlit</div>
  </div>

</div>
""", unsafe_allow_html=True)
