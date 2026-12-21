"""Historical Player Stats: MINT leaderboards for quarterbacks.

A Player Stats subpage (no sidebar link of its own, like Player Search).
Three views: all-time career leaders with a cumulative MINT chart, the best
single seasons, and the current season's leaders. QBs only for now.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from utils.styles import NFL_CSS, TEAM_COLORS, PLOTLY_LAYOUT
from utils.data_loader import get_base_dir, _file_mtime
from utils.nav import render_sidebar_nav
from utils.filters import filter_bar
from utils.mint import load_or_build, history_path, load_extras
from utils.awards import (mvp_place, honors_icon, legend_icon, career_icon, in_hall, jacket_icon, title_split, mvp_count,
                          career_legend_icon, TITLES, MVP, MVP_CLASSIC)
from utils.art import cartoon

st.set_page_config(page_title="Historical Player Stats · NFL", page_icon="📈", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)
render_sidebar_nav(current_page="16_Historical_Player_Stats")

if st.button("← Back to Player Stats", key="hps_back"):
    st.switch_page("pages/2_Player_Stats.py")

st.markdown("""
<div class="nfl-page-header">
    <div class="icon">📈</div>
    <div>
        <div class="title">Historical Player Stats</div>
        <div class="subtitle">MINT leaders · quarterbacks · 1999 to today · career, best seasons and this year</div>
    </div>
</div>
<div class="gold-rule"></div>
""", unsafe_allow_html=True)

RAW = get_base_dir() / "data" / "raw"
W_MTIME = _file_mtime(RAW / "weekly.csv")


DERIVED = get_base_dir() / "data" / "derived"


@st.cache_data(show_spinner="Updating MINT for the latest games (about a minute)…")
def _mint(w_mtime: float, h_mtime: float, code_mtime: float):
    # Reads the saved data/derived/mint.parquet, plus the small extras saved
    # beside it (passing leaders, headshots, current week). The player logs are
    # only read if those are out of date, so a normal visit stays light on memory.
    out, info = load_or_build(RAW, DERIVED)
    return out, info, *load_extras(DERIVED)


import utils.mint as _mint_mod
allm, info, LEADERS, faces, EXTRAS = _mint(W_MTIME, _file_mtime(history_path(RAW)),
                                           _file_mtime(Path(_mint_mod.__file__)))
if allm.empty:
    st.warning("No player data found. Run load_nfl_data.py first.")
    st.stop()

PPW = info["points_per_win"]
q = allm[allm["position"] == "QB"].copy()
q = q[q["n_pass"].fillna(0) > 0]
q["face"] = q["player_id"].map(faces)
q["epa_db"] = q["rate_pass"]
# Points over an average QB: the rates are already centred on that season's
# league average, so opportunities x rate is value above average.
q["above_avg"] = (q["n_pass"].fillna(0) * q["rate_pass"].fillna(0)
                  + q["n_rush"].fillna(0) * q["rate_rush"].fillna(0))
CUR = int(q["season"].max())
first = int(q["season"].min())
cur_week = int(EXTRAS["cur_week"])


q = q.merge(LEADERS, on=["season", "player_id"], how="left")
q[["yds_lead", "td_lead"]] = q[["yds_lead", "td_lead"]].fillna(False).astype(bool)
q["mvp"] = [mvp_place(y, n) for y, n in zip(q["season"], q["player"])]
q["honors"] = [honors_icon(m, y, t, in_hall(n, s)) for m, y, t, n, s in
               zip(q["mvp"], q["yds_lead"], q["td_lead"], q["player"], q["season"])]
# A blank image, so a row without honors shows nothing rather than "None".
_BLANK = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
q["honors"] = q["honors"].fillna(_BLANK)
q["era"] = "Modern"
q["key"] = q["player_id"]
q["face"] = q["face"].fillna(_BLANK)
MODERN_FIRST = first

# NFL.com names a franchise by its current name (the Oilers are "Tennessee Titans").
TEAM_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Colts": "BAL",
    "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF", "Carolina Panthers": "CAR",
    "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Dallas Texans": "KC", "Denver Broncos": "DEN",
    "Detroit Lions": "DET", "Green Bay Packers": "GB", "Houston Texans": "HOU",
    "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LAR",
    "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN", "New England Patriots": "NE",
    "New Orleans Saints": "NO", "New York Giants": "NYG", "New York Jets": "NYJ",
    "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN",
    "Washington Commanders": "WAS",
}

CLASSIC_PATH = get_base_dir() / "data" / "derived" / "mint_classic.parquet"


@st.cache_data(show_spinner=False)
def _classic(mtime: float) -> tuple[pd.DataFrame, dict]:
    """MINT Classic rows (pre-1999) shaped like the modern table."""
    import json
    c = pd.read_parquet(CLASSIC_PATH)
    meta = json.loads(CLASSIC_PATH.with_suffix(".json").read_text())
    lead = pd.read_csv(RAW / "nflcom_history" / "season_passing_leaders.csv")
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")
    lead["yds"], lead["td"] = num(lead["Pass Yds"]), num(lead["TD"])
    yl = lead.loc[lead["yds"] == lead.groupby("season")["yds"].transform("max"), ["season", "slug"]]
    tl = lead.loc[lead["td"] == lead.groupby("season")["td"].transform("max"), ["season", "slug"]]
    c["yds_lead"] = pd.MultiIndex.from_frame(c[["season", "slug"]]).isin(pd.MultiIndex.from_frame(yl))
    c["td_lead"] = pd.MultiIndex.from_frame(c[["season", "slug"]]).isin(pd.MultiIndex.from_frame(tl))
    return c, meta


classic_on = CLASSIC_PATH.exists()
if classic_on:
    cl, CL_META = _classic(_file_mtime(CLASSIC_PATH))
    # One career across the 1998/99 seam: a Classic QB whose name matches a
    # modern QB who debuted by 2001 is the same player (Marino, Manning, Favre).
    debut = q.groupby("player")["season"].min()
    same = {n: q.loc[q["player"] == n, "player_id"].iloc[0]
            for n in cl["player"].unique() if n in debut.index and debut[n] <= 2001}
    qc = pd.DataFrame(dict(
        season=cl["season"], player=cl["player"],
        team=cl["team"].map(TEAM_ABBR).fillna("—"), games=cl["games"],
        n_pass=cl["db"], epa_db=cl["epa_db"], above_avg=cl["above_avg"], mint=cl["mint"],
        se=np.nan, era="Classic", face=_BLANK,
        # AP MVP only: second and third place aren't recorded for these years
        mvp=[int(MVP_CLASSIC.get(s) == n) for n, s in zip(cl["player"], cl["season"])]))
    qc["honors"] = [honors_icon(m, y, t, in_hall(n, s)) or _BLANK for m, y, t, n, s in
                    zip(qc["mvp"], cl["yds_lead"], cl["td_lead"], cl["player"], cl["season"])]
    qc["key"] = [same.get(n, "nflcom:" + sl) for n, sl in zip(cl["player"], cl["slug"])]
    qc["player_id"] = qc["key"]
    # Carry a modern headshot back to the same player's Classic seasons.
    mface = q.groupby("player_id")["face"].last()
    qc["face"] = qc["key"].map(mface).fillna(_BLANK)
    qa = pd.concat([q, qc], ignore_index=True)
else:
    qa = q

HOF_CHIP = (f'<span class="hon-chip"><img src="{jacket_icon()}" alt="">Hall of Fame</span>')
HONORS = st.column_config.ImageColumn("Honors", width=110,
                                      help="Hall of Fame (gold jacket), AP MVP finish, "
                                           "passing-yards leader, passing-TD leader. "
                                           "See the key above the table.")


def _legend(current: bool = False) -> None:
    items = [("mvp1", "MVP"), ("mvp2", "2nd"), ("mvp3", "3rd"),
             ("yards", "Yds leader"), ("tds", "TD leader")]
    if current:
        items = items[3:]
    chips = "".join(f'<span class="hon-chip"><img src="{legend_icon(k)}" alt="">{t}</span>'
                    for k, t in items)
    st.markdown(f'<div class="hon-legend"><span class="hon-key">Key</span>{HOF_CHIP}{chips}</div>',
                unsafe_allow_html=True)

# ── How MINT works: the illustrated explainer ───────────────────────────────
st.markdown("""<style>
/* Filters: smaller buttons so View's three options fit on one row beside Era
   and Position, instead of "2026 Leaders" dropping to a second line. */
.st-key-fbar_hps [data-testid="stButtonGroup"] button {
  min-height: 2rem !important; padding: 0.2rem 0.65rem !important; }
.st-key-fbar_hps [data-testid="stButtonGroup"] button,
.st-key-fbar_hps [data-testid="stButtonGroup"] button p {
  font-size: 0.74rem !important; letter-spacing: 0.04em; white-space: nowrap; }
.st-key-fbar_hps [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  min-height: 2rem; font-size: 0.82rem; }
/* The site-wide rule gives every column the same 320px share; here View needs
   the most room and Position the least. They still wrap on narrow screens. */
.st-key-fbar_hps [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) {
  flex: 3 1 400px !important; min-width: min(400px, 100%) !important; }
.st-key-fbar_hps [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {
  flex: 2 1 240px !important; min-width: min(240px, 100%) !important; }
.st-key-fbar_hps [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {
  flex: 1.2 1 170px !important; min-width: min(170px, 100%) !important; }
.mint-hero { position: relative; display: grid; grid-template-columns: 150px 1fr; gap: 18px;
  align-items: center; background: var(--stock-light); border: 2.5px solid var(--ink);
  border-radius: 6px; box-shadow: 5px 5px 0 var(--ink); padding: 26px 20px 18px;
  margin: 6px 0 22px; }
.mint-hero::before { content: "How MINT works"; position: absolute; top: -13px; left: 14px;
  font-family: var(--font-label); font-weight: 700; font-size: .74rem; letter-spacing: .16em;
  text-transform: uppercase; color: #fff; background: var(--red); border: 2px solid var(--ink);
  padding: 1px 20px 1px 10px; clip-path: polygon(0 0,100% 0,calc(100% - 9px) 50%,100% 100%,0 100%); }
.mint-hero .toon { background: #fff; border: 2.5px solid var(--ink); border-radius: 50%;
  width: 150px; height: 150px; display: grid; place-items: center; overflow: hidden;
  box-shadow: 3px 3px 0 var(--mustard); transform: rotate(-4deg); }
.mint-hero .toon img { width: 128px; height: auto; }
.mint-hero .lede { font-size: .98rem; line-height: 1.45; color: var(--ink); margin: 0 0 12px; }
.mint-hero .lede b { color: var(--red); }
.mint-steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
.mint-step { position: relative; background: var(--stock); border: 2px solid var(--ink);
  border-radius: 5px; padding: 18px 10px 9px; font-size: .83rem; line-height: 1.35; }
.mint-step .n { position: absolute; top: -12px; left: 10px; width: 24px; height: 24px;
  border-radius: 50%; background: var(--mustard); border: 2px solid var(--ink);
  font-family: var(--font-display); font-size: .8rem; display: grid; place-items: center; }
.mint-step .h { font-family: var(--font-label); font-weight: 700; text-transform: uppercase;
  letter-spacing: .08em; font-size: .78rem; display: block; margin-bottom: 2px; }
.mint-formula { margin-top: 12px; background: var(--ink); color: #f8f0dc; border-radius: 4px;
  padding: 7px 12px; font-family: var(--font-label); letter-spacing: .05em; font-size: .9rem;
  text-align: center; }
.mint-formula b { color: var(--mustard); }
.mint-formula .official { margin-top: 7px; padding-top: 7px; border-top: 1px dashed rgba(248,240,220,.35);
  font-family: Georgia, 'Times New Roman', serif; letter-spacing: 0; }
.mint-formula .official .tag { font-family: var(--font-label); font-size: .66rem; letter-spacing: .14em;
  text-transform: uppercase; background: var(--mustard); color: var(--ink); border-radius: 3px;
  padding: 0 6px; margin-right: 8px; vertical-align: 2px; }
.mint-formula .official a.tag { text-decoration: none; cursor: pointer; border: 1.5px solid var(--mustard);
  box-shadow: 2px 2px 0 rgba(0,0,0,.35); transition: transform .12s, box-shadow .12s; }
.mint-formula .official a.tag:hover { background: #fff; transform: translate(-1px,-1px);
  box-shadow: 3px 3px 0 rgba(0,0,0,.45); color: var(--ink); }
.mint-formula .official .eq { font-style: italic; font-size: .98rem; }
.mint-formula .official .def { display: block; margin-top: 4px; font-size: .74rem; line-height: 1.4;
  color: rgba(248,240,220,.78); font-style: normal; }
@media (max-width: 760px) {
  .mint-hero { grid-template-columns: 1fr; justify-items: center; padding-top: 22px; }
  .mint-hero .toon { width: 110px; height: 110px; } .mint-hero .toon img { width: 94px; }
  .mint-hero .lede { text-align: center; }
  .mint-steps { grid-template-columns: 1fr 1fr; row-gap: 16px; }
}
</style>""", unsafe_allow_html=True)
st.markdown(f"""<div class="mint-hero">
<div class="toon">{cartoon("qb_pass", 128)}</div>
<div>
<p class="lede"><b>MINT</b> (Marginal Impact Net of Teammates) is our one-number grade for a
QB: how many points he added over the backup a team could sign off the street.
Think <b>VORP for football</b>.</p>
<div class="mint-steps">
<div class="mint-step"><span class="n">1</span><span class="h">Score every snap</span>
Each dropback and run is graded by expected points added (EPA).</div>
<div class="mint-step"><span class="n">2</span><span class="h">Take out the help</span>
His receivers' share comes off, and tough defenses count for more.</div>
<div class="mint-step"><span class="n">3</span><span class="h">Measure vs a backup</span>
Compare his points per play with a replacement-level QB's that season.</div>
<div class="mint-step"><span class="n">4</span><span class="h">Turn it into wins</span>
Add it up over every play: about {PPW:.0f} points = 1 win.</div>
</div>
<div class="mint-formula">
<div class="casual">MINT = <b>plays</b> × ( <b>his points per play</b> − <b>a backup's</b> )</div>
<div class="official"><a class="tag" href="MINT_Example" target="_self"
title="See MINT worked out step by step for Cam Newton's 2015 season">Official · see it worked out ›</a>
<span class="eq">MINT<sub>i,s</sub> = Σ<sub>c ∈ {{pass, rush}}</sub> n<sub>c</sub> · ( r̂<sub>c</sub> − r<sub>c</sub><sup>repl</sup> )
&nbsp;·&nbsp; Wins = MINT ÷ {PPW:.1f}</span>
<span class="def">where r̂<sub>c</sub> is the player's effect in
y = α·EPA + (1 − α)·EPA<sub>box</sub> ~ player + opponent (+ receivers / blockers) + ε,
shrunk by a mixed model (EM-REML) and centred on season s's league average;
r<sup>repl</sup> is the average rate of players below the league's 32 starting jobs.</span></div>
</div>
</div></div>""", unsafe_allow_html=True)

# ── View buttons ─────────────────────────────────────────────────────────────
VIEWS = ["All-Time Leaders", "Best Seasons", f"{CUR} Leaders"]
with filter_bar("hps"):
    c1, c3, c2 = st.columns([3.2, 2, 1.2], vertical_alignment="bottom")
    view = c1.segmented_control("View", VIEWS, default=VIEWS[0], key="hps_view") or VIEWS[0]
    # Running backs and receivers have season leaders; careers stay QB-only for now.
    career = view == VIEWS[0]
    pos = c2.selectbox("Position", ["QB"] if career else ["QB", "RB", "WR", "TE"],
                       key=f"hps_pos_{career}",
                       help="QB only for career leaders. RB, WR and TE have Best Seasons and "
                            f"{CUR} Leaders (1999 on).")
    era = "Modern"
    if classic_on and view != VIEWS[2] and pos == "QB":
        era = c3.segmented_control(
            "Era", ["Modern", "Classic", "All"], default="Modern", key="hps_era",
            help="Modern: 1999 on, full MINT from play-by-play. Classic: 1932–1998, "
                 "MINT Classic from season totals. All: both on one scale.") or "Modern"

ERA_ROWS = qa if era == "All" else qa[qa["era"] == era]
ERA_FIRST = int(ERA_ROWS["season"].min())
ERA_LAST = int(ERA_ROWS["season"].max())
ERA_LABEL = {"Modern": "Modern Era", "Classic": "Classic Era", "All": "All Eras"}[era]


def _classic_disclaimer() -> None:
    """How MINT Classic is built, and what it can't see. Shown for Classic and All."""
    if era == "Modern":
        return
    m = CL_META
    st.markdown(f"""<div class="cl-warn"><b>MINT Classic · read with care.</b> There is no
play-by-play before 1999, so seasons from 1932 to 1998 use a season-totals version of MINT.
It agrees with real MINT at <b>r = {m['r_modern']:.2f}</b> when run on the {m['n_modern']:,}
modern QB seasons where we have both, so treat Classic numbers as good estimates, not exact.</div>""",
                unsafe_allow_html=True)
    with st.expander("How MINT Classic was built, and how we adjusted for missing data"):
        st.markdown(f"""
**Source.** Season stat lines from NFL.com: each season's top 50 passers, and full career
pages for every QB who finished a season in the top 10 in passing yards (1932–1998).
Passers who were never top 10 aren't scored. The AFL (1960–69) is included. NFL.com's career
pages begin in 1950, so seasons before 1950 come from the season leaderboards instead: they
have passing but **no rushing and no team**, which slightly undersells running QBs of that era.

**1 · Box score to points.** A regression fitted on 1999–2025 QB seasons turns a season
line (attempts, completions, yards, TDs, INTs, sacks, sack yards, plus carries, rush yards
and rush TDs) into the expected points that line usually adds.

**2 · Missing sacks.** NFL.com counts sacks from the mid-1960s on, well ahead of the
official 1982 start. For **1947–1967** only yards lost to sacks were kept, so sack counts are
estimated from those yards at {abs(m['yds_per_sack']):.1f} yards per sack (the modern
average). Before **1947** there's no sack record at all, so those seasons use a version of
the model without sacks. On modern data, estimated sacks score as well as real counts, and
no sacks at all drops agreement only slightly (r 0.94 → 0.92).

**3 · Era.** Every season is compared with that season's own league average (its top 50
passers), so a 1950s line is judged against 1950s passers, not today's.

**4 · Replacement level.** As in MINT, a replacement QB is the average passer below the
league's starting jobs (one per team, using that season's team count).

**5 · Shrinkage.** Small samples are pulled toward average by the same amount MINT's model
uses for modern QBs, so one hot half-season can't top the board.

**6 · One scale.** Steps 1–5 are also run on 1999–2025 seasons, and one scale factor
(×{m['scale']:.2f}) lines them up with real MINT. That's why the **All** view can add
Classic and Modern seasons together.

**Why older totals are smaller.** MINT counts points added, so it grows with plays. Seasons
were 10–12 games until 1961 and 14 until 1977, and teams passed far less, so even the best
1940s–50s seasons can't reach modern totals. Compare a season with its own decade, or use
the per-play column (EPA/db vs avg), which is not affected by season length.

**What Classic can't see.** Receivers, opponents and game situations (MINT removes these
using every play), and lost fumbles (NFL.com gives total fumbles only). Pre-1999 seasons
have no ± range, MVP medals or headshots unless the player also appears in the modern data.
Careers that cross 1998/99 (Marino, Elway, Favre, Manning) are joined by name.
""")


st.markdown("""<style>
.mint-note { font-size: 0.85rem; color: #4a3b2b; margin: -4px 0 10px; }
.hon-legend { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px 12px;
  padding: 2px 0; margin: 2px 0 8px; }
.hon-key { font-family: var(--font-label); font-weight: 700; font-size: .62rem; letter-spacing: .14em;
  text-transform: uppercase; background: var(--ink); color: #f8f0dc; border-radius: 3px; padding: 1px 8px; }
.hon-chip { display: inline-flex; align-items: center; gap: 4px; font-size: .76rem; color: #4a3b2b; }
.hon-chip img { height: 16px; width: auto; }
.cl-warn { background: #fbf1d6; border: 2px solid var(--ink); border-left: 8px solid var(--mustard);
  border-radius: 4px; padding: 8px 12px; font-size: .86rem; line-height: 1.4; color: #2a2119;
  margin: 2px 0 8px; }
</style>""", unsafe_allow_html=True)


def _pts(label, help_text, maxv=None, fmt="%+.0f"):
    if maxv is not None:
        return st.column_config.ProgressColumn(label, help=help_text, format=fmt,
                                               min_value=0, max_value=float(maxv))
    return st.column_config.NumberColumn(label, help=help_text, format=fmt)


FACE = st.column_config.ImageColumn("", width="small")
HELP_MINT = ("Points the QB added over a replacement-level QB (a typical backup), "
             "after removing his receivers' share and adjusting for opponents.")
HELP_AVG = "Points added over an average QB in the same season."
HELP_EPA = "Expected points added per dropback, compared with that season's league average."


def _close(a: str, b: str) -> bool:
    """Two hex colours too alike to tell apart as separate lines."""
    x = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    y = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return sum((p - q) ** 2 for p, q in zip(x, y)) < 90 ** 2


def _pale(c: str) -> bool:
    """Too light to read as a line on the cream page (Saints gold, Raiders silver)."""
    r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b > 150


import inspect as _inspect
_CAN_ALIGN = "alignment" in _inspect.signature(st.column_config.NumberColumn).parameters


# Tight widths (px) and short headers, so a whole table fits across a laptop
# screen without scrolling sideways. Full names stay in each column's help.
WIDTHS = {"rank": 46, "face": 40, "player": 124, "teams": 96, "team": 50, "trophies": 124,
          "honors": 80, "mint": 108, "wins": 54, "per_season": 62, "years": 64, "seasons": 50,
          "games": 50, "dropbacks": 60, "n_pass": 60, "epa_db": 64, "above_avg": 60,
          "best": 78, "season": 56, "range": 46, "mint_pg": 60, "pace": 56, "pace_rank": 54,
          "n_rush": 56, "n_rec": 56, "rate_rush": 66, "rate_rec": 66}
SHORT = {"seasons": ("Szns", "Seasons played."), "games": ("G", "Games played."),
         "dropbacks": ("DBs", "Dropbacks: pass attempts plus sacks."),
         "n_pass": ("DBs", "Dropbacks: pass attempts plus sacks."),
         "epa_db": ("EPA/db", None), "above_avg": ("vs Avg", None),
         "per_season": ("Per szn", None), "best": ("Best", "His best season and its MINT."),
         "mint_pg": ("Per G", "MINT per game."), "pace": ("Pace", "MINT over a 17-game season at this rate."),
         "n_rush": ("Car", "Carries."), "n_rec": ("Tgts", "Targets."),
         "rate_rush": ("EPA/car", "Expected points added per carry, compared with that season's "
                                  "league average, after the model's adjustments."),
         "rate_rec": ("EPA/tgt", "Expected points added per target, compared with that season's "
                                 "league average, after crediting the passer and adjusting "
                                 "for opponents.")}


def _table(df, cols, config, height=None, row_height=None):
    d = df[cols]
    config = dict(config)
    for c in cols:
        cfg = config.get(c)
        cfg = {"label": cfg} if isinstance(cfg, str) else dict(cfg or {})
        if c in WIDTHS:
            cfg["width"] = WIDTHS[c]
        if c in SHORT:
            label, help_text = SHORT[c]
            cfg["label"] = label
            if help_text and not cfg.get("help"):
                cfg["help"] = help_text
        config[c] = cfg
    if _CAN_ALIGN:     # centre the number columns (Streamlit 1.51+; older ones skip it)
        config = dict(config)
        for c in cols:
            if pd.api.types.is_numeric_dtype(d[c]):
                cfg = config.get(c)
                cfg = {"label": cfg} if isinstance(cfg, str) else dict(cfg or {})
                cfg["alignment"] = "center"
                config[c] = cfg
    st.dataframe(d, hide_index=True, use_container_width=True, row_height=row_height,
                 column_config=config, height=height or "auto")


def _skill_view(pos: str) -> None:
    """Best Seasons and this season's leaders for RB, WR or TE.

    The same MINT fit grades every snap: a back's carries and targets, a
    receiver's targets, each net of his passer, blockers and opponents, against
    a replacement-level player at his position."""
    s = allm[allm["position"] == pos].copy()
    s["n_rush"] = s["n_rush"].fillna(0)
    s["n_rec"] = s["n_rec"].fillna(0)
    s = s[s["n_rush"] + s["n_rec"] > 0]
    # No carries or no targets: show 0 rather than a blank rate.
    s.loc[s["n_rush"] == 0, "rate_rush"] = 0.0
    s.loc[s["n_rec"] == 0, "rate_rec"] = 0.0
    s["face"] = s["player_id"].map(faces).fillna(_BLANK)
    s["honors"] = [jacket_icon() if in_hall(n, y) else _BLANK
                   for n, y in zip(s["player"], s["season"])]
    s["above_avg"] = s["n_rec"] * s["rate_rec"].fillna(0) + s["n_rush"] * s["rate_rush"].fillna(0)
    s["wins"] = s["mint"] / PPW
    name = {"RB": "running back", "WR": "wide receiver", "TE": "tight end"}[pos]
    help_mint = (f"Points the {name} added over a replacement-level {name} (a typical "
                 "backup), after removing his passer's and blockers' share and adjusting "
                 "for opponents.")
    usage = ["n_rush", "n_rec", "rate_rush", "rate_rec"] if pos == "RB" else ["n_rec", "rate_rec"]
    base_cfg = {
        "rank": st.column_config.NumberColumn("Rank", width="small"),
        "face": FACE, "player": pos, "team": "Team", "games": "Games",
        "honors": st.column_config.ImageColumn("Honors", help="Gold jacket: Hall of Fame."),
        "season": st.column_config.NumberColumn("Season", format="%d"),
        "n_rush": st.column_config.NumberColumn("Carries", format="%d"),
        "n_rec": st.column_config.NumberColumn("Targets", format="%d"),
        "rate_rush": st.column_config.NumberColumn("EPA/carry", format="%+.3f"),
        "rate_rec": st.column_config.NumberColumn("EPA/target", format="%+.3f"),
        "above_avg": _pts("Pts vs avg", f"Points added over an average {name} in the same season."),
        "wins": st.column_config.NumberColumn("Wins", format="%+.1f"),
    }
    if view == "Best Seasons":
        st.markdown(f"#### Best single seasons by a {name}, {first}–{CUR}")
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        yr = c1.slider("Seasons", first, CUR, (first, CUR), key=f"hps_yrs_{pos}")
        full = c2.toggle(f"Full seasons only (leave out {CUR})", value=False, key=f"hps_full_{pos}")
        b = s[s["season"].between(*yr)]
        if full:
            b = b[b["season"] < CUR]
        b = b.sort_values("mint", ascending=False).reset_index(drop=True)
        b["rank"] = range(1, len(b) + 1)
        b["range"] = b["se"].map(lambda v: "—" if pd.isna(v) else f"± {v:.0f}")
        st.markdown('<div class="mint-note">The ± column is the rough uncertainty in each '
                    'season\'s MINT; seasons within it of each other are close to a tie.</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="hon-legend"><span class="hon-key">Key</span>{HOF_CHIP}</div>',
                    unsafe_allow_html=True)
        _table(b, ["rank", "face", "player", "honors", "season", "team", "games", *usage, "above_avg",
                   "mint", "wins", "range"], {
            **base_cfg,
            "mint": _pts("MINT", help_mint, b["mint"].max() if len(b) else 1),
            "range": st.column_config.TextColumn("±", help="One standard error."),
        }, height=620)
        return
    c = s[s["season"] == CUR].sort_values("mint", ascending=False).reset_index(drop=True)
    c["rank"] = range(1, len(c) + 1)
    c["mint_pg"] = c["mint"] / c["games"]
    c["pace"] = c["mint_pg"] * 17
    past = s.loc[s["season"] < CUR, "mint"].to_numpy()
    c["pace_rank"] = c["pace"].map(lambda v: int((past > v).sum()) + 1)
    st.markdown(f"#### {CUR} MINT leaders · {name}s · through week {cur_week}")
    if len(c):
        lead = c.iloc[0]
        k1, k2, k3 = st.columns(3)
        k1.metric("MINT leader", lead["player"], f"{lead['mint']:+.0f} pts")
        k2.metric("17-game pace", f"{lead['pace']:+.0f} pts",
                  f"#{lead['pace_rank']} {pos} season since {first}", delta_color="off")
        col, floor, label = (("rate_rush", 100, "Best EPA per carry") if pos == "RB"
                             else ("rate_rec", 50, "Best EPA per target"))
        volume = "n_rush" if pos == "RB" else "n_rec"
        best = c[c[volume] >= floor].sort_values(col, ascending=False)
        if len(best):
            r = best.iloc[0]
            k3.metric(label, r["player"], f"{r[col]:+.3f}")
    _table(c, ["rank", "face", "player", "honors", "team", "games", *usage, "above_avg", "mint", "wins",
               "mint_pg", "pace", "pace_rank"], {
        **base_cfg,
        "mint": _pts("MINT", help_mint, c["mint"].max() if len(c) else 1),
        "mint_pg": st.column_config.NumberColumn("MINT / game", format="%+.1f"),
        "pace": st.column_config.NumberColumn("17-game pace", format="%+.0f"),
        "pace_rank": st.column_config.NumberColumn(
            "Pace rank", help=f"Where the 17-game pace would rank among all {pos} seasons "
                              f"{first}–{CUR - 1}.",
            format="#%d"),
    }, height=620)


# ══════════════════════════════════════════════════════════════════════════════
if pos != "QB":
    _skill_view(pos)

elif view == "All-Time Leaders":
    q = ERA_ROWS.assign(player_id=ERA_ROWS["key"])
    car = (q.sort_values("season").groupby("player_id").agg(
        player=("player", "last"), team=("team", "last"), face=("face", "last"),
        teams=("team", lambda t: ", ".join(dict.fromkeys(x for x in t if x and x != "—")) or "—"),
        first=("season", "min"), last=("season", "max"), seasons=("season", "nunique"),
        games=("games", "sum"), dropbacks=("n_pass", "sum"), mint=("mint", "sum"),
        above_avg=("above_avg", "sum"), peak=("mint", "max"))
        .reset_index())
    best_yr = q.loc[q.groupby("player_id")["mint"].idxmax(), ["player_id", "season"]]
    car = car.merge(best_yr.rename(columns={"season": "peak_yr"}), on="player_id")
    wsum = (q.assign(x=q["epa_db"] * q["n_pass"]).groupby("player_id")["x"].sum())
    car["epa_db"] = car["player_id"].map(wsum) / car["dropbacks"]
    car["wins"] = car["mint"] / PPW
    car["per_season"] = car["mint"] / car["seasons"]
    car["years"] = car["first"].astype(str) + "–" + car["last"].astype(str).str[-2:]
    car["best"] = car["peak_yr"].astype(str) + " · " + car["peak"].round(0).map("{:+.0f}".format)
    # Honors are for the whole career, whichever era the MINT columns cover, so
    # Favre keeps his 1996 ring in the Modern view. Counted by name, not by the
    # seasons on file, so Otto Graham's AAFC titles count too.
    seasons_of = qa.groupby("player_id")["season"].agg(set)
    car["titles"] = [title_split(n) for n in car["player"]]
    car["mvps"] = [mvp_count(n) for n in car["player"]]
    car["trophies"] = [career_icon(t, m, any(in_hall(r.player, y) for y in seasons_of[r.player_id]))
                       or _BLANK for t, m, r in zip(car["titles"], car["mvps"], car.itertuples())]
    car = car.sort_values("mint", ascending=False).reset_index(drop=True)
    car["rank"] = range(1, len(car) + 1)

    st.markdown(f"#### Career MINT leaders, {ERA_FIRST}–{ERA_LAST} ({ERA_LABEL})")
    note = {
        "Modern": f"Careers are counted from {MODERN_FIRST}, the first season with play-by-play, "
                  "so anyone who started earlier (Brett Favre, Peyton Manning's 1998 rookie year) "
                  "is missing those years. Switch Era to All to add them.",
        "Classic": "Seasons 1932–1998 only, scored by MINT Classic. Careers that ran past 1998 "
                   "stop there; switch Era to All for the whole career.",
        "All": "Classic seasons (to 1998) and Modern seasons (1999 on) added together on one "
               "points scale. Careers that cross 1998/99 are joined.",
    }[era]
    if ERA_LAST == CUR:
        note = f"{CUR} is in progress (through week {cur_week}). " + note
    st.markdown(f'<div class="mint-note">{note}</div>', unsafe_allow_html=True)
    _classic_disclaimer()

    st.markdown(f'<div class="hon-legend"><span class="hon-key">Key</span>{HOF_CHIP}'
                + "".join(f'<span class="hon-chip"><img src="{career_legend_icon(k)}" alt="">{t}</span>'
                          for k, t in (("title", "Championships"), ("mvp", "MVP awards")))
                + '</div>', unsafe_allow_html=True)
    _table(car, ["rank", "face", "player", "teams", "trophies", "mint", "wins", "per_season", "years",
                 "seasons", "games", "dropbacks", "epa_db", "above_avg", "best"], {
        "rank": st.column_config.NumberColumn("Rank", width="small"),
        "face": FACE, "player": "QB",
        "trophies": st.column_config.ImageColumn(
            "Honors", width=130,
            help="Gold jacket: Hall of Fame. Trophies: championships as the starting QB (Lombardi for Super Bowls, "
                 "Ed Thorp cup for NFL titles before them, AFL trophy 1960–65, AAFC trophy 1946–49). Gold medal: AP MVP awards (since 1957). "
                 "Counted over his whole career, whichever era is selected."),
        "teams": st.column_config.TextColumn("Teams", width="medium", help="Every team he played for, in order."),
        "years": "Years",
        "seasons": "Seasons", "games": "Games",
        "dropbacks": st.column_config.NumberColumn("Dropbacks", format="%d"),
        "epa_db": st.column_config.NumberColumn("EPA/db vs avg", help=HELP_EPA, format="%+.3f"),
        "above_avg": _pts("Pts vs avg", HELP_AVG),
        "mint": _pts("Career MINT", HELP_MINT, car["mint"].max()),
        "wins": st.column_config.NumberColumn("Wins", format="%+.1f"),
        "per_season": _pts("MINT / season", "Career MINT divided by seasons played."),
        "best": st.column_config.TextColumn("Best season"),
    }, height=620)

    # ── Cumulative chart ──
    names = car["player"].tolist()
    picks = st.multiselect("Compare QBs", names, default=names[:3], key="hps_cmp",
                           max_selections=10,
                           help="Pick any QBs to chart. The top three career leaders show first.")
    if picks:
        fallback = ["#c8322b", "#1f6b37", "#2a5d9f", "#e3a52b", "#6b3fa0",
                    "#2a2119", "#d16a1d", "#0f7c7c", "#a3346b", "#5b6b2b"]
        used, fig = set(), go.Figure()
        top, longest = 0, 1
        for i, name in enumerate(picks):
            pid = car.loc[car["player"] == name, "player_id"].iloc[0]
            s = q[q["player_id"] == pid].sort_values("season")
            # x is the nth season he played, so careers line up from year one
            # whenever they began; a skipped year (injury, bench) is not a step.
            per = s.reset_index(drop=True)
            n = list(range(1, len(per) + 1))
            cum = per["mint"].cumsum()
            longest = max(longest, len(n))
            color = TEAM_COLORS.get(str(s["team"].iloc[-1]), fallback[i % len(fallback)])
            if _pale(color) or any(_close(color, u) for u in used):
                color = next(c for c in fallback if not any(_close(c, u) for u in used))
            used.add(color)
            top = max(top, cum.max())
            hover = [f"<b>{name}</b> · season {k} ({int(y)}, {t})<br>"
                     f"That season: {v:+.0f} pts<br>"
                     f"Career: <b>{c:+.0f}</b> pts ({c / PPW:+.1f} wins)"
                     for k, y, v, t, c in zip(n, per["season"], per["mint"], per["team"], cum)]
            fig.add_trace(go.Scatter(
                x=n, y=cum.round(1), mode="lines+markers", name=name,
                line=dict(color=color, width=3), hovertext=hover, hoverinfo="text",
                marker=dict(size=8, color=color, line=dict(color="#2a2119", width=1.5)),
            ))
            fig.add_annotation(x=n[-1], y=cum.iloc[-1], text=f"<b>{name.split()[-1]}</b>",
                               showarrow=False, xanchor="left", xshift=9, xref="x",
                               font=dict(size=12, color=color))
        lay = dict(PLOTLY_LAYOUT)
        lay["xaxis"] = dict(PLOTLY_LAYOUT["xaxis"], title="Seasons played", tickformat="d",
                            tick0=1, dtick=1 if longest <= 12 else 2,
                            range=[0.5, longest + 0.5])
        lay["yaxis"] = dict(PLOTLY_LAYOUT["yaxis"], title="Cumulative MINT (points)",
                            zeroline=True, zerolinewidth=1.5)
        lay["margin"] = dict(l=20, r=78, t=40, b=20)
        fig.update_layout(**lay, title_text="", height=460, hovermode="closest",
                          legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                      xanchor="center", x=0.5))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Each point is the QB's running career total. {PPW:.0f} points ≈ 1 win. "
                   f"Seasons are numbered from his first in this view ({ERA_FIRST} at the earliest), "
                   "counting only seasons he played; a dip is a season below replacement. "
                   "Hover a point for the year and team.")

# ══════════════════════════════════════════════════════════════════════════════
elif view == "Best Seasons":
    st.markdown(f"#### Best single seasons, {ERA_FIRST}–{ERA_LAST} ({ERA_LABEL})")
    _classic_disclaimer()
    with st.container():
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        yr = c1.slider("Seasons", ERA_FIRST, ERA_LAST, (ERA_FIRST, ERA_LAST), key=f"hps_yrs_{era}")
        full = c2.toggle(f"Full seasons only (leave out {CUR})", value=False, key="hps_full",
                         disabled=ERA_LAST != CUR)
    b = ERA_ROWS[ERA_ROWS["season"].between(*yr)]
    if full:
        b = b[b["season"] < CUR]
    b = b.sort_values("mint", ascending=False).reset_index(drop=True)
    b["rank"] = range(1, len(b) + 1)
    b["wins"] = b["mint"] / PPW
    b["range"] = b["se"].map(lambda s: "—" if pd.isna(s) else f"± {s:.0f}")
    st.markdown('<div class="mint-note">The ± column is the rough uncertainty in each '
                'season\'s MINT; seasons within it of each other are close to a tie.</div>',
                unsafe_allow_html=True)
    _legend()
    _table(b, ["rank", "face", "player", "honors", "season", "team", "games", "n_pass", "epa_db",
               "above_avg", "mint", "wins", "range"], {
        "rank": st.column_config.NumberColumn("Rank", width="small"),
        "face": FACE, "player": "QB", "honors": HONORS,
        "season": st.column_config.NumberColumn("Season", format="%d"),
        "team": "Team", "games": "Games",
        "n_pass": st.column_config.NumberColumn("Dropbacks", format="%d"),
        "epa_db": st.column_config.NumberColumn("EPA/db vs avg", help=HELP_EPA, format="%+.3f"),
        "above_avg": _pts("Pts vs avg", HELP_AVG),
        "mint": _pts("MINT", HELP_MINT, b["mint"].max() if len(b) else 1),
        "wins": st.column_config.NumberColumn("Wins", format="%+.1f"),
        "range": st.column_config.TextColumn("±", help="One standard error."),
    }, height=620)

# ══════════════════════════════════════════════════════════════════════════════
else:
    c = q[q["season"] == CUR].sort_values("mint", ascending=False).reset_index(drop=True)
    c["rank"] = range(1, len(c) + 1)
    c["wins"] = c["mint"] / PPW
    c["mint_pg"] = c["mint"] / c["games"]
    c["pace"] = c["mint_pg"] * 17
    # Where this season would rank among every full season so far.
    past = q.loc[q["season"] < CUR, "mint"].to_numpy()
    c["pace_rank"] = c["pace"].map(lambda v: int((past > v).sum()) + 1)

    st.markdown(f"#### {CUR} MINT leaders · through week {cur_week}")
    if len(c):
        lead = c.iloc[0]
        k1, k2, k3 = st.columns(3)
        k1.metric("MINT leader", lead["player"], f"{lead['mint']:+.0f} pts")
        k2.metric("17-game pace", f"{lead['pace']:+.0f} pts",
                  f"#{lead['pace_rank']} season since {first}", delta_color="off")
        best_rate = c[c["n_pass"] >= 150].sort_values("epa_db", ascending=False)
        if len(best_rate):
            r = best_rate.iloc[0]
            k3.metric("Best EPA per dropback", r["player"], f"{r['epa_db']:+.3f}")
    _legend(current=True)
    _table(c, ["rank", "face", "player", "honors", "team", "games", "n_pass", "epa_db", "above_avg",
               "mint", "wins", "mint_pg", "pace", "pace_rank"], {
        "rank": st.column_config.NumberColumn("Rank", width="small"),
        "face": FACE, "player": "QB", "honors": HONORS, "team": "Team", "games": "Games",
        "n_pass": st.column_config.NumberColumn("Dropbacks", format="%d"),
        "epa_db": st.column_config.NumberColumn("EPA/db vs avg", help=HELP_EPA, format="%+.3f"),
        "above_avg": _pts("Pts vs avg", HELP_AVG),
        "mint": _pts("MINT", HELP_MINT, c["mint"].max() if len(c) else 1),
        "wins": st.column_config.NumberColumn("Wins", format="%+.1f"),
        "mint_pg": st.column_config.NumberColumn("MINT / game", format="%+.1f"),
        "pace": st.column_config.NumberColumn("17-game pace", format="%+.0f"),
        "pace_rank": st.column_config.NumberColumn(
            "Pace rank", help=f"Where the 17-game pace would rank among all QB seasons "
                              f"{first}–{CUR - 1}.", format="#%d"),
    }, height=620)

with st.expander("What is MINT?"):
    st.markdown(f"""
**MINT (Marginal Impact Net of Teammates)** is our points-above-replacement stat,
like VORP in the NBA.

- **What it counts:** every dropback and carry, scored by expected points added (EPA)
  and blended with what the box score line usually earns.
- **Teammates and opponents:** a statistical model removes the share that belongs to
  the QB's receivers and adjusts for the defenses he faced, so he isn't credited for
  his receivers or an easy schedule.
- **Small samples:** a QB with few dropbacks is pulled toward what is typical, by as much
  as his sample size deserves.
- **Baseline:** each season is compared with that season's league average, then with a
  replacement-level QB (a typical backup).
- **Wins:** about {PPW:.0f} points equal one win.

**Pts vs avg** uses an average starter as the baseline instead of a backup. It measures
pure quality; MINT also rewards staying on the field.
""")
