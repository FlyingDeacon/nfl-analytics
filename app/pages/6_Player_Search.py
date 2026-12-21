import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import html

import streamlit as st
import pandas as pd

from utils.styles import (NFL_CSS, PLOTLY_LAYOUT, CARD_PALETTES,
                          DEFAULT_CARD_PALETTE)
from utils.data_loader import (load_weekly, load_teams, load_headshots, load_jerseys, get_logo,
                               get_base_dir, _file_mtime, _normalize_name)
from utils.nav import render_sidebar_nav
from utils.art import cartoon, cartoon_for
from utils.helmets import helmet_img
from utils.card_fronts import CARD_FRONT_CSS, card_front_html, has_front, static_url

st.set_page_config(page_title="Player Search · NFL", page_icon="🔍", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)

# ── Sidebar navigation ──────────────────────────────────────────────────────
render_sidebar_nav(current_page="6_Player_Search")

# ── Back button ─────────────────────────────────────────────────────────────
if st.button("← Back to Player Stats", key="back_btn", help="Return to Player Stats"):
    st.switch_page("pages/2_Player_Stats.py")

st.markdown("<style>div[data-testid='stButton']:has(button:contains('Back')) { max-width: 150px; }</style>", unsafe_allow_html=True)

# ── Load data ───────────────────────────────────────────────────────────────
weekly = load_weekly()
teams = load_teams()

if weekly.empty:
    st.warning("No weekly player data found. Run load_nfl_data.py first.")
    st.stop()

name_col_detect = next((c for c in ["player_display_name", "player_name", "name"] if c in weekly.columns), None)
pos_col = next((c for c in ["position", "pos"] if c in weekly.columns), None)
team_col = next((c for c in ["recent_team", "posteam", "team"] if c in weekly.columns), None)

if not name_col_detect:
    st.error("Player name column not found")
    st.stop()

if "ps_search_v" not in st.session_state:
    st.session_state["ps_search_v"] = 0
_v = st.session_state["ps_search_v"]
seasons = sorted(weekly["season"].dropna().unique().astype(int), reverse=True)

# ── Header with the card picker top right ────────────────────────────────────
# The lookup lives on the page, not in the sidebar, so it's the first thing a
# new visitor sees: a little cream "pull a card" ticket beside the title.
st.markdown("""
<style>
.st-key-ps_picker {
    background: var(--card-bg, #f8f0dc) var(--grain);
    border: 2px solid #2a2119;
    border-radius: 6px;
    box-shadow: 5px 5px 0 #2a2119;
    padding: 14px 16px 6px;
    position: relative;
    margin-top: 14px;
}
.st-key-ps_picker .pick-tab {
    position: absolute; top: -13px; left: 14px;
    background: #c8322b; color: #f8f0dc;
    border: 2px solid #2a2119; border-radius: 3px;
    font-family: 'Oswald', sans-serif; font-weight: 600;
    font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
    padding: 1px 10px;
}
.st-key-ps_picker [data-testid="stWidgetLabel"] p {
    font-family: 'Oswald', sans-serif; font-weight: 600;
    font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase;
}
@media (min-width: 769px) {
    .st-key-ps_picker [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 12px; }
    .st-key-ps_picker [data-testid="stColumn"]:first-child { flex: 0 0 30% !important; min-width: 0 !important; width: auto !important; }
    .st-key-ps_picker [data-testid="stColumn"]:last-child { flex: 1 1 auto !important; min-width: 0 !important; width: auto !important; }
}
/* Filters are on the page now, so the mobile drawer button has nothing to open */
#nfl-filter-btn { display: none !important; }
</style>
""", unsafe_allow_html=True)

head_col, pick_col = st.columns([1.35, 1], vertical_alignment="center", gap="large")
with head_col:
    st.markdown("""
<div class="nfl-page-header">
    <div class="icon">🃏</div>
    <div>
        <div class="title">Player Card</div>
        <div class="subtitle">Flip it over · career stat lines, ranks and the week-by-week log</div>
    </div>
</div>
""", unsafe_allow_html=True)

with pick_col:
    with st.container(key="ps_picker"):
        st.markdown('<div class="pick-tab">Pull a card</div>', unsafe_allow_html=True)
        c_season, c_player = st.columns([1, 2.4])
        with c_season:
            sel_season = st.selectbox("Season", seasons, key=f"ps_search_season_{_v}")
        season_data = weekly[weekly["season"] == sel_season].copy()
        season_players = sorted(season_data[name_col_detect].dropna().unique().tolist())
        # Open on the season's top fantasy scorer so the page never starts blank
        default_idx = None
        if "fantasy_points_ppr" in season_data.columns and season_players:
            top = (season_data.groupby(name_col_detect)["fantasy_points_ppr"].sum().idxmax())
            default_idx = season_players.index(top) if top in season_players else None
        with c_player:
            sel_player = st.selectbox(
                "Player",
                season_players,
                index=default_idx,
                placeholder="Type a name…",
                key=f"ps_search_player_{_v}",
                help="Start typing to search for a player",
            )

st.markdown('<div class="gold-rule"></div>', unsafe_allow_html=True)

if not sel_player:
    st.info("Pick a season and type a player's name in the box at the top right to pull their card.")
    st.stop()

# Get all rows for the selected player in this season
player_data_all = season_data[season_data[name_col_detect] == sel_player].copy()

if player_data_all.empty:
    st.error("No data found for this player")
    st.stop()

# Use the most recent record (typically has most complete info)
player_row = player_data_all.iloc[-1]

# ── Player Info ──────────────────────────────────────────────────────────────
player_name = player_row[name_col_detect]
player_team = player_row[team_col] if team_col else "—"
player_pos = player_row[pos_col] if pos_col else "—"
# Current-season picture first so a player who changed teams is shown in the
# uniform he plays in now; the weekly row is the fallback for anyone off a roster.
player_pic = load_headshots(
    mtime=_file_mtime(get_base_dir() / "data" / "raw" / "headshots.csv")
).get(_normalize_name(player_name), "")
if not player_pic and "headshot_url" in player_row.index:
    player_pic = player_row.get("headshot_url", "")

# Get team logo
team_logo_url = get_logo(player_team, teams)

# ── Card back ────────────────────────────────────────────────────────────────
# Laid out like the back of a 1970s Topps card: salmon board printed in one
# dark ink, the name in script, a bio box, the year-by-year stat lines with a
# totals row, and a "did you know" panel where the cartoon used to go.

# Calculate fantasy position rank before rendering
pos_players = season_data[season_data[pos_col] == player_pos].copy() if pos_col else pd.DataFrame()
fantasy_rank = "—"
rank_no = "—"

if not pos_players.empty and "fantasy_points_ppr" in player_data_all.columns:
    player_totals = pos_players.groupby(name_col_detect)["fantasy_points_ppr"].sum().sort_values(ascending=False)
    if player_name in player_totals.index:
        rank_no = list(player_totals.index).index(player_name) + 1
        fantasy_rank = f"{rank_no} of {len(player_totals)}"

# The "No." on the card is the player's jersey number on this year's roster
_jerseys = load_jerseys(mtime=_file_mtime(get_base_dir() / "data" / "raw" / "headshots.csv"))
jersey_no = _jerseys.get(player_row.get("player_id"), _jerseys.get(_normalize_name(player_name), "—"))

# Career lines: every season on file for this player, regular season only.
if "player_id" in weekly.columns and pd.notna(player_row.get("player_id")):
    career = weekly[weekly["player_id"] == player_row["player_id"]].copy()
else:
    career = weekly[weekly[name_col_detect] == player_name].copy()
if "season_type" in career.columns:
    career = career[career["season_type"] == "REG"]


def _sum(df, col):
    return float(df[col].fillna(0).sum()) if col in df.columns else 0.0


def _line(df):
    """One stat line (a season, or the career) from weekly rows."""
    att, cmp_ = _sum(df, "attempts"), _sum(df, "completions")
    car, rec = _sum(df, "carries"), _sum(df, "receptions")
    rush_y, rec_y = _sum(df, "rushing_yards"), _sum(df, "receiving_yards")
    return {
        "G": len(df),
        "CMP": cmp_, "ATT": att,
        "PCT": f"{100 * cmp_ / att:.1f}" if att else "—",
        "PASS YDS": _sum(df, "passing_yards"), "PASS TD": _sum(df, "passing_tds"),
        "INT": _sum(df, "interceptions"),
        "CAR": car, "RUSH YDS": rush_y,
        "RUSH AVG": f"{rush_y / car:.1f}" if car else "—",
        "RUSH TD": _sum(df, "rushing_tds"),
        "REC": rec, "TGT": _sum(df, "targets"), "REC YDS": rec_y,
        "REC AVG": f"{rec_y / rec:.1f}" if rec else "—",
        "REC TD": _sum(df, "receiving_tds"),
        "FPTS": _sum(df, "fantasy_points_ppr"),
    }


STAT_COLS = {
    "QB": ["G", "CMP", "ATT", "PCT", "PASS YDS", "PASS TD", "INT", "RUSH YDS", "FPTS"],
    "RB": ["G", "CAR", "RUSH YDS", "RUSH AVG", "RUSH TD", "REC", "REC YDS", "REC TD", "FPTS"],
}
cols = STAT_COLS.get(str(player_pos), ["G", "REC", "TGT", "REC YDS", "REC AVG", "REC TD", "RUSH YDS", "FPTS"])


def _fmt(v):
    if isinstance(v, str):
        return v
    return f"{v:,.1f}" if v != int(v) else f"{int(v):,}"


stat_rows = []
for season, grp in career.groupby("season"):
    team = grp[team_col].dropna().iloc[-1] if team_col and grp[team_col].notna().any() else "—"
    stat_rows.append((str(int(season)), str(team), _line(grp)))

head_html = "".join(f"<th>{c.replace(' ', '<br>')}</th>" for c in ["YEAR", "TEAM"] + cols)
body_html = "".join(
    f"<tr><td>{yr}</td><td>{tm}</td>" + "".join(f"<td>{_fmt(line[c])}</td>" for c in cols) + "</tr>"
    for yr, tm, line in stat_rows
)
n_seasons = len(stat_rows)
if n_seasons > 1:
    total = _line(career)
    body_html += (f'<tr class="tot"><td colspan="2">{n_seasons} YRS</td>'
                  + "".join(f"<td>{_fmt(total[c])}</td>" for c in cols) + "</tr>")

# "Did you know?" — the best single game of the selected season
fact = "Stats are regular season only and come from nflverse play-by-play."
if ("fantasy_points_ppr" in player_data_all.columns
        and player_data_all["fantasy_points_ppr"].fillna(0).max() > 0):
    best = player_data_all.loc[player_data_all["fantasy_points_ppr"].idxmax()]
    opp = best.get("opponent_team", "")
    wk = best.get("week", "")
    first = html.escape(str(player_name).split(" ")[0])
    fact = (f"{first}'s best day of {sel_season} came in Week {int(wk)}"
            f"{f' against {html.escape(str(opp))}' if opp and pd.notna(opp) else ''}: "
            f"<b>{best['fantasy_points_ppr']:.1f}</b> PPR fantasy points.")

team_full = player_team
if "team_name" in teams.columns:
    abbr_c = "team_abbr" if "team_abbr" in teams.columns else "team"
    m = teams[teams[abbr_c] == player_team]
    if not m.empty and pd.notna(m.iloc[0]["team_name"]):
        team_full = m.iloc[0]["team_name"]

season_line = _line(player_data_all[player_data_all["season_type"] == "REG"]
                    if "season_type" in player_data_all.columns else player_data_all)

if player_pic and pd.notna(player_pic):
    photo_html = f'<img src="{html.escape(str(player_pic))}" alt="">'
else:
    photo_html = '<div class="cb-nophoto">NO<br>PHOTO</div>'
logo_html = f'<div class="cb-logo">{helmet_img(player_team, size=116)}</div>'

st.markdown("""
<style>
.cb {
    --cb-stock: #eeb487;
    --cb-ink:   #4a1d12;
    --cb-light: #f6cfa9;
    max-width: 900px;
    margin: 0.4rem auto 2.2rem;
    background: var(--cb-stock);
    background-image: var(--grain);
    border: 3px solid var(--ink);
    border-radius: 12px;
    padding: 18px;
    box-shadow: 8px 8px 0 var(--ink);
    color: var(--cb-ink);
    font-family: var(--font-label);
}
.cb-frame {
    border: 2.5px solid var(--cb-ink);
    border-radius: 5px;
    padding: clamp(12px, 2.4vw, 22px);
}
.cb-head {
    display: grid; grid-template-columns: auto 1fr auto;
    gap: 16px; align-items: center;
    border-bottom: 3px solid var(--cb-ink);
    padding-bottom: 12px; margin-bottom: 14px;
}
.cb-no {
    width: 66px; height: 66px; border-radius: 50%;
    background: var(--cb-ink); color: var(--cb-stock);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    line-height: 1; border: 3px solid var(--cb-light);
    outline: 2.5px solid var(--cb-ink);
}
.cb-no small { font-size: 0.6rem; letter-spacing: 0.15em; font-weight: 600; }
.cb-no b { font-family: var(--font-display); font-weight: 400; font-size: 1.55rem; }
.cb-name {
    font-family: var(--font-script);
    font-size: clamp(2.3rem, 6vw, 3.8rem);
    line-height: 1; color: var(--cb-ink);
    transform: rotate(-2.5deg);
    transform-origin: left bottom;
    padding-bottom: 4px;
    text-shadow: 2px 2px 0 var(--cb-light);
}
.cb-team {
    margin-top: 12px;
    font-size: 0.95rem; font-weight: 600;
    letter-spacing: 0.14em; text-transform: uppercase;
}
.cb-team .pos {
    display: inline-block; background: var(--cb-ink); color: var(--cb-stock);
    padding: 1px 9px; margin-right: 8px; border-radius: 2px;
}
.cb-logo { filter: drop-shadow(3px 3px 0 rgba(74,29,18,0.4)); }
.cb-logo img { display: block; }

.cb-body {
    display: grid; grid-template-columns: 170px 1fr;
    gap: 16px; margin-bottom: 16px;
}
.cb-photo {
    border: 3px solid var(--cb-ink);
    background: var(--halftone) 0 0 / 6px 6px, var(--cb-light);
    aspect-ratio: 4 / 5; overflow: hidden;
    display: flex; align-items: flex-end; justify-content: center;
}
.cb-photo img { width: 125%; max-width: none; display: block;
    filter: sepia(0.35) contrast(1.05) saturate(0.85); }
.cb-nophoto { margin: auto; font-family: var(--font-display); text-align: center; opacity: 0.6; }
.cb-bio {
    border: 2.5px solid var(--cb-ink);
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    align-content: stretch;
}
.cb-bio div {
    padding: 8px 12px;
    border-right: 1.5px solid var(--cb-ink);
    border-bottom: 1.5px solid var(--cb-ink);
}
.cb-bio div:nth-child(3n) { border-right: none; }
.cb-bio div:nth-last-child(-n+3) { border-bottom: none; }
.cb-bio small {
    display: block; font-size: 0.68rem; font-weight: 600;
    letter-spacing: 0.14em; text-transform: uppercase; opacity: 0.85;
}
.cb-bio b {
    display: block; margin-top: 3px;
    font-family: var(--font-display); font-weight: 400;
    font-size: clamp(1.1rem, 2.2vw, 1.5rem); letter-spacing: 0.01em;
}

.cb-statwrap { overflow-x: auto; border: 2.5px solid var(--cb-ink); margin-bottom: 16px; }
table.cb-stats {
    width: 100%; border-collapse: collapse !important; border: none !important;
    border-radius: 0 !important; background: transparent !important;
    font-family: var(--font-label); font-variant-numeric: tabular-nums;
    color: var(--cb-ink);
}
table.cb-stats th {
    background: var(--cb-ink) !important; color: var(--cb-stock) !important;
    font-size: 0.7rem !important; letter-spacing: 0.1em; font-weight: 600;
    padding: 6px 8px; text-align: right; line-height: 1.1; vertical-align: bottom;
    border: none !important;
}
table.cb-stats td {
    padding: 5px 8px; text-align: right; font-size: 0.95rem; font-weight: 500;
    border: none !important; border-bottom: 1px dotted rgba(74,29,18,0.5) !important;
}
table.cb-stats th:nth-child(-n+2), table.cb-stats td:nth-child(-n+2) { text-align: left; }
table.cb-stats tr:nth-child(even) td { background: rgba(246,207,169,0.55); }
table.cb-stats tr.tot td {
    font-weight: 700; border-top: 2.5px solid var(--cb-ink) !important;
    border-bottom: none !important; background: var(--cb-light);
    letter-spacing: 0.04em;
}

.cb-foot { display: grid; grid-template-columns: 1fr auto; gap: 16px; align-items: end; }
.cb-fact {
    display: flex; gap: 14px; align-items: center;
    background: var(--cb-light);
    border: 2.5px solid var(--cb-ink);
    border-radius: 6px;
    padding: 10px 14px;
    font-family: var(--font); font-size: 0.95rem; line-height: 1.45;
    color: var(--cb-ink);
}
.cb-fact .toon {
    flex: none; width: 130px;
    display: flex; align-items: center; justify-content: center;
}
.cb-fact .toon img { display: block; width: 100%; height: auto; max-height: 150px; object-fit: contain; }
.cb-fact .q {
    flex: none; width: 46px; height: 46px; border-radius: 50%;
    background: var(--cb-ink); color: var(--cb-light);
    display: flex; align-items: center; justify-content: center;
    font-family: var(--font-display); font-size: 1.5rem;
    transform: rotate(-8deg);
}
.cb-fact .k {
    display: block; font-family: var(--font-label); font-weight: 700;
    font-size: 0.72rem; letter-spacing: 0.16em; text-transform: uppercase;
}
.cb-print {
    font-size: 0.6rem; letter-spacing: 0.12em; text-transform: uppercase;
    text-align: right; line-height: 1.5; opacity: 0.85;
}
@media (max-width: 680px) {
    .cb { padding: 10px; }
    .cb-head { grid-template-columns: auto 1fr auto; gap: 10px; }
    .cb-logo img { width: 76px; height: auto; }
    .cb-fact .toon { width: 92px; }
    .cb-body { grid-template-columns: 1fr; }
    .cb-photo { max-width: 170px; margin: 0 auto; }
    .cb-bio { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .cb-bio div:nth-child(3n) { border-right: 1.5px solid var(--cb-ink); }
    .cb-bio div:nth-child(2n) { border-right: none; }
    .cb-bio div:nth-last-child(-n+3) { border-bottom: 1.5px solid var(--cb-ink); }
    .cb-bio div:nth-last-child(-n+2) { border-bottom: none; }
    .cb-foot { grid-template-columns: 1fr; }
    .cb-print { text-align: left; }
}
</style>
""", unsafe_allow_html=True)

bio = [
    ("Season", sel_season), ("Team", player_team), ("Position", player_pos),
    ("Games", season_line["G"]), ("PPR Points", _fmt(round(season_line["FPTS"], 1))),
    ("Pos. Rank", fantasy_rank),
]
bio_html = "".join(f"<div><small>{k}</small><b>{html.escape(str(v))}</b></div>" for k, v in bio)

# The cartoon panel: a hand-drawn picture to suit the player's position
toon_html = cartoon(cartoon_for(player_pos, f"{player_name} {sel_season}"), 130)

card_back = f"""
<div class="cb"><div class="cb-frame">
<div class="cb-head">
<div class="cb-no"><small>NO.</small><b>{jersey_no}</b></div>
<div>
<div class="cb-name">{html.escape(str(player_name))}</div>
<div class="cb-team"><span class="pos">{html.escape(str(player_pos))}</span>{html.escape(str(team_full))}</div>
</div>
{logo_html}
</div>
<div class="cb-body">
<div class="cb-photo">{photo_html}</div>
<div class="cb-bio">{bio_html}</div>
</div>
<div class="cb-statwrap"><table class="cb-stats"><thead><tr>{head_html}</tr></thead><tbody>{body_html}</tbody></table></div>
<div class="cb-foot">
<div class="cb-fact"><div class="toon">{toon_html}</div><div><span class="k">★ Did you know? ★</span>{fact}</div></div>
<div class="cb-print">Regular season · PPR scoring<br>© 2026 NFL Analytics · Printed in U.S.A.</div>
</div>
</div></div>
"""
# ── Team colours ─────────────────────────────────────────────────────────────
# Reprint the back in the player's team palette (dusty 80s stock and ink)
_stock, _ink, _light, _accent = CARD_PALETTES.get(str(player_team), DEFAULT_CARD_PALETTE)
st.markdown(f"""<style>
.cb {{ --cb-stock: {_stock}; --cb-ink: {_ink}; --cb-light: {_light}; --cb-accent: {_accent}; }}
.cb-no {{ border-color: var(--cb-accent); }}
.cb-stats thead th {{ border-bottom: 3px solid var(--cb-accent) !important; }}
.cb-name {{ text-shadow: 3px 3px 0 var(--cb-light), 5px 5px 0 var(--cb-accent); }}
</style>""", unsafe_allow_html=True)

# ── Card front ───────────────────────────────────────────────────────────────
# Every card flips: the front is the team's 80s frame over an action photo.
# Photos: 4:5 portrait, ideally 1200 x 1500 px, in app/static/photos/ (see
# PHOTO_SPEC in utils/card_frames.py). Free-licensed Commons photos for the top
# players come from scripts/fetch_card_photos.py, listed with their credits in
# photos/credits.csv; a photo added by hand below wins. No photo: a placeholder.
CARD_PHOTOS = {
    "Bryce Young": dict(rel="photos/bryce_young.jpg", pos="center center"),
    # Hand-picked via Google Images; originals in the "NFL Analytics Card Photos" Drive folder
    "Tetairoa McMillan": dict(rel="photos/tetairoa_mcmillan.jpg", pos="center top"),
    "Jalen Coker": dict(rel="photos/jalen_coker.jpg", pos="center top"),
    "Brycen Tremayne": dict(rel="photos/brycen_tremayne.jpg", pos="center top"),
    "Chuba Hubbard": dict(rel="photos/chuba_hubbard.jpg", pos="center top"),
    "Jahmyr Gibbs": dict(rel="photos/jahmyr_gibbs.jpg", pos="center top"),
    "Sam LaPorta": dict(rel="photos/sam_laporta.jpg", pos="center top"),
    "Amon-Ra St. Brown": dict(rel="photos/amon_ra_st_brown.jpg", pos="center top"),
    "Jameson Williams": dict(rel="photos/jameson_williams.jpg", pos="center top"),
    "Isaac TeSlaa": dict(rel="photos/isaac_teslaa.jpg", pos="center top"),
    "Michael Penix Jr.": dict(rel="photos/michael_penix_jr.jpg", pos="center top"),
    "Bijan Robinson": dict(rel="photos/bijan_robinson.jpg", pos="center top"),
    "Kyle Pitts": dict(rel="photos/kyle_pitts.jpg", pos="center top"),
    "Drake London": dict(rel="photos/drake_london.jpg", pos="center top"),
    "Jahan Dotson": dict(rel="photos/jahan_dotson.jpg", pos="center top"),
    "Zachariah Branch": dict(rel="photos/zachariah_branch.jpg", pos="center top"),
    "Tyler Shough": dict(rel="photos/tyler_shough.jpg", pos="center top"),
    "Alvin Kamara": dict(rel="photos/alvin_kamara.jpg", pos="center top"),
    "Juwan Johnson": dict(rel="photos/juwan_johnson.jpg", pos="center top"),
    "Chris Olave": dict(rel="photos/chris_olave.jpg", pos="center top"),
    "Devaughn Vele": dict(rel="photos/devaughn_vele.jpg", pos="center top"),
    "Jordyn Tyson": dict(rel="photos/jordyn_tyson.jpg", pos="center top"),
    "Baker Mayfield": dict(rel="photos/baker_mayfield.jpg", pos="center top"),
    "Bucky Irving": dict(rel="photos/bucky_irving.jpg", pos="center top"),
    "Cade Otton": dict(rel="photos/cade_otton.jpg", pos="center top"),
    "Emeka Egbuka": dict(rel="photos/emeka_egbuka.jpg", pos="center top"),
    "Ted Hurst III": dict(rel="photos/ted_hurst_iii.jpg", pos="center top"),
    "Chris Godwin Jr.": dict(rel="photos/chris_godwin_jr.jpg", pos="center top"),
    "Dak Prescott": dict(rel="photos/dak_prescott.jpg", pos="center top"),
    "Javonte Williams": dict(rel="photos/javonte_williams.jpg", pos="center top"),
    "Jake Ferguson": dict(rel="photos/jake_ferguson.jpg", pos="center top"),
    "CeeDee Lamb": dict(rel="photos/ceedee_lamb.jpg", pos="center top"),
    "George Pickens": dict(rel="photos/george_pickens.jpg", pos="center top"),
    "Ryan Flournoy": dict(rel="photos/ryan_flournoy.jpg", pos="center top"),
    "J.J. McCarthy": dict(rel="photos/jj_mccarthy.jpg", pos="center top"),
    "Cam Skattebo": dict(rel="photos/cam_skattebo.jpg", pos="center top"),
    "Isaiah Likely": dict(rel="photos/isaiah_likely.jpg", pos="center top"),
    "Malik Nabers": dict(rel="photos/malik_nabers.jpg", pos="center top"),
    "Malachi Fields": dict(rel="photos/malachi_fields.jpg", pos="center top"),
    "Darnell Mooney": dict(rel="photos/darnell_mooney.jpg", pos="center top"),
    "Joe Milton III": dict(rel="photos/joe_milton_iii.jpg", pos="center top"),
    "Saquon Barkley": dict(rel="photos/saquon_barkley.jpg", pos="center top"),
    "DeVonta Smith": dict(rel="photos/devonta_smith.jpg", pos="center top"),
    "Makai Lemon": dict(rel="photos/makai_lemon.jpg", pos="center top"),
    "Darius Cooper": dict(rel="photos/darius_cooper.jpg", pos="center top"),
    "Jayden Daniels": dict(rel="photos/jayden_daniels.jpg", pos="center top"),
    "Jacory Croskey-Merritt": dict(rel="photos/jacory_croskey-merritt.jpg", pos="center top"),
    "Chig Okonkwo": dict(rel="photos/chig_okonkwo.jpg", pos="center top"),
    "Stefon Diggs": dict(rel="photos/stefon_diggs.jpg", pos="center top"),
    "Antonio Williams": dict(rel="photos/antonio_williams.jpg", pos="center top"),
    "Treylon Burks": dict(rel="photos/treylon_burks.jpg", pos="center top"),
}
_credits_csv = get_base_dir() / "app" / "static" / "photos" / "credits.csv"
_credit = None
if _credits_csv.exists():
    _cr = pd.read_csv(_credits_csv).fillna("")
    _cr = _cr[_cr["player"] == str(player_name)]
    if not _cr.empty:
        _credit = _cr.iloc[0]
_photo = CARD_PHOTOS.get(str(player_name)) or (
    dict(rel=_credit["rel"], pos="center top") if _credit is not None else None)
if str(player_name) in CARD_PHOTOS:
    _credit = None
if has_front(player_team):
    front_html = card_front_html(
        player_team, player_name, player_pos,
        photo=static_url(_photo["rel"]) if _photo else "",
        photo_pos=_photo["pos"] if _photo else "center 20%",
    )
    st.markdown(CARD_FRONT_CSS, unsafe_allow_html=True)
    st.markdown("""<style>
.flip-hint { text-align: center; font-family: var(--font-label); font-weight: 600;
    font-size: 0.78rem; letter-spacing: 0.16em; text-transform: uppercase; margin: 0.2rem 0 -0.1rem; }
.flip-hint span { background: var(--accent, #c8322b); color: #f8f0dc; border: 2px solid #2a2119;
    border-radius: 3px; padding: 2px 10px; box-shadow: 2px 2px 0 #2a2119; }
label.flipcard { display: block; cursor: pointer; perspective: 2200px; }
label.flipcard > input { position: absolute; opacity: 0; pointer-events: none; }
/* minmax(0, 1fr): without it the cell grows to the wide stat table and the
   card runs off a phone screen; the table scrolls inside the card instead */
.flip-inner { display: grid; grid-template-columns: minmax(0, 1fr);
    -webkit-transform-style: preserve-3d; transform-style: preserve-3d;
    transition: transform 0.9s cubic-bezier(.3,.1,.2,1); }
.flip-face { grid-area: 1 / 1; min-width: 0; backface-visibility: hidden; -webkit-backface-visibility: hidden;
    transform: rotateY(0deg) translateZ(1px); }
.flip-face.front { transform: rotateY(180deg) translateZ(1px); }
label.flipcard > input:checked + .flip-inner { transform: rotateY(180deg); }
/* Phone browsers (Safari above all) don't always honor backface-visibility: a
   scrolling stat table or a transformed child on a face gets painted through it,
   so both sides show. Backstop: each face hides itself at the flip's midpoint,
   when the card is edge-on, so only one side is ever drawn. The 0.27s delay is
   where the eased 0.9s turn passes 90 degrees. */
.flip-face { transition: visibility 0s linear 0.27s; }
.flip-face.front, label.flipcard > input:checked + .flip-inner > .flip-face.back { visibility: hidden; }
label.flipcard > input:checked + .flip-inner > .flip-face.front { visibility: visible; }
/* A tap leaves :hover stuck on touch screens; only nudge the card for a mouse */
@media (hover: hover) {
    label.flipcard:hover .cb, label.flipcard:hover .cfx { translate: -2px -2px; }
}
@media (max-width: 680px) { .cfx { box-shadow: 5px 5px 0 var(--ink); } }
</style>""", unsafe_allow_html=True)
    st.markdown(
        '<div class="flip-hint"><span>&#8635; Tap the card to flip it</span></div>'
        '<label class="flipcard"><input type="checkbox" aria-label="Flip the card">'
        '<div class="flip-inner">'
        f'<div class="flip-face back">{card_back.strip()}</div>'
        f'<div class="flip-face front">{front_html}</div>'
        '</div></label>', unsafe_allow_html=True)
    if _credit is not None:
        # Commons licenses ask for the author and license to be shown
        _by = html.escape(str(_credit["author"])[:80] or "Wikimedia Commons")
        st.markdown(
            f'<div style="text-align:center;font-size:0.72rem;opacity:0.75;margin-top:6px;">'
            f'Front photo: <a href="{html.escape(_credit["source"])}" target="_blank">{_by}</a>'
            f' · {html.escape(str(_credit["license"]))} · via Wikimedia Commons</div>',
            unsafe_allow_html=True)
else:
    st.markdown(card_back, unsafe_allow_html=True)

# ── Player Rankings ──────────────────────────────────────────────────────────
st.markdown("### Player Rankings (vs. Position Group)")

# Calculate rankings by position
rankings_data = []

if player_pos and pos_col:
    pos_players = season_data[season_data[pos_col] == player_pos].copy()
    
    # Create ranking metrics
    ranking_metrics = [
        ("passing_yards", "Passing Yards"),
        ("rushing_yards", "Rushing Yards"),
        ("receiving_yards", "Receiving Yards"),
        ("receptions", "Receptions"),
        ("passing_tds", "Passing TDs"),
        ("rushing_tds", "Rushing TDs"),
        ("receiving_tds", "Receiving TDs"),
    ]
    
    rank_cols = []
    for col_name, label in ranking_metrics:
        if col_name in pos_players.columns:
            # Sum by player
            player_totals = pos_players.groupby(name_col_detect)[col_name].sum().sort_values(ascending=False)
            
            # Find player's rank
            if player_name in player_totals.index:
                rank = list(player_totals.index).index(player_name) + 1
                total_at_pos = len(player_totals)
                player_val = int(player_totals[player_name])
                rank_cols.append({
                    "Metric": label,
                    "Value": f"{player_val:,}",
                    "Rank": f"{rank} of {total_at_pos}",
                })
    
    if rank_cols:
        rank_df = pd.DataFrame(rank_cols)
        st.dataframe(rank_df, use_container_width=True, hide_index=True)
    else:
        st.info("No ranking data available for this position")
else:
    st.info("Position information not available for rankings")

st.markdown("<br>", unsafe_allow_html=True)

# ── Weekly Breakdown ─────────────────────────────────────────────────────────
st.markdown("### Weekly Breakdown")

# Show week-by-week stats
week_col = next((c for c in ["week", "wk"] if c in player_data_all.columns), None)

if week_col:
    display_cols = [week_col]
    
    # Add available stat columns
    available_stats = [
        "passing_yards", "passing_tds", "interceptions",
        "rushing_yards", "rushing_tds",
        "receiving_yards", "receiving_tds", "receptions", "targets"
    ]
    
    for col in available_stats:
        if col in player_data_all.columns:
            display_cols.append(col)
    
    week_data = player_data_all[display_cols].copy()
    week_data = week_data.rename(columns={
        week_col: "Week",
        "passing_yards": "Pass Yds",
        "passing_tds": "Pass TDs",
        "interceptions": "INTs",
        "rushing_yards": "Rush Yds",
        "rushing_tds": "Rush TDs",
        "receiving_yards": "Rec Yds",
        "receiving_tds": "Rec TDs",
        "receptions": "Receptions",
        "targets": "Targets",
    })
    
    # Fill NaN with 0 for display
    week_data = week_data.fillna(0)
    
    st.dataframe(week_data, use_container_width=True, hide_index=True)
else:
    st.info("Week information not available")
