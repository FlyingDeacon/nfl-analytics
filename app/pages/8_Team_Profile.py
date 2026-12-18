import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from utils.styles import NFL_CSS, TEAM_COLORS, PLOTLY_LAYOUT
from utils.data_loader import (
    load_ratings, load_teams, load_schedules, load_weekly,
    get_logo, add_ranks, load_depth_charts, load_divisions,
    get_base_dir, _file_mtime,
)
from utils.nav import render_sidebar_nav
from utils.card_frames import COLORS
from utils.helmets import helmet_img
import html as _html

st.set_page_config(page_title="Team Profile · NFL", page_icon="🏟️", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)
render_sidebar_nav(current_page="8_Team_Profile")

# ── Back button ──────────────────────────────────────────────────────────────
if st.button("← Back to Team Ratings", key="back_to_ratings"):
    st.switch_page("pages/1_Team_Ratings.py")

# ── Load data (pass mtime so cache auto-invalidates when files change) ────────
_base = get_base_dir()
ratings      = load_ratings(mtime=_file_mtime(_base / "data/processed/team_ratings.csv"))
teams_df     = load_teams(mtime=_file_mtime(_base / "data/raw/teams.csv"))
schedules    = load_schedules(mtime=_file_mtime(_base / "data/raw/schedules.csv"))
weekly       = load_weekly(mtime=_file_mtime(_base / "data/raw/weekly.csv"))
depth_charts = load_depth_charts(mtime=_file_mtime(_base / "data/raw/depth_charts.csv"))
divisions_df = load_divisions(mtime=_file_mtime(_base / "data/raw/nfl_divisions.csv"))

# ── Season and team selection ─────────────────────────────────────────────
abbr_col = "team_abbr" if "team_abbr" in teams_df.columns else "team"

# Available years = anything with ratings OR a schedule (so next season shows up
# automatically as soon as its schedule/ratings land, with no code change needed).
rating_seasons   = set(ratings["season"].dropna().unique().astype(int).tolist())
schedule_seasons = set(schedules["season"].dropna().unique().astype(int).tolist())
seasons = sorted(rating_seasons | schedule_seasons, reverse=True)

# Opens on the newest season (2026); a season picked here is kept for the visit
default_season = st.session_state.get("profile_season", seasons[0])
if default_season not in seasons:
    default_season = seasons[0]
sel_season = default_season
st.session_state["profile_season"] = sel_season

team_list = sorted(teams_df[abbr_col].dropna().unique().tolist())

# Use pre-selection passed from Team Ratings (via session_state)
default_team = st.session_state.get("profile_team", team_list[0] if team_list else "")
if default_team not in team_list:
    default_team = team_list[0] if team_list else ""
sel_team = default_team
st.session_state["profile_team"] = sel_team

# ── Team + season selectors ───────────────────────────────────────────────────
sel_col, season_col, _ = st.columns([1, 1, 1.5])
with sel_col:
    page_sel_team = st.selectbox(
        "Select Team",
        team_list,
        index=team_list.index(sel_team) if sel_team in team_list else 0,
        key="tp_team_selector",
        label_visibility="collapsed",
    )
with season_col:
    page_sel_season = st.selectbox(
        "Select Season",
        seasons,
        index=seasons.index(sel_season),
        key="tp_season_selector",
        label_visibility="collapsed",
    )

if page_sel_team != sel_team or page_sel_season != sel_season:
    sel_team = page_sel_team
    sel_season = page_sel_season
    st.session_state["profile_team"]   = sel_team
    st.session_state["profile_season"] = sel_season
    st.rerun()

if sel_season not in rating_seasons:
    st.info(
        f"📡 The {sel_season} season hasn't started — stats below show as 0. "
        "This page connects to live data automatically once game results "
        "start landing in `team_ratings.csv`."
    )

# ── Team metadata ────────────────────────────────────────────────────────────
team_row  = teams_df[teams_df[abbr_col] == sel_team]
team_name = team_row.iloc[0]["team_name"]      if not team_row.empty else sel_team
team_div  = team_row.iloc[0]["team_division"]  if not team_row.empty else ""
logo_url  = get_logo(sel_team, teams_df)
team_color = TEAM_COLORS.get(sel_team, "#4f46e5")


# ── Team theme ───────────────────────────────────────────────────────────────
# Everything below the pickers is printed in the club's own colors: the
# primary as the board, the secondary/trim as the accent, and whichever of
# them reads best on the primary for lettering.
def _lum(hex_c):
    h = hex_c.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _contrast(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


T_PRI, T_SEC, T_TRIM = COLORS.get(sel_team, (team_color, "#2a2119", "#ffffff"))
# Accent: the club's secondary color, else its trim, if it shows on the primary.
# A near-black secondary only reads as an accent on a light primary (Bengals);
# on a darker one the trim (Jaguars gold, Panthers silver) carries the colors.
_acc_order = (T_TRIM, T_SEC) if _lum(T_SEC) < 0.02 and _lum(T_PRI) < 0.25 else (T_SEC, T_TRIM)
T_ACC = next((c for c in _acc_order if _contrast(c, T_PRI) >= 1.8), "#ffffff")
# Lettering on the primary board: white unless the accent reads better
T_ON = T_ACC if _contrast(T_ACC, T_PRI) > _contrast("#ffffff", T_PRI) + 1.5 else "#ffffff"
# Ink for numbers on the cream page: the primary if it is dark enough, else ink
T_INK = next((c for c in (T_PRI, T_SEC) if _contrast(c, "#f3ead2") >= 3.0), "#2a2119")

st.markdown(f"""<style>
.tp {{ --tp-pri:{T_PRI}; --tp-acc:{T_ACC}; --tp-on:{T_ON}; --tp-ink:{T_INK}; }}
.tp-hero {{ position:relative; overflow:hidden; display:flex; align-items:center; gap:22px;
  background:var(--tp-pri); color:var(--tp-on); border:3px solid var(--ink); border-radius:6px;
  box-shadow:6px 6px 0 var(--ink); padding:18px 24px; margin:6px 0 22px; }}
.tp-hero::before {{ content:""; position:absolute; inset:0; pointer-events:none;
  background:repeating-linear-gradient(-45deg, transparent 0 22px, rgba(255,255,255,0.05) 22px 44px); }}
.tp-hero::after {{ content:""; position:absolute; left:0; right:0; bottom:0; height:10px;
  background:linear-gradient(var(--tp-acc) 0 4px, transparent 4px 6px, var(--tp-acc) 6px); }}
.tp-hero .helmet {{ width:112px !important; height:auto; position:relative; flex:none;
  filter:drop-shadow(3px 3px 0 rgba(0,0,0,0.35)); }}
.tp-hero .logo {{ width:64px; height:64px; object-fit:contain; position:relative; flex:none; margin-left:auto;
  background:rgba(255,255,255,0.92); border-radius:50%; padding:8px; border:3px solid var(--tp-acc); }}
.tp-hero .txt {{ position:relative; min-width:0; }}
.tp-hero .kick {{ font-family:var(--font-label); font-weight:600; letter-spacing:0.22em;
  text-transform:uppercase; font-size:0.78rem; color:var(--tp-acc); }}
.tp-hero .nm {{ font-family:var(--font-display); font-size:clamp(1.7rem,4.2vw,2.9rem); line-height:1.02;
  color:var(--tp-on); text-shadow:3px 3px 0 rgba(0,0,0,0.35); margin:2px 0 4px; }}
.tp-hero .sub {{ font-family:var(--font-label); letter-spacing:0.08em; text-transform:uppercase;
  font-size:0.86rem; opacity:0.92; }}
.tp-sec {{ display:flex; align-items:center; gap:10px; margin:26px 0 12px; }}
.tp-sec span {{ background:var(--tp-pri); color:var(--tp-on); font-family:var(--font-display);
  font-size:1.15rem; padding:6px 16px 5px; border:2.5px solid var(--ink); border-radius:3px;
  box-shadow:3px 3px 0 var(--ink); letter-spacing:0.02em; }}
.tp-sec::after {{ content:""; flex:1; height:6px; border-top:2px solid var(--tp-pri);
  border-bottom:2px solid var(--tp-acc); }}
.tp-sub {{ font-family:var(--font-label); font-weight:700; letter-spacing:0.14em; text-transform:uppercase;
  font-size:0.85rem; color:var(--tp-ink); border-left:6px solid var(--tp-acc); padding-left:8px; margin:14px 0 6px; }}
.tp-grid {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:16px; }}
.tp-stat {{ background:var(--stock, #fbf4e2); border:2.5px solid var(--ink); border-radius:5px;
  box-shadow:4px 4px 0 var(--ink); overflow:hidden; text-align:center; }}
.tp-stat .hd {{ background:var(--tp-pri); color:var(--tp-on); font-family:var(--font-label); font-weight:600;
  letter-spacing:0.16em; text-transform:uppercase; font-size:0.78rem; padding:7px 8px;
  border-bottom:4px solid var(--tp-acc); }}
.tp-stat .v {{ font-family:var(--font-display); font-size:2.3rem; color:var(--tp-ink); padding:12px 6px 2px; line-height:1.1; }}
.tp-stat .s {{ font-family:var(--font-label); letter-spacing:0.08em; text-transform:uppercase;
  font-size:0.8rem; color:#5b4a3a; padding:0 8px 12px; }}
.tp-tbl-wrap {{ overflow-x:auto; border:2.5px solid var(--ink); border-radius:4px; box-shadow:4px 4px 0 var(--ink);
  margin-bottom:14px; background:var(--stock, #fbf4e2); }}
table.tp-tbl {{ width:100%; border-collapse:collapse !important; border:none !important; margin:0 !important;
  font-family:var(--font-label); font-variant-numeric:tabular-nums; color:var(--ink); font-size:0.95rem; }}
table.tp-tbl th {{ background:var(--tp-pri) !important; color:var(--tp-on) !important; font-weight:600;
  letter-spacing:0.12em; text-transform:uppercase; font-size:0.74rem; padding:9px 10px; text-align:center;
  border:none !important; border-bottom:4px solid var(--tp-acc) !important; white-space:nowrap; }}
table.tp-tbl td {{ padding:8px 10px; text-align:center; border:none !important;
  border-bottom:1px dotted rgba(42,33,25,0.35) !important; white-space:nowrap; }}
table.tp-tbl th.l, table.tp-tbl td.l {{ text-align:left; }}
table.tp-tbl tr:nth-child(even) td {{ background:rgba(42,33,25,0.035); }}
table.tp-tbl tr.me td {{ background:color-mix(in srgb, var(--tp-pri) 16%, transparent) !important; font-weight:700; }}
table.tp-tbl tr.me td:first-child {{ box-shadow:inset 6px 0 0 var(--tp-pri); }}
table.tp-tbl img {{ vertical-align:middle; margin-right:6px; }}
.tp-res {{ display:inline-block; min-width:26px; padding:2px 6px; border-radius:3px; font-weight:700; color:#fff; }}
@media (max-width: 680px) {{
  .tp-hero {{ padding:14px; gap:12px; }}
  .tp-hero .helmet {{ width:72px !important; }}
  .tp-hero .logo {{ display:none; }}
  .tp-grid {{ grid-template-columns:1fr; gap:12px; }}
}}
</style>""", unsafe_allow_html=True)


def tp_section(title):
    st.markdown(f'<div class="tp"><div class="tp-sec"><span>{title}</span></div></div>', unsafe_allow_html=True)


def tp_cards(items):
    """items: (label, value, sub) → a row of team-colored stat cards."""
    cells = "".join(
        f'<div class="tp-stat"><div class="hd">{l}</div><div class="v">{v}</div><div class="s">{sub}</div></div>'
        for l, v, sub in items)
    st.markdown(f'<div class="tp"><div class="tp-grid">{cells}</div></div>', unsafe_allow_html=True)


def tp_table(df, left=(), me=None):
    """A DataFrame as a team-colored table. `left` columns align left; rows
    flagged True in `me` (one bool per row) are highlighted as the team's own."""
    head = "".join(f'<th class="{"l" if c in left else ""}">{_html.escape(str(c))}</th>' for c in df.columns)
    body = ""
    for i, (_, r) in enumerate(df.iterrows()):
        cls = ' class="me"' if me is not None and me[i] else ""
        tds = "".join(
            f'<td class="{"l" if c in left else ""}">{"—" if pd.isna(v) else v}</td>' for c, v in r.items())
        body += f"<tr{cls}>{tds}</tr>"
    return f'<div class="tp"><div class="tp-tbl-wrap"><table class="tp-tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div></div>'


# ── Team hero ────────────────────────────────────────────────────────────────
logo_html = f'<img class="logo" src="{logo_url}" alt="">' if logo_url else ""
st.markdown(f"""<div class="tp"><div class="tp-hero">
{helmet_img(sel_team, size=112)}
<div class="txt"><div class="kick">{sel_season} Team Profile · {team_div}</div>
<div class="nm">{_html.escape(str(team_name))}</div>
<div class="sub">{"Current roster & depth chart" if sel_season == 2026 else "Schedule & results"}</div></div>
{logo_html}
</div></div>""", unsafe_allow_html=True)

# ── Team ratings for selected season ─────────────────────────────────────────
if sel_season in rating_seasons:
    season_ratings = add_ranks(ratings[ratings["season"] == sel_season].copy())
    team_stats = season_ratings[season_ratings["team"] == sel_team]
else:
    team_stats = pd.DataFrame()

if team_stats.empty:
    # No live ratings yet (e.g. season hasn't started) — show a clean zero-state
    # instead of erroring. Once team_ratings.csv gains rows for this season,
    # this branch stops firing automatically.
    row = pd.Series({
        "team": sel_team, "season": sel_season, "games": 0,
        "ppg": 0.0, "oppg": 0.0, "net_ppg": 0.0,
        "offense_rank": 0, "defense_rank": 0, "overall_rank": 0,
    })
else:
    row = team_stats.iloc[0]

# ══════════════════════════════════════════════════════════════════════════════
# STAT CARDS — PPG / OPPG / Net Rating with ranks
# ══════════════════════════════════════════════════════════════════════════════
tp_section("Team Ratings")
tp_cards([
    ("Offensive PPG", f"{row['ppg']:.1f}",     f"Rank #{int(row['offense_rank'])} of 32"),
    ("Defensive PPG", f"{row['oppg']:.1f}",    f"Rank #{int(row['defense_rank'])} of 32"),
    ("Net Rating",    f"{row['net_ppg']:+.1f}", f"Rank #{int(row['overall_rank'])} of 32"),
])

# ══════════════════════════════════════════════════════════════════════════════
# RECORD + DIVISION STANDING
# ══════════════════════════════════════════════════════════════════════════════

reg_games = schedules[
    (schedules["season"] == sel_season) &
    (schedules["game_type"] == "REG")
].copy()
reg_games["home_score"] = pd.to_numeric(reg_games.get("home_score", pd.Series(dtype=float)), errors="coerce")
reg_games["away_score"] = pd.to_numeric(reg_games.get("away_score", pd.Series(dtype=float)), errors="coerce")

def calc_record(df, team):
    """Return (W, L, T, PF, PA) for a team from a games dataframe."""
    home = df[df["home_team"] == team][["home_score", "away_score"]].rename(
        columns={"home_score": "pf", "away_score": "pa"}
    )
    away = df[df["away_team"] == team][["away_score", "home_score"]].rename(
        columns={"away_score": "pf", "home_score": "pa"}
    )
    both = pd.concat([home, away]).dropna()
    if both.empty:
        return 0, 0, 0, 0, 0
    w  = int((both["pf"] > both["pa"]).sum())
    l  = int((both["pf"] < both["pa"]).sum())
    t  = int((both["pf"] == both["pa"]).sum())
    pf = int(both["pf"].sum())
    pa = int(both["pa"].sum())
    return w, l, t, pf, pa


def win_pct(w, l, t):
    total = w + l + t
    return (w + 0.5 * t) / max(total, 1)


def _h2h_pct(games_df, team, opponents):
    """Win % for `team` in games against a specific set of `opponents`."""
    h2h = games_df[
        ((games_df["home_team"] == team) & (games_df["away_team"].isin(opponents))) |
        ((games_df["away_team"] == team) & (games_df["home_team"].isin(opponents)))
    ]
    w, l, t, _, _ = calc_record(h2h, team)
    return win_pct(w, l, t)


def _div_pct(games_df, team, div_teams):
    """Win % for `team` in division games."""
    opp = [x for x in div_teams if x != team]
    div_g = games_df[
        ((games_df["home_team"] == team) & (games_df["away_team"].isin(opp))) |
        ((games_df["away_team"] == team) & (games_df["home_team"].isin(opp)))
    ]
    w, l, t, _, _ = calc_record(div_g, team)
    return win_pct(w, l, t)


def _conf_pct(games_df, team, conf_teams):
    """Win % for `team` in conference games."""
    conf_g = games_df[
        ((games_df["home_team"] == team) & (games_df["away_team"].isin(conf_teams))) |
        ((games_df["away_team"] == team) & (games_df["home_team"].isin(conf_teams)))
    ]
    w, l, t, _, _ = calc_record(conf_g, team)
    return win_pct(w, l, t)


def nfl_tiebreak_sort(teams, games_df, div_teams, conf_teams):
    """
    Sort teams using NFL tiebreaker rules (simplified):
      1. Overall win %
      2. H2H win % within the tied group
      3. Division win %
      4. Conference win %
      5. Points For (season total)
    Returns list of teams in correct standing order.
    """
    if len(teams) <= 1:
        return teams

    def sort_key(team):
        w, l, t, pf, _ = calc_record(games_df, team)
        overall  = win_pct(w, l, t)
        h2h      = _h2h_pct(games_df, team, [x for x in teams if x != team])
        div      = _div_pct(games_df, team, div_teams)
        conf     = _conf_pct(games_df, team, conf_teams)
        return (overall, h2h, div, conf, pf)

    return sorted(teams, key=sort_key, reverse=True)


# ── Division setup ────────────────────────────────────────────────────────────
# Use nfl_divisions.csv as authoritative source (canonical 4 teams per division)
if team_div and not divisions_df.empty:
    div_teams = divisions_df.loc[
        divisions_df["division"] == team_div, "team_abbr"
    ].dropna().unique().tolist()
else:
    div_teams = teams_df.loc[
        teams_df["team_division"] == team_div, abbr_col
    ].dropna().unique().tolist() if team_div else []

if sel_team not in div_teams:
    div_teams.append(sel_team)

# Conference teams (for tiebreaker step 4)
conf = "AFC" if team_div.startswith("AFC") else "NFC"
if not divisions_df.empty:
    conf_teams = divisions_df.loc[
        divisions_df["conference"] == conf, "team_abbr"
    ].dropna().unique().tolist()
else:
    conf_teams = div_teams  # fallback

div_opponents = [t for t in div_teams if t != sel_team]

# ── Records ───────────────────────────────────────────────────────────────────
ow, ol, ot, _, _ = calc_record(reg_games, sel_team)
overall_rec = f"{ow}–{ol}" + (f"–{ot}" if ot else "")

div_g = reg_games[
    ((reg_games["home_team"] == sel_team) & (reg_games["away_team"].isin(div_opponents))) |
    ((reg_games["away_team"] == sel_team) & (reg_games["home_team"].isin(div_opponents)))
]
dw, dl, dt, _, _ = calc_record(div_g, sel_team)
div_rec = f"{dw}–{dl}" + (f"–{dt}" if dt else "")

# ── Division standings with NFL tiebreakers ───────────────────────────────────
div_standing_rows = []
for t in div_teams:
    tw, tl, tt, tpf, tpa = calc_record(reg_games, t)
    total_g = tw + tl + tt
    div_standing_rows.append({
        "team": t,
        "W": tw, "L": tl, "T": tt,
        "win_pct": round(win_pct(tw, tl, tt), 3),
        "_pf": tpf, "_pa": tpa,
    })

raw_df = pd.DataFrame(div_standing_rows)

# Apply tiebreakers within groups that share the same win %
sorted_teams = []
for _, grp in raw_df.groupby("win_pct", sort=False):
    if len(grp) == 1:
        sorted_teams.append(grp["team"].iloc[0])
    else:
        # Multiple teams tied — apply NFL tiebreaker order
        tied = grp["team"].tolist()
        sorted_teams.extend(nfl_tiebreak_sort(tied, reg_games, div_teams, conf_teams))

# Rebuild dataframe in tiebreaker-resolved order
sorted_rows = [raw_df[raw_df["team"] == t].iloc[0].to_dict() for t in sorted_teams]
div_standing_df = pd.DataFrame(sorted_rows)

# Use Categorical so sort_values respects tiebreaker order within same win_pct
div_standing_df["team"] = pd.Categorical(
    div_standing_df["team"], categories=sorted_teams, ordered=True
)
div_standing_df = div_standing_df.sort_values(
    ["win_pct", "team"], ascending=[False, True]
).reset_index(drop=True)
div_standing_df.insert(0, "Place", range(1, len(div_standing_df) + 1))

place_row  = div_standing_df[div_standing_df["team"] == sel_team]
team_place = int(place_row.iloc[0]["Place"]) if not place_row.empty else 0
ordinals   = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
place_str  = ordinals.get(team_place, f"{team_place}th")

tp_section("Record &amp; Division")
tp_cards([
    ("Overall Record",    overall_rec, f"{int(row['games'])} games played"),
    ("Division Record",   div_rec,     team_div),
    ("Division Standing", place_str,   team_div),
])

# Division standings table
st.markdown(f'<div class="tp"><div class="tp-sub">{team_div} Standings · {sel_season}</div></div>', unsafe_allow_html=True)

def _logo_cell(abbr):
    url = get_logo(abbr, teams_df)
    return f'<img src="{url}" width="26" style="vertical-align:middle;margin-right:6px;">' if url else ""

_st = pd.DataFrame({
    "Place": [ordinals.get(int(p), str(int(p))) for p in div_standing_df["Place"]],
    "Team":  [f"{_logo_cell(t)}{t}" for t in div_standing_df["team"]],
    "W": div_standing_df["W"].astype(int), "L": div_standing_df["L"].astype(int),
    "T": div_standing_df["T"].astype(int),
    "Win %": [f"{v:.3f}" for v in div_standing_df["win_pct"]],
})
st.markdown(tp_table(_st, left=("Place", "Team"),
                     me=(div_standing_df["team"].astype(str) == sel_team).tolist()),
            unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# 2026 → current/projected roster (depth chart). Every other year → that
# season already happened, so show the actual schedule & results instead.
# ══════════════════════════════════════════════════════════════════════════════
IS_ROSTER_YEAR = sel_season == 2026

if not IS_ROSTER_YEAR:
    tp_section("Schedule &amp; Results")
    st.caption(f"{sel_season} season · every game played")

    season_games = schedules[
        (schedules["season"] == sel_season) &
        ((schedules["home_team"] == sel_team) | (schedules["away_team"] == sel_team))
    ].copy()
    season_games["week"] = pd.to_numeric(season_games["week"], errors="coerce")
    season_games = season_games.sort_values(["week"], na_position="last")

    if season_games.empty:
        st.info(f"No schedule found for {sel_team} in {sel_season}.")
    else:
        rows = []
        for _, g in season_games.iterrows():
            is_home    = g["home_team"] == sel_team
            opp        = g["away_team"] if is_home else g["home_team"]
            team_score = pd.to_numeric(g["home_score"] if is_home else g["away_score"], errors="coerce")
            opp_score  = pd.to_numeric(g["away_score"] if is_home else g["home_score"], errors="coerce")
            if pd.notna(team_score) and pd.notna(opp_score):
                score_str = f"{int(team_score)}–{int(opp_score)}"
                result, r_color = (("W", "#2f7d3b") if team_score > opp_score else
                                   ("L", "#b3261e") if team_score < opp_score else ("T", "#6b5d4f"))
                res_html = f'<span class="tp-res" style="background:{r_color}">{result}</span>'
            else:
                score_str, res_html = "—", "—"
            rows.append({
                "Week": int(g["week"]) if pd.notna(g["week"]) else "—",
                "Date": g.get("gameday", "") if pd.notna(g.get("gameday", "")) else "",
                "Type": g.get("game_type", "REG"),
                "Opponent": f'{"vs" if is_home else "@"} {_logo_cell(opp)}{opp}',
                "Score": score_str,
                "Result": res_html,
            })
        st.markdown(tp_table(pd.DataFrame(rows), left=("Date", "Opponent")), unsafe_allow_html=True)

if IS_ROSTER_YEAR:
    # ══════════════════════════════════════════════════════════════════════
    # DEPTH CHART HELPERS
    # ══════════════════════════════════════════════════════════════════════

    # ── Build detailed stats from weekly for merging into depth chart ──────
    # Depth chart already has GP + fantasy_pts from the rebuild.
    # We only need per-stat breakdowns (pass yds, rush yds, targets, etc.) from weekly.
    _wk = weekly.copy() if not weekly.empty else pd.DataFrame()
    if not _wk.empty:
        if "season_type" in _wk.columns:
            _wk = _wk[_wk["season_type"] == "REG"]
        _wk_team = _wk[
            (_wk["recent_team"] == sel_team) & (_wk["season"] == sel_season)
        ].copy()
        detail_cols = [
            "carries", "rushing_yards", "rushing_tds",
            "receptions", "targets", "receiving_yards", "receiving_tds",
            "completions", "attempts", "passing_yards", "passing_tds", "interceptions",
        ]
        detail_cols = [c for c in detail_cols if c in _wk_team.columns]
        if not _wk_team.empty and detail_cols:
            _stats = _wk_team.groupby("player_display_name", as_index=False)[detail_cols].sum()
        else:
            _stats = pd.DataFrame()
    else:
        _wk_team = pd.DataFrame()
        _stats   = pd.DataFrame()


    def _merge_stats(dc_pos_df):
        """Merge depth chart rows with per-stat breakdowns from weekly.
        GP, PPR Pts and PPG come from the depth chart rebuild — not re-computed here.
        """
        player_col = "Player" if "Player" in dc_pos_df.columns else "player_name"

        # Rename depth chart fantasy_pts → PPR Pts, compute PPG
        out = dc_pos_df.copy()
        if "fantasy_pts" in out.columns:
            out = out.rename(columns={"fantasy_pts": "PPR Pts"})
        if "GP" in out.columns and "PPR Pts" in out.columns:
            out["PPG"] = (
                pd.to_numeric(out["PPR Pts"], errors="coerce") /
                out["GP"].clip(lower=1)
            ).round(1)

        if _stats.empty:
            return out

        merged = out.merge(
            _stats,
            left_on=player_col,
            right_on="player_display_name",
            how="left",
        ).drop(columns=["player_display_name"], errors="ignore")

        return merged


    # Get team's depth chart rows from nflverse data
    _dc = depth_charts[(depth_charts["team"] == sel_team)].copy() if not depth_charts.empty else pd.DataFrame()

    # preserve season label for caption
    if not _dc.empty and "season" in _dc.columns:
        dc_season = int(_dc["season"].mode()[0])
    else:
        dc_season = sel_season

    # ══════════════════════════════════════════════════════════════════════
    # OFFENSIVE DEPTH CHART
    # ══════════════════════════════════════════════════════════════════════
    tp_section("Offensive Depth Chart")
    st.caption(f"{sel_season} regular season · ranked by games played & stats · all 32 teams")

    OFF_POS_GROUPS = [
        ("QB", "Quarterbacks"),
        ("RB", "Running Backs"),
        ("WR", "Wide Receivers"),
        ("TE", "Tight Ends"),
    ]

    OFF_STAT_COLS = {
        "QB": {
            "cols":   ["Player", "GP", "PPR Pts", "PPG",
                       "completions", "attempts", "passing_yards", "passing_tds",
                       "interceptions", "carries", "rushing_yards", "rushing_tds"],
            "rename": {
                "completions": "CMP", "attempts": "ATT",
                "passing_yards": "Pass Yds", "passing_tds": "Pass TD",
                "interceptions": "INT", "carries": "Rush Att",
                "rushing_yards": "Rush Yds", "rushing_tds": "Rush TD",
            },
        },
        "RB": {
            "cols":   ["Player", "GP", "PPR Pts", "PPG",
                       "carries", "rushing_yards", "rushing_tds",
                       "receptions", "targets", "receiving_yards", "receiving_tds"],
            "rename": {
                "carries": "Car", "rushing_yards": "Rush Yds", "rushing_tds": "Rush TD",
                "receptions": "Rec", "targets": "Tgt",
                "receiving_yards": "Rec Yds", "receiving_tds": "Rec TD",
            },
        },
        "WR": {
            "cols":   ["Player", "GP", "PPR Pts", "PPG",
                       "targets", "receptions", "receiving_yards", "receiving_tds",
                       "carries", "rushing_yards"],
            "rename": {
                "targets": "Tgt", "receptions": "Rec",
                "receiving_yards": "Rec Yds", "receiving_tds": "Rec TD",
                "carries": "Rush Att", "rushing_yards": "Rush Yds",
            },
        },
        "TE": {
            "cols":   ["Player", "GP", "PPR Pts", "PPG",
                       "targets", "receptions", "receiving_yards", "receiving_tds"],
            "rename": {
                "targets": "Tgt", "receptions": "Rec",
                "receiving_yards": "Rec Yds", "receiving_tds": "Rec TD",
            },
        },
    }

    if _dc.empty:
        st.info("Depth chart data not available for this team.")
    else:
        dc_off = _dc[_dc["side"] == "offense"].copy()

        for pos, label in OFF_POS_GROUPS:
            pos_df = dc_off[dc_off["position"] == pos].sort_values("depth_order").copy()
            if pos_df.empty:
                continue

            pos_df = pos_df.rename(columns={"player_name": "Player"})

            # Merge season stats from weekly.csv
            merged = _merge_stats(pos_df)

            cfg  = OFF_STAT_COLS.get(pos, {"cols": ["Player", "GP"], "rename": {}})
            show = [c for c in cfg["cols"] if c in merged.columns]

            # Round stat columns; keep PPG/PPR Pts as formatted strings
            for fc in merged.select_dtypes("float").columns:
                if fc in ("PPG", "PPR Pts"):
                    pass  # handled below
                else:
                    merged[fc] = merged[fc].fillna(0).round(0).astype(int, errors="ignore")
            if "PPG"     in merged.columns:
                merged["PPG"]     = merged["PPG"].apply(lambda x: f"{x:.1f}" if pd.notna(x) and x != "—" else "—")
            if "PPR Pts" in merged.columns:
                merged["PPR Pts"] = merged["PPR Pts"].apply(lambda x: f"{float(x):.1f}" if pd.notna(x) and x != "—" else "—")

            disp = merged[show].rename(columns=cfg["rename"])

            st.markdown(f'<div class="tp"><div class="tp-sub">{label}</div></div>', unsafe_allow_html=True)
            disp["Player"] = disp["Player"].map(lambda n: _html.escape(str(n)))
            st.markdown(tp_table(disp, left=("Player",)), unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════
    # DEFENSIVE DEPTH CHART
    # ══════════════════════════════════════════════════════════════════════
    tp_section("Defensive Depth Chart")
    st.caption(f"{sel_season} regular season · ranked by games played")

    DEF_POS_GROUPS = [
        ("Defensive Line",  ["DL"]),
        ("Defensive Backs", ["DB"]),
    ]

    if _dc.empty:
        st.info("Depth chart data not available for this team.")
    else:
        dc_def = _dc[_dc["side"] == "defense"].copy()

        if dc_def.empty:
            st.info("No defensive data available for this team.")
        else:
            for group_label, positions in DEF_POS_GROUPS:
                g_df = dc_def[dc_def["position"].isin(positions)].sort_values("depth_order").copy()
                if g_df.empty:
                    continue

                show_cols = ["player_name", "GP"] if "GP" in g_df.columns else ["player_name"]
                disp = g_df[show_cols].rename(columns={"player_name": "Player"})

                st.markdown(f'<div class="tp"><div class="tp-sub">{group_label}</div></div>', unsafe_allow_html=True)
                disp["Player"] = disp["Player"].map(lambda n: _html.escape(str(n)))
                st.markdown(tp_table(disp, left=("Player",)), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
_stats_note = (
    f"Season stats from {sel_season} regular season game logs."
    if sel_season in rating_seasons
    else f"{sel_season} season hasn't started — stats connect live once games are played."
)
st.caption(
    f"**Data sources** — Season ratings from processed team stats · "
    f"Records calculated from {sel_season} regular season schedule · "
    "Depth chart based on current projected rosters · "
    f"{_stats_note}"
)
