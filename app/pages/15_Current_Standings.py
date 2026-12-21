import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils.styles import NFL_CSS
from utils.data_loader import (load_schedules, load_teams, load_divisions, get_logo,
                               get_base_dir, _file_mtime)
from utils.helmets import helmet_img
from utils.nav import render_sidebar_nav
from utils.bracket import render_bracket, flip_css, postseason_results

st.set_page_config(page_title="Current Standings · NFL", page_icon="🏆", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)
render_sidebar_nav(current_page="15_Current_Standings")

_back, _, _flip = st.columns([1, 1.4, 1])
if _back.button("← Back to Team Ratings", key="cs_back_to_ratings"):
    st.switch_page("pages/1_Team_Ratings.py")


def _toggle_view():
    st.session_state["cs_bracket"] = not st.session_state.get("cs_bracket", False)


show_bracket = st.session_state.get("cs_bracket", False)
_flip.button("Flip back to standings" if show_bracket else "Flip to playoff bracket",
             key="cs_flip", on_click=_toggle_view, use_container_width=True, type="primary")

_base = get_base_dir()
schedules = load_schedules(mtime=_file_mtime(_base / "data/raw/schedules.csv"))
teams_df = load_teams(mtime=_file_mtime(_base / "data/raw/teams.csv"))
divisions = load_divisions(mtime=_file_mtime(_base / "data/raw/nfl_divisions.csv"))

# The current season: the latest one with a regular-season result in it
reg = schedules[(schedules["game_type"] == "REG")
                & schedules["home_score"].notna() & schedules["away_score"].notna()]
if reg.empty:
    st.info("No regular-season results yet.")
    st.stop()
season = int(reg["season"].max())
played = reg[reg["season"] == season]
last_week = int(played["week"].max())

st.markdown(f"""
<div class="nfl-page-header">
<div class="icon">🏆</div>
<div>
<div class="title">{season} Current Standings</div>
<div class="subtitle">Records through Week {last_week} · regular season only</div>
</div>
</div>
<div class="gold-rule"></div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# STANDINGS FROM RESULTS
# ══════════════════════════════════════════════════════════════════════════════
def _wlt(w, l, t):
    return f"{w}–{l}" + (f"–{t}" if t else "")


def _pct(w, l, t):
    g = w + l + t
    return (w + 0.5 * t) / g if g else 0.0


@st.cache_data(show_spinner=False)
def build_standings(games: pd.DataFrame, divs: pd.DataFrame) -> pd.DataFrame:
    """One row per team: record, splits, points, streak and a playoff seed."""
    div_of = dict(zip(divs["team_abbr"], divs["division"]))
    conf_of = dict(zip(divs["team_abbr"], divs["conference"]))

    # Each game twice, once from each side
    g = games.sort_values(["week", "gameday"])
    rows = []
    for _, r in g.iterrows():
        for team, opp, pf, pa, home in (
            (r["home_team"], r["away_team"], r["home_score"], r["away_score"], True),
            (r["away_team"], r["home_team"], r["away_score"], r["home_score"], False),
        ):
            rows.append({"team": team, "opp": opp, "pf": pf, "pa": pa, "home": home,
                         "res": "W" if pf > pa else "L" if pf < pa else "T"})
    log = pd.DataFrame(rows)
    log["div_game"] = log["team"].map(div_of) == log["opp"].map(div_of)
    log["conf_game"] = log["team"].map(conf_of) == log["opp"].map(conf_of)

    def count(sub):
        vc = sub["res"].value_counts()
        return int(vc.get("W", 0)), int(vc.get("L", 0)), int(vc.get("T", 0))

    out = []
    for team, t in log.groupby("team", sort=False):
        w, l, tie = count(t)
        hw = count(t[t["home"]]); aw = count(t[~t["home"]])
        dw = count(t[t["div_game"]]); cw = count(t[t["conf_game"]])
        res = t["res"].tolist()
        streak = 1
        while streak < len(res) and res[-streak - 1] == res[-1]:
            streak += 1
        out.append({
            "team": team, "division": div_of.get(team, ""), "conference": conf_of.get(team, ""),
            "w": w, "l": l, "t": tie, "pct": _pct(w, l, tie),
            "pf": int(t["pf"].sum()), "pa": int(t["pa"].sum()),
            "home": _wlt(*hw), "away": _wlt(*aw),
            "div": _wlt(*dw), "div_pct": _pct(*dw),
            "conf": _wlt(*cw), "conf_pct": _pct(*cw),
            "streak": f"{res[-1]}{streak}", "last5": " ".join(res[-5:]),
        })
    st_ = pd.DataFrame(out)
    st_["diff"] = st_["pf"] - st_["pa"]

    # Seeds: the four division leaders, then three wild cards, by record.
    # Ties go to division record, then conference record, then point
    # differential: a short form of the NFL's tiebreakers, which also use
    # head-to-head, common games and strength of victory.
    keys = ["pct", "div_pct", "conf_pct", "diff"]
    st_ = st_.sort_values(keys, ascending=False)
    st_["div_place"] = st_.groupby("division").cumcount() + 1
    lead = st_[st_["div_place"] == 1].set_index("division")
    st_["gb"] = [((lead.at[d, "w"] - w) + (l - lead.at[d, "l"])) / 2
                 for d, w, l in zip(st_["division"], st_["w"], st_["l"])]
    st_["seed"] = pd.NA
    for conf, c in st_.groupby("conference"):
        leaders = c[c["div_place"] == 1].sort_values(["pct", "conf_pct", "diff"], ascending=False)
        rest = c[c["div_place"] > 1].sort_values(["pct", "conf_pct", "diff"], ascending=False)
        for i, idx in enumerate(list(leaders.index) + list(rest.index[:3]), start=1):
            st_.loc[idx, "seed"] = i
    return st_.sort_values(["pct", "diff"], ascending=False).reset_index(drop=True)


table = build_standings(played, divisions)


# ══════════════════════════════════════════════════════════════════════════════
# CLINCHED AND ELIMINATED (the NFL's x / y / z / e)
# ══════════════════════════════════════════════════════════════════════════════
def clinch_marks(table: pd.DataFrame, left: pd.DataFrame) -> dict:
    """{team: "z" | "y" | "x" | "e"} for teams whose fate is already settled.

    Pure arithmetic on the games left, with no tiebreakers: a team is marked
    only when no mix of remaining results (ties included) can change it, so a
    mark can come a week after the NFL's (which also counts tiebreakers) but
    is never wrong. Records are in half-wins: a win is 2, a tie 1.
      z  clinched the first-round bye (the 1 seed: also home field throughout)
      y  clinched the division
      x  clinched a playoff spot
      e  eliminated from the playoffs
    """
    rem = pd.concat([left["home_team"], left["away_team"]]).value_counts()
    t = table.set_index("team")
    lo = 2 * t["w"] + t["t"]                      # if it loses every game left
    hi = lo + 2 * t.index.map(lambda x: int(rem.get(x, 0)))   # if it wins them all
    div, conf = t["division"], t["conference"]

    def wildcard_threats(team: str, rivals) -> int:
        # Most of `rivals` that could finish as non-division-winners: in each
        # division at most all but one (its winner) can be wild-card contenders.
        n = 0
        for _, grp in rivals.groupby(div[rivals.index]):
            n += max(0, len(grp) - 1)
        return n

    marks = {}
    for team in t.index:
        mates = t.index[(conf == conf[team]) & (t.index != team)]
        div_rivals = t.index[(div == div[team]) & (t.index != team)]
        # Teams that could still finish level with or ahead of it...
        could_pass = hi[mates][hi[mates] >= lo[team]]
        # ...and teams already sure to finish ahead of it.
        sure_ahead = lo[mates][lo[mates] > hi[team]]
        if (hi[mates] < lo[team]).all():
            marks[team] = "z"
        elif (hi[div_rivals] < lo[team]).all():
            marks[team] = "y"
        elif wildcard_threats(team, could_pass) <= 2:
            marks[team] = "x"
        elif (lo[div_rivals] > hi[team]).any() and wildcard_threats(team, sure_ahead) >= 3:
            marks[team] = "e"
    return marks


left = schedules[(schedules["season"] == season) & (schedules["game_type"] == "REG")
                 & (schedules["home_score"].isna() | schedules["away_score"].isna())]
MARKS = clinch_marks(table, left)
MARK_HELP = {"z": "Clinched the first-round bye and home field throughout",
             "y": "Clinched the division", "x": "Clinched a playoff spot",
             "e": "Eliminated from playoff contention"}
MARK_KEY = ("z – clinched first-round bye · y – clinched division · "
            "x – clinched playoff spot · e – eliminated")


def _marked(team: str) -> str:
    """'BUF – y': the clinch mark after the team."""
    m = MARKS.get(team)
    return f"{team} – {m}" if m else team

ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}


def _record(r):
    return _wlt(int(r["w"]), int(r["l"]), int(r["t"]))


# ══════════════════════════════════════════════════════════════════════════════
# PLAYOFF BRACKET (the flip side)
# ══════════════════════════════════════════════════════════════════════════════
if show_bracket:
    seeds = {conf: c.sort_values("seed")["team"].tolist()
             for conf, c in table[table["seed"].notna()].groupby("conference")}
    notes = {r["team"]: _record(r) for _, r in table.iterrows()}
    st.markdown(render_bracket(
        seeds, season, notes=notes, results=postseason_results(schedules, season),
        caption=(f"If the season ended today: seeds from records through Week {last_week}, "
                 f"ties broken on division record, conference record and point "
                 f"differential. Later rounds fill in as playoff games are played; the "
                 f"1 seed hosts the lowest seed left after the Wild Card round.")),
        unsafe_allow_html=True)
    st.stop()

st.markdown(flip_css("cs_front"), unsafe_allow_html=True)
with st.container(key="cs_front"):
    # ══════════════════════════════════════════════════════════════════════════════
    # LEAGUE STANDINGS TABLE
    # ══════════════════════════════════════════════════════════════════════════════
    st.markdown("### League Standings")

    conf_opt = st.radio("Conference", ["All", "AFC", "NFC"], horizontal=True, key="cs_conf")
    league = table if conf_opt == "All" else table[table["conference"] == conf_opt]
    league = league.reset_index(drop=True)

    disp = pd.DataFrame({
        "Logo": [get_logo(t, teams_df) for t in league["team"]],
        "Team": [_marked(t) for t in league["team"]],
        "Division": league["division"],
        "Record": [_record(r) for _, r in league.iterrows()],
        "Win %": league["pct"].round(3),
        "Seed": league["seed"].astype("Int64"),
        "PF": league["pf"],
        "PA": league["pa"],
        "Diff": league["diff"],
        "Home": league["home"],
        "Away": league["away"],
        "Div": league["div"],
        "Conf": league["conf"],
        "Streak": league["streak"],
        "Last 5": league["last5"],
    })
    st.dataframe(
        disp,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Logo": st.column_config.ImageColumn("", width="small"),
            "Win %": st.column_config.NumberColumn("Win %", format="%.3f"),
            "Seed": st.column_config.NumberColumn(
                "Seed", format="%d",
                help="Playoff seed if the season ended today: 1–4 division leaders, "
                     "5–7 wild cards"),
            "Diff": st.column_config.NumberColumn("Diff", format="%+d",
                                                  help="Points scored minus points allowed"),
            "Div": st.column_config.TextColumn("Div", help="Record against division rivals"),
            "Conf": st.column_config.TextColumn("Conf", help="Record against the conference"),
            "Last 5": st.column_config.TextColumn("Last 5", help="Most recent game last"),
        },
    )
    st.caption(
        f"{MARK_KEY}. Marks are set by the games left, without tiebreakers, so one can "
        f"appear a week after the NFL's.")
    st.caption(
        f"Sorted by win percentage, then point differential · {len(played)} games through "
        f"Week {last_week} · seeds break ties on division record, conference record and "
        f"point differential, a short form of the NFL's tiebreakers"
    )
    st.markdown("---")

    # ══════════════════════════════════════════════════════════════════════════════
    # DIVISION STANDINGS
    # ══════════════════════════════════════════════════════════════════════════════
    st.markdown("### Division Standings")

    div_order = ["AFC East", "AFC North", "AFC South", "AFC West",
                 "NFC East", "NFC North", "NFC South", "NFC West"]
    grid = st.columns(2)
    for i, dv in enumerate(div_order):
        d = table[table["division"] == dv].sort_values("div_place").reset_index(drop=True)
        if d.empty:
            continue
        html = f'<div style="margin-bottom:6px;font-family:var(--font-label);font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--ink);">{dv}</div>'
        html += '<table style="width:100%;border-collapse:collapse;font-family:Inter,sans-serif;font-size:0.9rem;margin-bottom:18px;">'
        for place, (_, r) in enumerate(d.iterrows(), start=1):
            logo = (f'<span style="display:inline-block;vertical-align:middle;margin-right:8px;">'
                    f'{helmet_img(r["team"], size=50)}</span>')
            lead = "font-weight:700;" if place == 1 else ""
            gb = "—" if r["gb"] <= 0 else f'{r["gb"]:g} GB'
            seed = (f'<span style="color:#c8322b;font-weight:700;">#{int(r["seed"])} seed</span>'
                    if pd.notna(r["seed"]) else "")
            m = MARKS.get(r["team"])
            mark = (f'<span title="{MARK_HELP[m]}" style="font-family:var(--font-label);'
                    f'font-weight:700;color:{"var(--muted)" if m == "e" else "var(--kelly)"};'
                    f'margin-left:6px;">– {m}</span>' if m else "")
            html += (
                f'<tr style="border-bottom:1.5px dashed #b9a57e;{lead}">'
                f'<td style="padding:6px 4px;color:var(--muted);width:28px;">{ORD[place]}</td>'
                f'<td style="padding:6px 4px;">{logo}{r["team"]}{mark}</td>'
                f'<td style="padding:6px 4px;text-align:right;">{_record(r)}</td>'
                f'<td style="padding:6px 4px;text-align:right;color:var(--muted);">{gb}</td>'
                f'<td style="padding:6px 4px;text-align:right;width:80px;">{seed}</td>'
                f'</tr>'
            )
        html += "</table>"
        grid[i % 2].markdown(html, unsafe_allow_html=True)
    st.caption(MARK_KEY)
