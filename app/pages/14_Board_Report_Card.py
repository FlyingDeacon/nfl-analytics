"""Grade the frozen 2026 big board against the season as it actually happened.

The Predictions page answers "who should I draft". This one answers "was that
board any good, and where it wasn't, why" — which is the question that feeds
next year's model. The join and all the arithmetic live in utils/board_report.py;
this file is presentation only.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import streamlit as st

from utils.styles import NFL_CSS
from utils.data_loader import load_weekly, load_schedules, get_base_dir, _file_mtime
from utils.nav import render_sidebar_nav, render_last_updated
from utils.tables import rank_display
from utils.board_report import (
    report_card, accuracy_summary, needs_note, team_games_played,
    snapshot_path, notes_path, NOTABLE_RANK, NOTABLE_DELTA, UNGRADED_POS,
)

st.set_page_config(page_title="2026 Report Card · NFL", page_icon="📋", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)

render_sidebar_nav(current_page="14_Board_Report_Card")

if st.button("← Back to Fantasy Football", key="rc_back_btn"):
    st.switch_page("pages/5_Fantasy.py")

st.markdown("""
<div class="nfl-page-header">
    <div class="icon">📋</div>
    <div>
        <div class="title">2026 Board Report Card</div>
        <div class="subtitle">What the frozen preseason board predicted, what actually happened, and why</div>
    </div>
</div>
<div class="gold-rule"></div>
""", unsafe_allow_html=True)

_base = get_base_dir()
render_last_updated(_base / "data/raw/weekly.csv", notes_path(),
                    label="Results & notes updated")

# ── Sidebar ──────────────────────────────────────────────────────────────────
sel_scoring = st.sidebar.radio("Scoring Format", ["PPR", "Half PPR", "Standard"],
                               key="rc_scoring")
view = st.sidebar.radio(
    "View", ["Needs a note", "Biggest misses", "Full board"], key="rc_view",
    help="'Needs a note' is the worklist — draftable players whose result moved "
         "a lot and that nobody has explained yet.")
sel_pos = st.sidebar.selectbox("Position", ["All", "QB", "RB", "WR", "TE"], key="rc_pos")

weekly = load_weekly()
sched = load_schedules()

if not snapshot_path(sel_scoring).exists():
    st.warning(
        f"No frozen {sel_scoring} board found at `{snapshot_path(sel_scoring).name}`. "
        "Run `python scripts/freeze_big_board.py` before the season starts — the "
        "published board cannot be reconstructed after results are ingested.")
    st.stop()

card = report_card(weekly, sel_scoring)
if card.empty:
    st.warning("The frozen board could not be joined to any 2026 results yet.")
    st.stop()

played_through = team_games_played(sched)
summary = accuracy_summary(card)

# ══════════════════════════════════════════════════════════════════════════════
# HEADLINE — two verdicts, never one
# ══════════════════════════════════════════════════════════════════════════════
# The pair of rank correlations is the whole point of the page. rho on banked
# points is what the board was worth to a roster; rho on points per game is
# what the board got RIGHT, with the injuries it could not have known about
# held out. Showing one without the other is how a projection engine gets
# blamed for a torn hamstring, or let off for a bad read.

st.markdown("### 🎯 How the board is holding up")

_tiles = [
    ("Ordering · as it played out",
     f"{summary['rho_total']:.2f}" if summary["rho_total"] is not None else "—",
     "rank correlation on points banked · includes injuries"),
    ("Ordering · availability held out",
     f"{summary['rho_ppg']:.2f}" if summary["rho_ppg"] is not None else "—",
     f"same, on points per game · {summary['min_games']}+ games only"),
    ("First two rounds",
     f"{summary['top24_hit']:.0%}",
     "of the board's top 24 are returning top-24 points"),
    ("Still unexplained",
     f"{summary['unexplained']}",
     f"top-{NOTABLE_RANK} players off by {NOTABLE_DELTA}+ places with no note"),
]

_html = '<div style="display:flex;gap:16px;align-items:stretch;margin-bottom:8px;">'
for _label, _value, _sub in _tiles:
    _html += f"""
    <div class="stat-card" style="flex:1;min-width:0;text-align:center;">
        <div class="label">{_label}</div>
        <div style="font-size:1.6rem;font-weight:800;color:#60a5fa;margin:8px 0 2px;">{_value}</div>
        <div class="sub">{_sub}</div>
    </div>"""
_html += "</div>"
st.markdown(_html, unsafe_allow_html=True)

st.caption(
    f"Graded against the board frozen in `data/snapshots/`, not a rebuild — the live "
    f"board has been repriced many times since it was published, and grading a "
    f"projection against a copy of itself edited with hindsight would flatter it. "
    f"Through **{played_through} team games**, so every full-season projection is "
    f"compared on a per-game rate or a pace, never against a part-season total. "
    f"{summary['n']} players graded; {summary['missing']} of them have no 2026 snaps "
    f"at all. {', '.join(UNGRADED_POS)} are excluded entirely — weekly.csv carries no "
    f"kicking columns, so a kicker there sums to 0.0 points over a full season and "
    f"would read as a 200-place miss that never happened."
)
st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABLE
# ══════════════════════════════════════════════════════════════════════════════

if sel_pos != "All":
    card = card[card["pos"] == sel_pos]

if view == "Needs a note":
    shown = needs_note(card)
    blurb = (f"Players the board put inside the top {NOTABLE_RANK} who finished "
             f"{NOTABLE_DELTA}+ places away from it, with nothing written down yet. "
             f"Each one is a lesson the model cannot learn until the reason is "
             f"recorded — an injury, a suspension and a backfield that turned into a "
             f"committee all look like the same low total here.")
elif view == "Biggest misses":
    shown = card.reindex(card["rank_delta"].abs().sort_values(ascending=False).index)
    blurb = ("Largest gaps in either direction. A negative delta means the player "
             "finished higher than the board had him.")
else:
    shown = card.sort_values("proj_rank")
    blurb = "The full frozen board in its published order."

st.markdown(f"### 📊 {view}")
st.caption(blurb)

if shown.empty:
    st.success("Nothing here — every notable gap has a note on it.", icon="✅")
else:
    disp = pd.DataFrame({
        "Player": shown["player"],
        "Pos": shown["pos"],
        "Team": shown["team"],
        "Proj": rank_display(shown["proj_rank"]),
        "Actual": rank_display(shown["actual_rank"]),
        "Δ": shown["rank_delta"],
        "PPG Rk": rank_display(shown["ppg_rank"]),
        "Proj PPG": shown["pred_ppg"],
        "Act PPG": shown["actual_ppg"],
        "G": shown["games"].map(lambda g: f"{g} of {played_through}"),
        "Pts": shown["actual_pts"],
        "Pace": shown["pace_pts"],
        "Status": shown["status"].replace("", "—"),
        "Note": shown["note"],
    })

    st.dataframe(
        disp, use_container_width=True, hide_index=True, height=560,
        column_config={
            "Proj":   st.column_config.TextColumn("Proj", help="Rank on the frozen preseason board"),
            "Actual": st.column_config.TextColumn("Actual", help="Rank by points banked so far, among the same board players"),
            "Δ":      st.column_config.NumberColumn("Δ", help="Actual minus projected rank. Negative = beat the board.", format="%+d"),
            "PPG Rk": st.column_config.TextColumn("PPG Rk", help="Rank by points per game — availability held out"),
            "Proj PPG": st.column_config.NumberColumn("Proj PPG", format="%.1f"),
            "Act PPG":  st.column_config.NumberColumn("Act PPG", format="%.1f"),
            "G":      st.column_config.TextColumn("G", help="Games played of the most any team has finished"),
            "Pts":    st.column_config.NumberColumn("Pts", help="Fantasy points banked so far — NOT a full season", format="%.1f"),
            "Pace":   st.column_config.NumberColumn("Pace", help="Current scoring rate projected over the games the board expected him to play. This is the number comparable to the published projection.", format="%.1f"),
            "Note":   st.column_config.TextColumn("Note", width="large"),
        },
    )

    st.download_button(
        "⬇️ Download this view (CSV)", disp.to_csv(index=False).encode(),
        file_name=f"board_report_card_2026_{sel_scoring.replace(' ', '_')}.csv",
        mime="text/csv", key="rc_dl")

# ══════════════════════════════════════════════════════════════════════════════
# HOW TO ADD A NOTE
# ══════════════════════════════════════════════════════════════════════════════
# Deliberately a file rather than an editor on this page. The notes are the one
# part of this page that is not derived, so they are the part worth having in
# git with an author and a diff — and a Streamlit editor writing back to a
# tracked CSV can clobber a hand edit without anything being visible.

with st.expander("✎ How to add or change a note"):
    st.markdown(f"""
Notes are read from **`data/raw/{notes_path().name}`** — three columns, edit it in
any editor or spreadsheet and press *Reload From Disk*:

```csv
player,status,note
Puka Nacua,injured,"Missed 4 of 11 games. Scoring rate on projection when active."
Jonah Coleman,usage,"Took over the DEN backfield in week 5."
```

* **player** — matched loosely, so `Marvin Harrison Jr.` finds `Marvin Harrison`.
* **status** — short category. `injured`, `suspended`, `benched`, `usage`, `role`,
  `rookie`, `other`. Anything else is accepted and shown as-is.
* **note** — the actual explanation. This is the field that makes next year's
  model better, so it is worth saying *which* of availability and production
  moved: the `Act PPG` and `G` columns above separate them for you.

It lives in a file rather than an editor on this page on purpose — the notes are
the only thing here that isn't derived from data, so they are the thing worth
having in git with a diff and an author.
""")

st.caption(
    "Reading the table: a large **Δ** with a healthy **Act PPG** and a low **G** is an "
    "availability story and not a model error — Puka Nacua is the clean example, "
    "projected 24.5 PPG and scoring 24.8, 29 places lower only because he played 7 of "
    "11. A large Δ with **Act PPG well under Proj PPG** is the model actually being "
    "wrong, and those are the rows worth mining for next season."
)
