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
from utils.tables import rank_display, UNRANKED_MARK
from utils.board_report import (
    report_card, accuracy_summary, needs_note, rate_outliers, team_games_played,
    consensus_ranks, consensus_scorecard, edge_outliers,
    miss_sources, bias_grid, bias_findings, snapshot_path, notes_path,
    NOTABLE_RANK, NOTABLE_DELTA, UNGRADED_POS, MIN_RATE_GAMES, MIN_CELL,
    POS_ORDER, TIER_ORDER,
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

# ── Controls ─────────────────────────────────────────────────────────────────
# On the page rather than in the sidebar. The sidebar is already carrying site
# navigation, so a page control parked underneath it sits nowhere near the thing
# it changes and reads as another nav item. Scoring belongs up here because it
# reprices the whole board and every number below; the controls that only govern
# the table are down beside the table.
#
# segmented_control lets the options be deselected, which would hand back None,
# so each one falls back to its default.

SCORING_DEFAULT = "PPR"
sel_scoring = st.segmented_control(
    "Scoring format", ["PPR", "Half PPR", "Standard"],
    default=SCORING_DEFAULT, key="rc_scoring",
    help="The board was frozen separately for each format, so this swaps in a "
         "different published board — not just a re-scoring of one board.",
) or SCORING_DEFAULT

weekly = load_weekly()
sched = load_schedules()

if not snapshot_path(sel_scoring).exists():
    st.warning(
        f"No frozen {sel_scoring} board found at `{snapshot_path(sel_scoring).name}`. "
        "Run `python scripts/freeze_big_board.py` before the season starts — the "
        "published board cannot be reconstructed after results are ingested.")
    st.stop()

card = report_card(weekly, sched, sel_scoring)
if card.empty:
    st.warning("The frozen board could not be joined to any 2026 results yet.")
    st.stop()

# Attached once, on the whole board, before anything filters it. The edge is a
# within-position number already, so a WR's edge is computed against the same
# WR population whether or not the table at the bottom is showing only WRs.
# The three ranks come with it so the ESPN views can print the subtraction
# instead of asking the reader to take a bare +10 on trust.
card = card.join(consensus_ranks(card))

played_through = team_games_played(sched)
summary = accuracy_summary(card)
versus = consensus_scorecard(card)
_ms = miss_sources(card)

# ══════════════════════════════════════════════════════════════════════════════
# THE VERDICT
# ══════════════════════════════════════════════════════════════════════════════
# Three questions in plain English, answered in words before numbers. The
# numbers that answer them — a pair of rank correlations, a mean rank error
# against consensus, an availability share — are each defensible and each
# meaningless to somebody opening this page for the first time: nobody knows
# whether rho of 0.70 is good. So the word is the headline and the statistic
# is the supporting line under it, and the sections below show the working.

st.markdown("### The verdict")


def _rho_word(rho: float | None) -> tuple[str, str]:
    """Plain-language band for a rank correlation, with its colour.

    Bands, not a gradient, and deliberately coarse — the honest resolution of
    this number a third of the way into a season is "good" or "bad", not 0.72.
    """
    if rho is None:
        return "Not yet", "#94a3b8"
    if rho >= 0.80:
        return "Strong", "#4ade80"
    if rho >= 0.65:
        return "Good", "#60a5fa"
    if rho >= 0.50:
        return "Shaky", "#fbbf24"
    return "Poor", "#f87171"


_rank_word, _rank_colour = _rho_word(summary["rho_ppg"])
_top24_n = round(summary["top24_hit"] * 24)

if not versus:
    _espn_word, _espn_colour = "No overlap", "#94a3b8"
    _espn_sub = "no player is ranked by both boards with enough games yet"
else:
    # Positive = our board landed closer to the real finish than ESPN did.
    _gap = versus["espn_mae"] - versus["ours_mae"]
    # Half a rank place out of ten is not a win in either direction, and
    # calling it one is how a page like this starts flattering its own model.
    if _gap > 0.5:
        _espn_word, _espn_colour = "Yes", "#4ade80"
    elif _gap < -0.5:
        _espn_word, _espn_colour = "No", "#f87171"
    else:
        _espn_word, _espn_colour = "Too close to call", "#fbbf24"
    _espn_sub = (f"off by {versus['ours_mae']:.1f} places vs ESPN's "
                 f"{versus['espn_mae']:.1f} · {versus['wins']}W "
                 f"{versus['ties']}T {versus['losses']}L over {versus['n']}")

if not _ms or _ms.get("avail_share") is None:
    _fault_word, _fault_colour = "—", "#94a3b8"
    _fault_sub = "not enough of the season is in to split the shortfall"
else:
    _avail_share = _ms["avail_share"]
    if _avail_share >= 0.5:
        _fault_word, _fault_colour = "Availability", "#fbbf24"
        _fault_sub = (f"{_avail_share:.0%} of the missing points are players "
                      f"not on the field, not bad projections")
    else:
        _fault_word, _fault_colour = "Scoring rate", "#60a5fa"
        _fault_sub = (f"{1 - _avail_share:.0%} of the missing points are the "
                      f"engine misreading players who did play")

_tiles = [
    ("Did it rank players right?", _rank_word, _rank_colour,
     f"{summary['rho_ppg']:.2f} rank correlation on points per game · "
     f"{_top24_n} of its top 24 are returning top-24 points"
     if summary["rho_ppg"] is not None else
     f"{_top24_n} of its top 24 are returning top-24 points"),
    ("Did it beat ESPN?", _espn_word, _espn_colour, _espn_sub),
    ("What went wrong?", _fault_word, _fault_colour, _fault_sub),
]

# Wraps rather than squeezing: three tiles held side by side on a phone give
# each label about five characters of width, and "Did it beat ESPN?" set one
# letter per line is worse than the same three tiles stacked.
_html = ('<div style="display:flex;flex-wrap:wrap;gap:16px;align-items:stretch;'
         'margin-bottom:10px;">')
for _label, _value, _colour, _sub in _tiles:
    _html += f"""
    <div class="stat-card" style="flex:1 1 240px;text-align:center;">
        <div class="label">{_label}</div>
        <div style="font-size:1.4rem;font-weight:800;color:{_colour};
                    margin:8px 0 4px;line-height:1.2;">{_value}</div>
        <div class="sub">{_sub}</div>
    </div>"""
_html += "</div>"
st.markdown(_html, unsafe_allow_html=True)

st.caption(
    f"Through **{played_through} team games** · {summary['n']} players graded, "
    f"{summary['missing']} of them with no 2026 snaps at all · "
    f"{', '.join(UNGRADED_POS)} not graded."
)

with st.expander("How this is graded"):
    st.markdown(f"""
* **Against the frozen board, not a rebuild.** The prediction is read from
  `data/snapshots/`. The live board has been repriced many times since it was
  published, and grading a projection against a copy of itself that has been
  edited with hindsight would flatter it.
* **On rates, never on part-season totals.** Only {played_through} team games
  have been played, so a full-season projection is compared to a per-game rate
  or to a pace over the games the board expected. Subtracting banked points
  from a 17-game projection would hand every player alive a huge miss and call
  it model error.
* **Two verdicts per player, always.** Points banked is what a season was
  worth to a roster. Points per game is what the board actually got *right*,
  with injuries it could not have forecast held out. One without the other is
  how an engine gets blamed for a torn hamstring, or let off for a bad read.
  Rate figures need {MIN_RATE_GAMES}+ games.
* **{' and '.join(UNGRADED_POS)} are excluded entirely.** `weekly.csv` carries
  no kicking columns, so a kicker there sums to 0.0 points over a full season
  and would read as a 200-place miss that never happened. Team defenses are
  not in the file in any form.
""")

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# THE NAMES — what it found, what it blew
# ══════════════════════════════════════════════════════════════════════════════
# High on the page, before any diagnostics and without touching a control.
# These are the rows a reader can actually check against their own memory of
# the season, which is what makes the verdict above credible or not. The deep
# version with every column is the table at the bottom; this is the five that
# matter, in both directions at once, because a board that is only wrong in
# one direction is a board with a bias and that is a different problem.

st.markdown("### Where the board was most wrong")
st.caption(
    f"The board's biggest errors on scoring **rate**, both directions, "
    f"{MIN_RATE_GAMES}+ games. Rate rather than rank, so a player who got hurt "
    f"does not show up here as a bad projection — that is the next section. "
    f"Being too low is scoped to the whole board, since those are usually "
    f"players the board itself buried; too high is scoped to the draftable top "
    f"150, where a bad call actually cost a pick."
)


def _name_rows(frame: pd.DataFrame, colour: str) -> str:
    """Compact name · position · our rank vs ESPN's · rate error rows.

    ESPN's number is in here rather than left to the table at the bottom
    because without it the left-hand column reads as a list of players the
    board discovered, and several of them are the opposite: players consensus
    had higher than we did, which makes them our error and somebody else's
    find. Overall ranks on both sides, matching the table — not comparable
    place-for-place (see the ESPN column's help there), but enough to show
    who was already on a player and who was not.
    """
    if frame.empty:
        return ('<div style="padding:10px 2px;color:#64748b;">'
                "Nothing clears the games threshold yet.</div>")
    rows = ""
    for _, r in frame.iterrows():
        espn = r["espn_overall"]
        espn_txt = f"ESPN {int(espn)}" if pd.notna(espn) else "ESPN never ranked him"
        rows += (
            '<div style="display:flex;justify-content:space-between;gap:10px;'
            'align-items:baseline;padding:8px 2px;'
            'border-bottom:1px solid rgba(148,163,184,0.14);">'
            f'<span style="font-weight:600;">{r["player"]}'
            f'<span style="color:#64748b;font-weight:400;font-size:0.82rem;"> '
            f'{r["pos"]} · we had {int(r["proj_rank"])}, {espn_txt}</span></span>'
            f'<span style="color:{colour};font-weight:700;white-space:nowrap;">'
            f'{float(r["ppg_delta"]):+.1f} ppg</span></div>')
    return rows


_finds = rate_outliers(card, direction="find").head(5)
_misses = rate_outliers(card, direction="miss", max_rank=150).head(5)

# Picked from the data for the "reading the table" note at the foot of the
# page, rather than typed in. That example named a player and three figures,
# and one of them ("29 places lower") had quietly drifted to 36. The cleanest
# illustration of an availability story is whoever fell furthest while still
# scoring at roughly his projected rate: by construction that gap is games
# missed and nothing else. Computed here, before the position filter, so the
# example does not change when somebody filters the table to one position.
# Three quarters of a point per game is tight enough that the chosen player is
# genuinely scoring at his projected rate — loosen it and the example picks
# somebody who was both hurt AND over-projected, which illustrates nothing.
_avail_eg = card[(card["games"] >= MIN_RATE_GAMES) & (card["missed"] >= 2)
                 & (pd.to_numeric(card["ppg_delta"], errors="coerce").abs() <= 0.75)]
_avail_eg = _avail_eg.nlargest(1, "rank_delta")

_fc, _mc = st.columns(2)
with _fc:
    st.markdown(
        '<div class="stat-card" style="text-align:left;">'
        '<div class="label" style="color:#4ade80;">Too LOW on these · they beat the projection</div>'
        + _name_rows(_finds, "#4ade80") + "</div>", unsafe_allow_html=True)
with _mc:
    st.markdown(
        '<div class="stat-card" style="text-align:left;">'
        '<div class="label" style="color:#f87171;">Too HIGH on these · they missed it</div>'
        + _name_rows(_misses, "#f87171") + "</div>", unsafe_allow_html=True)

st.caption(
    "Both columns are the board being **wrong**, and neither is a list of "
    "players it discovered. Underrating a player who then scores is still a "
    "miss — check ESPN's number beside ours before taking credit for one. "
    "Where consensus had him higher than we did, the find was theirs and the "
    "error was ours; where ESPN never ranked him at all, nobody had him and "
    "it is genuinely the board's. Which way each one went, measured properly "
    "within his position, is the **Beat ESPN by** column in the table below."
)

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HEAD TO HEAD AGAINST ESPN
# ══════════════════════════════════════════════════════════════════════════════
# The question the per-player "Beat ESPN by" column cannot answer, because
# answering it from that column means averaging 170 rows by eye. Cut by
# position as well as overall, because an overall tie is usually a real edge
# at one position cancelling a real deficit at another, and the headline
# number alone hides which. Every figure here is computed, including which
# side was closer: a narrated reading of this comparison is exactly the thing
# that goes stale and starts claiming the opposite of its own table.

st.markdown("### Head to head against ESPN")

if not versus:
    st.caption("No player is ranked by both boards with enough games played yet.")
else:
    _rows = [{"": "All positions", "Players": versus["n"],
              "Our board": versus["ours_mae"], "ESPN": versus["espn_mae"]}]
    _rows += [{"": p["pos"], "Players": p["n"],
               "Our board": p["ours"], "ESPN": p["espn"]}
              for p in versus["by_pos"]]
    _h2h = pd.DataFrame(_rows)
    # Who was closer, in words — the sign of a difference of two error figures
    # is not something anybody should have to work out from the two columns.
    _h2h["Closer"] = [
        "—" if abs(r["ESPN"] - r["Our board"]) < 0.5
        else ("Us" if r["Our board"] < r["ESPN"] else "ESPN")
        for _, r in _h2h.iterrows()]

    st.dataframe(
        _h2h, use_container_width=False, hide_index=True,
        column_config={
            "": st.column_config.TextColumn("", width="small"),
            "Players": st.column_config.NumberColumn(
                "Players", help="Players ranked by both boards with "
                                f"{MIN_RATE_GAMES}+ games played."),
            "Our board": st.column_config.NumberColumn(
                "Our board", format="%.1f",
                help="Average rank places our board was away from where he "
                     "actually finished. Lower is better."),
            "ESPN": st.column_config.NumberColumn(
                "ESPN", format="%.1f",
                help="Same, for ESPN's published preseason ranking."),
            "Closer": st.column_config.TextColumn(
                "Closer", help="Who landed nearer the real finish. A gap "
                               "under half a rank place is called even."),
        },
    )

    # Quoted in within-position places, the same scale the edge is scored on.
    # Pairing the edge with the two OVERALL ranks reads as though a 46-place
    # gap on the published boards produced a 17-place edge, which is two
    # different rulers in one sentence.
    _b, _w = versus["best"], versus["worst"]
    st.caption(
        f"Best call against consensus: **{_b['player']}** — ESPN had him "
        f"{_b['pos']}{_b['espn_pos']}, we had him {_b['pos']}{_b['our_pos']}, "
        f"and he is finishing {_b['pos']}{_b['act_pos']}, so the board landed "
        f"{_b['edge']} places closer. Worst: **{_w['player']}** — ESPN "
        f"{_w['pos']}{_w['espn_pos']}, us {_w['pos']}{_w['our_pos']}, finishing "
        f"{_w['pos']}{_w['act_pos']}, where ESPN was {abs(_w['edge'])} places "
        f"closer than we were."
    )

    st.caption(
        f"Measured **within each position** and on points per game. Within "
        f"position because `espn_overall` is a draft-value order that prices in "
        f"positional scarcity while ours is raw projected points — compared "
        f"across the whole board that convention gap alone swamps the signal "
        f"and every quarterback looks like a genius call. On points per game "
        f"because a torn ACL is not evidence that either ranking misread "
        f"anybody. Players ESPN never listed are not counted: there is no "
        f"consensus to beat. **Read the record and the averages together** — "
        f"{versus['wins']} wins against {versus['losses']} losses, at "
        f"{versus['mean_edge']:+.2f} places a player, is a coin flip, and a "
        f"board that is level with consensus overall is adding its value "
        f"somewhere narrower than the whole board."
    )

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════════════════
# Folded away, not deleted. Both of these answer "why", which is the question
# after "how badly" — and each one costs a paragraph to read properly, so
# inline they pushed every player name below the fold and the page opened on
# methodology instead of on results.

st.markdown("### Diagnostics")

# ── Why the points went missing ──────────────────────────────────────────────
# The most useful number this dataset produces, and the one the player table
# cannot show because it is a property of the board as a whole. An exact
# decomposition: see miss_sources(). Availability is the part a projection
# engine has almost no claim to forecast; rate is the only part that should
# drive changes to the model.

with st.expander("Why the points went missing — unavailability vs bad projections"):
    if not _ms or _ms.get("avail_share") is None:
        st.caption("Not enough of the season is in to split the shortfall yet.")
    else:
        _avail_pct, _rate_pct = _avail_share * 100, (1 - _avail_share) * 100

        st.markdown(f"""
<div style="margin:4px 0 10px;">
  <div style="display:flex;height:34px;border-radius:6px;overflow:hidden;
              font-weight:700;font-size:0.84rem;color:#0b1220;">
    <div style="width:{_avail_pct:.1f}%;background:#fbbf24;display:flex;
                align-items:center;justify-content:center;">
      {_avail_pct:.0f}% games missed</div>
    <div style="width:{_rate_pct:.1f}%;background:#60a5fa;display:flex;
                align-items:center;justify-content:center;">
      {_rate_pct:.0f}% rate</div>
  </div>
  <div style="display:flex;margin-top:6px;font-size:0.78rem;color:#94a3b8;">
    <div style="width:{_avail_pct:.1f}%;text-align:center;">
      {_ms['avail_pts']:,.0f} pts</div>
    <div style="width:{_rate_pct:.1f}%;text-align:center;">
      {_ms['rate_pts']:,.0f} pts</div>
  </div>
</div>""", unsafe_allow_html=True)

        st.caption(
            f"Of the **{_ms['shortfall']:,.0f} projected points** the board's top "
            f"{_ms['top_n']} have not delivered, **{_avail_pct:.0f}% is players not "
            f"being on the field** and only **{_rate_pct:.0f}% is the engine being "
            f"wrong about a player who was**. The split is an identity, not an "
            f"estimate: expected-by-now minus actual equals "
            f"`pred_ppg × games_missed` plus `(pred_ppg − actual_ppg) × games`. "
            f"Read it as a verdict on *what to fix* — this board is a decent rate "
            f"projector and a poor availability projector, so the leverage for next "
            f"year is in games-played modelling, not in scoring rates. "
            f"{_ms['full_attendance']} of the {_ms['n']} played every game their own "
            f"team played; {_ms['missed_3plus']} missed three or more."
        )

# ── Where the rate error lives ───────────────────────────────────────────────
# One global bias figure hides that the error is not one number. These are
# ~20 cells, so a table beats a chart: it does not imply precision that a
# median over six players does not have, and the counts stay visible.

_bias_expander = st.expander("Where the rate error lives — by position and round")
_bg = bias_grid(card)
_med = (_bg.pivot(index="tier", columns="pos", values="median_ppg_delta")
           .reindex(index=list(TIER_ORDER), columns=list(POS_ORDER))
           .apply(pd.to_numeric, errors="coerce"))
_cnt = (_bg.pivot(index="tier", columns="pos", values="n")
           .reindex(index=list(TIER_ORDER), columns=list(POS_ORDER)))

def _bias_color(v) -> str:
    """Red for optimistic, green for pessimistic, in discrete bands.

    Bands rather than a continuous gradient on purpose: a smooth ramp reads as
    though -1.9 and -2.1 are meaningfully different, and over a median of six
    players they are not. Also keeps this matplotlib-free.
    """
    if pd.isna(v):
        return "color:#475569;"
    mag = min(abs(float(v)) / 3.0, 1.0)
    if mag < 0.25:                      # inside half a point/game — call it even
        return "background-color:#1e293b;color:#cbd5e1;"
    shade = "#7f1d1d" if mag > 0.66 else "#b91c1c" if mag > 0.4 else "#7c2d12"
    if v > 0:
        shade = "#14532d" if mag > 0.66 else "#15803d" if mag > 0.4 else "#166534"
    return f"background-color:{shade};color:#f8fafc;font-weight:600;"


with _bias_expander:
    if _med.isna().all().all():
        st.caption("Not enough players with "
                   f"{MIN_RATE_GAMES}+ games to break the error down yet.")
    else:
        # Rendered as text rather than as numbers with a Styler.format:
        # st.dataframe serialises a missing number itself and shows it as
        # "None", which is louder than the cells that have a finding in them.
        # The colours still come from the numeric frame, by position, so the
        # text and the shading cannot drift apart.
        # Elementwise via Series.map rather than DataFrame.applymap/.map:
        # applymap is gone in pandas 3 (which Streamlit Cloud is on) and
        # DataFrame.map does not exist before 2.1 (which the local venv is on).
        # Series.map is the one spelling that works in both.
        def _cells(frame, fn):
            return frame.apply(lambda col: col.map(fn))

        _txt = _cells(_med, lambda v: "—" if pd.isna(v) else f"{v:+.2f}")
        _sty = _txt.style.apply(lambda _: _cells(_med, _bias_color), axis=None)
        # Not stretched to the container: four columns spread across the full
        # page width would put the QB and the TE medians a foot apart, and
        # reading across a row is the whole point of the grid.
        st.dataframe(
            _sty,
            use_container_width=False,
            column_config={p: st.column_config.Column(
                p, width="small", help="players graded: " + ", ".join(
                    f"{t} n={int(_cnt.loc[t, p])}" for t in TIER_ORDER
                    if pd.notna(_cnt.loc[t, p]))) for p in POS_ORDER},
        )
        # Every claim below is read off the grid at render time. It used to be
        # a sentence someone typed after looking at it once, and it had drifted
        # into asserting the opposite of the data: by week 13 it still said QB
        # rate was near-unbiased when QB was the most biased row on the board.
        _bf = bias_findings(_bg)
        _finding = ""
        if _bf:
            _opt = _bf["optimistic"]
            if _opt:
                _opt_txt = " and ".join(filter(None, [
                    ", ".join(_opt[:-1]), _opt[-1]])) if len(_opt) > 1 else _opt[0]
                _finding += (
                    f"**{_opt_txt}** {'is' if len(_opt) == 1 else 'are'} "
                    f"optimistic in every round with enough players to show — "
                    f"that is a curve to flatten, not noise. ")
            _finding += (
                f"The largest errors sit at **{_bf['most_biased']}** "
                f"({_bf['pos_bias'][_bf['most_biased']]:.2f} points/game of "
                f"median error on average, the biggest of the four), and by "
                f"round they are worst in **{_bf['worst_tier']}** and smallest "
                f"in **{_bf['best_tier']}**.")

        st.caption(
            f"Median points-per-game error, players with {MIN_RATE_GAMES}+ games. "
            f"**Negative (red) = the board was optimistic**; positive (green) = it "
            f"was too low. Cells with fewer than {MIN_CELL} players are blank rather "
            f"than shown, because a median over one player is that player. "
            + _finding
        )

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# THE BOARD, PLAYER BY PLAYER
# ══════════════════════════════════════════════════════════════════════════════
# Every column, every player, and the only part of the page with controls on
# it. The three below only affect this table: everything above — the verdict
# tiles, the ESPN comparison, the shortfall split, the bias grid — is computed
# on the whole board, so filtering to RB here does not quietly restate the
# page's verdicts on a sample of one position.

st.markdown("### The board, player by player")

DRAFTABLE, WHOLE = "Draftable (top 150)", "Whole board"

# "Needs a note" is a worklist, not a standing view: with every gap explained it
# is a permanently empty tab. It comes back by itself the week a new miss shows
# up unexplained, and leads when it does, because that is work waiting to be
# done.
# Ordered so the ESPN question leads. "Biggest finds" used to sit here and it
# was the wrong organising idea: it ranked the board against its own projection,
# so a player consensus had thirty places higher than we did still landed in a
# column captioned as a discovery. Whether a call beat ESPN and whether the
# board was calibrated are two different questions, and the view names now say
# which one is on screen.
BEAT, LOST = "We beat ESPN", "ESPN beat us"
OVER, UNDER = "Over-projected", "Under-projected"
_views = [BEAT, LOST, OVER, UNDER, "Full board"]
if summary["unexplained"] > 0:
    _views.insert(0, "Needs a note")
    st.caption(
        f"⚠️ **{summary['unexplained']} unexplained** — top-{NOTABLE_RANK} players "
        f"who finished {NOTABLE_DELTA}+ places from where the board had them with "
        f"nobody having written down why. They lead the view list below."
    )
VIEW_DEFAULT = _views[0]

_c1, _c2, _c3 = st.columns([5.2, 2.0, 2.4])
with _c1:
    view = st.segmented_control(
        "View", _views, default=VIEW_DEFAULT, key="rc_view",
        help="The first two rank the board against ESPN's — players we called "
             "better, and players we called worse. The next two rank it against "
             "its own projection, which is a calibration check and not a claim "
             "that anybody was found: being under-projected on a player ESPN "
             "had higher is our error, not our discovery.") or VIEW_DEFAULT
with _c2:
    sel_pos = st.segmented_control(
        "Position", ["All", *POS_ORDER], default="All", key="rc_pos",
        help="Filters this table only.") or "All"
with _c3:
    # Scoped separately for the two views, and with opposite defaults, because
    # they are asking opposite questions. A miss matters most among players we
    # actually told someone to draft; a find is usually someone the board
    # buried, so capping it to the draftable range would hide the whole point.
    if view == OVER:
        sel_scope = st.segmented_control(
            "Scope", [DRAFTABLE, WHOLE], default=DRAFTABLE, key="rc_scope_miss",
            help="Draftable answers 'what did the engine get wrong about players "
                 "we actually rated'.") or DRAFTABLE
    elif view == UNDER:
        sel_scope = st.segmented_control(
            "Scope", [WHOLE, DRAFTABLE], default=WHOLE, key="rc_scope_find",
            help="Whole board is the point here — the biggest under-projections "
                 "are normally players the board ranked too low to draft.") or WHOLE
    elif view in (BEAT, LOST):
        sel_scope = st.segmented_control(
            "Scope", [WHOLE, DRAFTABLE], default=WHOLE, key="rc_scope_edge",
            help="Scopes by OUR rank. ESPN only published ~182 players, so the "
                 "whole board here is already close to the draftable range.") or WHOLE
    else:
        sel_scope = DRAFTABLE

if sel_pos != "All":
    card = card[card["pos"] == sel_pos]

if view == "Needs a note":
    shown = needs_note(card)
    blurb = (f"Players the board put inside the top {NOTABLE_RANK} who finished "
             f"{NOTABLE_DELTA}+ places away from it, with nothing written down yet. "
             f"Each one is a lesson the model cannot learn until the reason is "
             f"recorded — an injury, a suspension and a backfield that turned into a "
             f"committee all look like the same low total here.")
elif view in (BEAT, LOST):
    _cap = 150 if sel_scope.startswith("Draftable") else None
    shown = edge_outliers(card, direction="win" if view == BEAT else "loss",
                          max_rank=_cap)
    _scope_txt = (f"our projected top {_cap}" if _cap else "whole board")
    if view == BEAT:
        blurb = (
            f"The calls that **paid**. Every row is a player our board placed "
            f"closer to where he actually finished than ESPN did, ranked by how "
            f"many places closer. This is the list that answers 'did I beat "
            f"consensus', and it is the one to read before taking credit for "
            f"anybody — unlike Under-projected, it is measured against somebody "
            f"else's board rather than against our own guess. Scored within "
            f"position on points per game, so positional convention and injuries "
            f"cannot flatter it. {MIN_RATE_GAMES}+ games, {_scope_txt}.")
    else:
        blurb = (
            f"The calls that **cost**. ESPN placed these players closer to their "
            f"actual finish than we did, ranked by how many places we lost by. "
            f"These are the rows that should drive the next version of the "
            f"engine: a big shortfall here is not bad luck, it is a player the "
            f"market read correctly and the model did not. Scored within "
            f"position on points per game. {MIN_RATE_GAMES}+ games, "
            f"{_scope_txt}.")
elif view in (OVER, UNDER):
    _cap = 150 if sel_scope.startswith("Draftable") else None
    shown = rate_outliers(card, direction="find" if view == UNDER else "miss",
                          max_rank=_cap)
    _scope_txt = (f"projected top {_cap}" if _cap else "whole board")
    if view == UNDER:
        blurb = (
            f"Players the board was too **low** on — they out-scored their "
            f"projected rate. A calibration check, measured against our own "
            f"projection and nothing else, so it is **not** a list of players "
            f"the board found: where consensus had him higher than we did, the "
            f"find was theirs and the error was ours. The **Beat ESPN by** "
            f"column tells you which, and the *We beat ESPN* view is the honest "
            f"version of this question. Ranked by points-per-game surplus. "
            f"{MIN_RATE_GAMES}+ games, {_scope_txt}.")
    else:
        blurb = (
            f"Players the board was too **high** on — they scored below their "
            f"projected rate, which is the error that actually costs a pick. "
            f"Ranked by points-per-game shortfall, not by rank delta: rank delta "
            f"is mechanically huge at the bottom of the board (a player projected "
            f"300th who plays at all leaps a hundred places), so sorting by it "
            f"fills the view with backups who did nothing surprising. "
            f"{MIN_RATE_GAMES}+ games, {_scope_txt}.")
else:
    shown = card.sort_values("proj_rank")
    blurb = "The full frozen board in its published order."

st.markdown(f"**{view}**")
st.caption(blurb)

if shown.empty:
    st.success("Nothing here — every notable gap has a note on it.", icon="✅")
else:
    # Text, not a NumberColumn: st.dataframe renders a missing number as the
    # literal "None" whatever the dtype, and a blank here is common and
    # meaningful (ESPN never ranked him), so it must not shout.
    _edge_col = [UNRANKED_MARK if pd.isna(v) else f"{int(v):+d}"
                 for v in shown["espn_edge"]]

    def _pos_rank(col: str) -> list[str]:
        """Within-position rank as "RB27" — the scale the edge is scored on."""
        return [UNRANKED_MARK if pd.isna(v) else f"{p}{int(v)}"
                for p, v in zip(shown["pos"], shown[col])]

    if view in (BEAT, LOST):
        # The edge's own inputs, and NOT the overall ESPN/Proj/Actual trio.
        # Showing both sets side by side is what made a correct edge look
        # broken: RJ Harvey read ESPN 129, Proj 102, Actual 161 — from which
        # ESPN is plainly closer — beside a +10 saying we were. The overall
        # actual is banked points over six games played; the edge is per game
        # within RB, where it is 37 vs 27 against a finish of 24. Both true,
        # neither checkable against the other. These three columns subtract
        # to the fourth in front of the reader.
        _ranks = {
            "ESPN had": _pos_rank("espn_pos"),
            "We had": _pos_rank("our_pos"),
            "Finished": _pos_rank("act_pos"),
            "Beat ESPN by": _edge_col,
        }
    else:
        _ranks = {
            # ESPN first, so the row reads consensus -> us -> what happened.
            "ESPN": rank_display(shown["espn_overall"]),
            "Proj": rank_display(shown["proj_rank"]),
            "Actual": rank_display(shown["actual_rank"]),
            "Δ": shown["rank_delta"],
            "PPG Rk": rank_display(shown["ppg_rank"]),
            "Beat ESPN by": _edge_col,
        }

    disp = pd.DataFrame({
        "Player": shown["player"],
        "Pos": shown["pos"],
        "Team": shown["team"],
        **_ranks,
        "Proj PPG": shown["pred_ppg"],
        "Act PPG": shown["actual_ppg"],
        # Against HIS OWN team's games, not the league maximum — byes do not
        # land in the same week for everybody, so "10 of 11" for a healthy
        # player on a team that has had its bye would read as a missed game.
        "G": [f"{g} of {t:.0f}" if pd.notna(t) else f"{g} of ?"
              for g, t in zip(shown["games"], shown["team_games"])],
        "Pts": shown["actual_pts"],
        "Pace": shown["pace_pts"],
        "Status": shown["status"].replace("", "—"),
        "Note": shown["note"],
    })

    st.dataframe(
        disp, use_container_width=True, hide_index=True, height=560,
        column_config={
            "ESPN":   st.column_config.TextColumn("ESPN", help=(
                "ESPN's published preseason overall rank, as frozen. Context "
                "only — it is NOT on the same scale as Proj. ESPN ranked ~182 "
                "players and ours ranks 372, and theirs is a draft-value order "
                "that prices in positional scarcity while ours is raw projected "
                "points. That alone pushes QBs far down the ESPN column, so a QB "
                "gap of 60 places is mostly convention rather than disagreement. "
                "Compare within a position and it means something.")),
            "Beat ESPN by": st.column_config.TextColumn("Beat ESPN by", help=(
                "Rank places our board landed closer to his actual finish than "
                "ESPN did, measured WITHIN HIS POSITION and on points per game. "
                "Positive = disagreeing with consensus paid. Negative = ESPN "
                "read him better than we did. Within position on purpose: "
                "across the whole board the scarcity convention in ESPN's "
                "ordering swamps the signal and every QB looks like a genius "
                "call. In the two ESPN views the three columns to the left are "
                "the ones it is computed from, so it subtracts in front of you: "
                "|ESPN had − Finished| minus |We had − Finished|. Blank where "
                "ESPN never ranked him — there is no consensus to beat.")),
            "ESPN had": st.column_config.TextColumn("ESPN had", help=(
                "Where consensus had him WITHIN HIS POSITION, among the players "
                "both boards ranked who have played enough to grade. Not his "
                "overall ESPN rank: that is on a different scale to ours and "
                "comparing the two is what makes a real 2-place disagreement "
                "look like 28.")),
            "We had": st.column_config.TextColumn("We had", help=(
                "Where the frozen board had him within his position, over the "
                "same population as ESPN had.")),
            "Finished": st.column_config.TextColumn("Finished", help=(
                "Where he actually finished within his position, by points per "
                "game. Per game rather than banked points, so a player who was "
                "projected well and then got hurt does not read as a bad call "
                "— that is what the Over/Under-projected views and the G column "
                "are for.")),
            "Proj":   st.column_config.TextColumn("Proj", help="Rank on the frozen preseason board"),
            "Actual": st.column_config.TextColumn("Actual", help="Rank by points banked so far, among the same board players"),
            "Δ":      st.column_config.NumberColumn("Δ", help="Actual minus projected rank. Negative = beat the board.", format="%+d"),
            "PPG Rk": st.column_config.TextColumn("PPG Rk", help="Rank by points per game — availability held out"),
            "Proj PPG": st.column_config.NumberColumn("Proj PPG", format="%.1f"),
            "Act PPG":  st.column_config.NumberColumn("Act PPG", format="%.1f"),
            "G":      st.column_config.TextColumn("G", help="Games played of the games HIS team has played. Byes land in different weeks, so this is per-team rather than against the league maximum."),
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

_reading = ("Reading the table: a large **Δ** with a healthy **Act PPG** and a low "
            "**G** is an availability story and not a model error")
if not _avail_eg.empty:
    _e = _avail_eg.iloc[0]
    _reading += (
        f" — **{_e['player']}** is the clean example, projected "
        f"{float(_e['pred_ppg']):.1f} PPG and scoring "
        f"{float(_e['actual_ppg']):.1f}, {int(_e['rank_delta'])} places lower "
        f"only because he played {int(_e['games'])} of {int(_e['team_games'])}")
st.caption(
    _reading + ". A large Δ with **Act PPG well under Proj PPG** is the model "
    "actually being wrong, and those are the rows worth mining for next season."
)
