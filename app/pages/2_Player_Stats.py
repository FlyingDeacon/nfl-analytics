import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px

from utils.styles import NFL_CSS, TEAM_COLORS, TEAM_CHART_COLORS, PLOTLY_LAYOUT
from utils.data_loader import load_weekly, load_teams, get_logo
from utils.nav import render_sidebar_nav
from utils.filters import filter_bar

st.set_page_config(page_title="Player Stats · NFL", page_icon="🏃", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)

# ── Sidebar navigation ──────────────────────────────────────────────────────
render_sidebar_nav(current_page="2_Player_Stats")

st.markdown("""
<div class="nfl-page-header">
    <div class="icon">🏃</div>
    <div>
        <div class="title">Player Stats</div>
        <div class="subtitle">Season leaders in passing, rushing, and receiving</div>
    </div>
</div>
<div class="gold-rule"></div>
""", unsafe_allow_html=True)

# ── Quick actions ────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns([2, 0.5, 2])
with col1:
    if st.button("Search Individual Player", use_container_width=True, key="btn_player_search"):
        st.switch_page("pages/6_Player_Search.py")
with col3:
    if st.button("Historical Player Stats · MINT", use_container_width=True,
                 key="btn_hist_stats"):
        st.switch_page("pages/16_Historical_Player_Stats.py")

weekly = load_weekly()
teams  = load_teams()

if weekly.empty:
    st.warning("No weekly player data found. Run load_nfl_data.py first.")
    st.stop()

# ── Filters (on the page, in the filter bar) ─────────────────────────────────
if "ps_v" not in st.session_state:
    st.session_state["ps_v"] = 0
_v = st.session_state["ps_v"]

seasons = sorted(weekly["season"].dropna().unique().astype(int), reverse=True)
_fb = filter_bar("ps")
_f1, _f2, _f3 = _fb.columns([1, 1.4, 1.4], vertical_alignment="bottom")
_f4, _f5 = _fb.columns([2.6, 1], vertical_alignment="bottom")
sel_season = _f1.selectbox("Season", seasons, key=f"ps_season_{_v}")
stat_type  = _f2.radio("Stat Category", ["Passing", "Rushing", "Receiving"], key=f"ps_stat_{_v}", horizontal=True)
top_n      = _f3.slider("Show top N players", 5, 50, 20, key=f"ps_top_n_{_v}")

# Player autocomplete
name_col_detect = next((c for c in ["player_display_name", "player_name", "name"] if c in weekly.columns), None)
if name_col_detect:
    season_players = sorted(
        weekly[weekly["season"] == sel_season][name_col_detect].dropna().unique().tolist()
    )
    sel_player = _f4.selectbox(
        "Search Player", ["All Players"] + season_players, key=f"ps_player_{_v}"
    )
else:
    sel_player = "All Players"

if _f5.button("Reset Filters", key="ps_reset", use_container_width=True):
    st.session_state["ps_v"] = _v + 1
    st.rerun()

df = weekly[weekly["season"] == sel_season].copy()

# Apply player filter
if sel_player != "All Players" and name_col_detect:
    df = df[df[name_col_detect] == sel_player]

# ── Aggregate season totals ───────────────────────────────────────────────────
STAT_CONFIG = {
    "Passing": {
        "cols":  ["passing_yards", "passing_tds", "interceptions", "attempts", "completions"],
        "sort":  "passing_yards",
        "label": "Passing Yards",
        "color": "#4f46e5",
    },
    "Rushing": {
        "cols":  ["rushing_yards", "rushing_tds", "carries"],
        "sort":  "rushing_yards",
        "label": "Rushing Yards",
        "color": "#10b981",
    },
    "Receiving": {
        "cols":  ["receiving_yards", "receiving_tds", "receptions", "targets"],
        "sort":  "receiving_yards",
        "label": "Receiving Yards",
        "color": "#f59e0b",
    },
}

cfg  = STAT_CONFIG[stat_type]
name_col  = next((c for c in ["player_display_name", "player_name", "name"] if c in df.columns), None)
team_col  = next((c for c in ["recent_team", "posteam", "team"] if c in df.columns), None)
pos_col   = next((c for c in ["position", "pos"] if c in df.columns), None)

avail_cols = [c for c in cfg["cols"] if c in df.columns]
if not avail_cols or name_col is None:
    st.error(f"Required columns not found in weekly data. Available: {list(df.columns[:20])}")
    st.stop()

group_cols = [name_col]
if team_col:  group_cols.append(team_col)
if pos_col:   group_cols.append(pos_col)

agg_df = (
    df.groupby(group_cols, as_index=False)[avail_cols]
    .sum()
    .sort_values(cfg["sort"], ascending=False)
    .head(top_n)
    .reset_index(drop=True)
)
agg_df.insert(0, "Rank", range(1, len(agg_df) + 1))

# ── Top stat cards ────────────────────────────────────────────────────────────
st.markdown(f"### {sel_season} {stat_type} Leaders")

if len(agg_df) >= 3:
    c1, c2, c3 = st.columns(3)
    for i, (col, label) in enumerate(zip(
        [c1, c2, c3],
        ["#1", "#2", "#3"],
    )):
        row = agg_df.iloc[i]
        player = row[name_col]
        team   = row[team_col] if team_col else "—"
        val    = int(row[cfg["sort"]])
        logo_html = ""
        url = get_logo(team, teams)
        if url:
            logo_html = f'<img src="{url}" width="40" style="margin:6px 0;">'
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="label">{label}</div>
                {logo_html}
                <div class="value" style="font-size:1.15rem;">{player}</div>
                <div class="sub">{team} &nbsp;·&nbsp; {val:,} {cfg["label"]}</div>
            </div>
            """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Bar chart ─────────────────────────────────────────────────────────────────
st.markdown(f"#### Top {top_n} by {cfg['label']}")

bar_colors = [TEAM_COLORS.get(row.get(team_col, ""), cfg["color"])
              for _, row in agg_df.iterrows()]

fig = px.bar(
    agg_df, x=name_col, y=cfg["sort"],
    color_discrete_sequence=[cfg["color"]],
    hover_data=avail_cols,
)
fig.update_traces(marker_color=bar_colors)

y_max = agg_df[cfg["sort"]].max()
logo_h = y_max * 0.13
fig.update_layout(
    **PLOTLY_LAYOUT,
    title=f"{sel_season} {stat_type} Leaders — {cfg['label']}",
    xaxis_title="Player", yaxis_title=cfg["label"],
    showlegend=False,
    xaxis_tickangle=-35,
    yaxis_range=[0, y_max * 1.22],
)
if team_col:
    # Logos all at once: one add_layout_image per bar re-checks the layout each time.
    logos = []
    for idx, (_, row) in enumerate(agg_df.iterrows()):
        url = get_logo(row[team_col], teams)
        if url:
            logos.append(dict(
                source=url, xref="x", yref="y",
                x=idx, y=row[cfg["sort"]] + y_max * 0.01,
                sizex=0.8, sizey=logo_h,
                xanchor="center", yanchor="bottom", layer="above",
            ))
    fig.update_layout(images=list(fig.layout.images) + logos)
st.plotly_chart(fig, use_container_width=True)

# ── Full table ────────────────────────────────────────────────────────────────
st.markdown("#### Full Leaderboard")
display_cols = ["Rank", name_col] + ([team_col] if team_col else []) + \
               ([pos_col] if pos_col else []) + avail_cols
st.dataframe(
    agg_df[display_cols].rename(columns={
        name_col: "Player",
        team_col: "Team",
        pos_col:  "Pos",
    }),
    hide_index=True,
    use_container_width=True,
)


# ── EPA per game: QBs (vs. their defense) and RBs (rushing vs. receiving) ───
def _epa_section() -> None:
    import plotly.graph_objects as go
    from utils.qb_epa import qb_epa_vs_defense, skill_epa

    st.markdown("<br>", unsafe_allow_html=True)

    # Each view is plain (one bar) or a split: a second component stacked on
    # (or hung under) the main bar, with a ◆ at the sum. "def" splits against
    # the player's own defense; "rr" splits an RB into rushing and receiving
    # (WRs and TEs get no such split: their rushing is a few gadget plays).
    VIEWS = {"QB": {"QB EPA": "plain", "QB EPA vs defense": "def"},
             "RB": {"RB EPA": "plain", "Rushing vs receiving": "rr",
                    "RB EPA vs defense": "def"},
             "WR": {"WR EPA": "plain", "WR EPA vs defense": "def"},
             "TE": {"TE EPA": "plain", "TE EPA vs defense": "def"}}
    VIEW_DEFAULT = {"QB": "QB EPA vs defense", "RB": "RB EPA",
                    "WR": "WR EPA", "TE": "TE EPA"}
    # Volume floor per game played that keeps each chart to real starters:
    # (column, label, per-game default).
    MIN_VOLUME = {"RB": ("carries", "Minimum carries", 7),
                  "WR": ("targets", "Minimum targets", 5),
                  "TE": ("targets", "Minimum targets", 3.5)}
    # segmented_control can be deselected (returns None), so each falls back.
    pos_default = {"Rushing": "RB", "Receiving": "WR"}.get(stat_type, "QB")
    cp, cv = st.columns([1.6, 5])
    with cp:
        pos = st.segmented_control(
            "Position", list(VIEWS), default=pos_default,
            key=f"ps_epa_pos_{stat_type}_{_v}", label_visibility="collapsed",
        ) or pos_default
    view_default = VIEW_DEFAULT[pos]
    with cv:
        view = st.segmented_control(
            "Chart", list(VIEWS[pos]), default=view_default,
            key=f"ps_epa_view_{pos}_{_v}", label_visibility="collapsed",
        ) or view_default
    mode = VIEWS[pos][view]
    split = mode != "plain"

    st.markdown(f"#### {sel_season} {pos} EPA" + {
        "plain": " per game", "def": " — and what his defense gave back",
        "rr": " — rushing vs. receiving"}[mode])
    base = (qb_epa_vs_defense(weekly, sel_season) if pos == "QB"
            else skill_epa(weekly, sel_season, pos))
    if base.empty:
        st.info("No regular-season games for this season yet.")
        return

    c1, c2, _ = st.columns([1.4, 1.6, 1.8])
    if pos == "QB":
        max_starts = int(base["starts"].max())
        with c1:
            min_starts = st.slider("Minimum starts", 1, max_starts,
                                   max(1, round(max_starts * 0.4)),
                                   key=f"ps_qb_min_starts_{_v}")
        d = base[base["starts"] >= min_starts].copy()
        sort_col = "qb_epa_pg"
        if mode == "def":
            with c2:
                if st.radio("Rank by", ["QB EPA", "Net effect"], horizontal=True,
                            key=f"ps_qb_sort_{_v}") == "Net effect":
                    sort_col = "net_pg"
    else:
        vol_col, vol_label, per_game = MIN_VOLUME[pos]
        max_vol = int(base[vol_col].max())
        with c1:
            min_vol = st.slider(vol_label, 1, max_vol,
                                min(max_vol, max(1, round(base["games"].max() * per_game))),
                                key=f"ps_{pos.lower()}_min_vol_{_v}")
        d = base[base[vol_col] >= min_vol].copy()
        sort_col = "epa_pg"
        if mode == "def":
            with c2:
                if st.radio("Rank by", [f"{pos} EPA", "Net effect"], horizontal=True,
                            key=f"ps_{pos.lower()}_def_sort_{_v}") == "Net effect":
                    sort_col = "net_pg"
        elif mode == "rr":
            with c2:
                sort_col = {"Total": "epa_pg", "Rushing": "rush_epa_pg",
                            "Receiving": "rec_epa_pg"}[
                    st.radio("Rank by", ["Total", "Rushing", "Receiving"], horizontal=True,
                             key=f"ps_rb_sort_{_v}")]
    if d.empty:
        st.info(f"No {pos}s meet that minimum.")
        return
    d = d.sort_values(sort_col, ascending=False).reset_index(drop=True)

    # Category key only (unique even for a player traded mid-season); the axis
    # itself shows the rank, and the name sits on the column.
    d["key"] = d["player_id"].astype(str) + "|" + d["team"]
    d["rank"] = range(1, len(d) + 1)
    d["last"] = [" ".join(str(n).split()[1:]) or str(n) for n in d["player_display_name"]]

    # Headshots: this season's own photo from weekly.csv, else the current
    # roster file (rookies / 2026 players who changed photos).
    season_rows = weekly[weekly["season"] == sel_season]
    shots = {}
    if "headshot_url" in season_rows.columns:
        shots = (season_rows.dropna(subset=["headshot_url"])
                 .groupby("player_id")["headshot_url"].last().to_dict())
    hs_path = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "headshots.csv"
    if hs_path.exists():
        for gid, url in pd.read_csv(hs_path, usecols=["gsis_id", "headshot_url"]) \
                          .dropna().itertuples(index=False):
            shots.setdefault(gid, url)

    def _face(url: str) -> str:
        # nfl.com photos are 3400×2450 PNGs (~5 MB) that are mostly backdrop;
        # its image CDN can crop to the face and shrink to ~8 KB instead.
        return url.replace("/f_auto,q_auto/", "/f_png,q_auto,c_thumb,g_face,w_96,h_96/")

    fills = [TEAM_CHART_COLORS.get(t, ("#4f46e5", "#1e1e2e"))[0] for t in d["team"]]
    trims = [TEAM_CHART_COLORS.get(t, ("#4f46e5", "#1e1e2e"))[1] for t in d["team"]]

    # ── Per-position series, hover, styles ──
    def_hover = ("<br>Defense allowed: <b>%{customdata[D]:+.1f}</b>/game"
                 " (defense rank %{customdata[R]} of 32)<br>"
                 "Net: <b>%{customdata[N]:+.1f}</b>/game")
    if pos == "QB":
        custom = d[["player_display_name", "team", "starts", "qb_epa_pg", "qb_epa_per_db",
                    "def_epa_pg", "def_rank", "net_pg", "rank"]].to_numpy()
        hover = ("<b>#%{customdata[8]} %{customdata[0]}</b> · %{customdata[1]}"
                 " · %{customdata[2]} starts<br>"
                 "QB EPA: <b>%{customdata[3]:+.1f}</b>/game (%{customdata[4]:+.3f}/dropback)")
        def_hover = def_hover.replace("[D]", "[5]").replace("[R]", "[6]").replace("[N]", "[7]")
        main, main_name = d["qb_epa_pg"], "QB EPA / game"
        title = (f"Ranked by {'net effect' if sort_col == 'net_pg' else 'QB EPA'} per game"
                 + ("" if split else " (passing + rushing)"))
    else:
        custom = d[["player_display_name", "team", "games", "carries", "targets",
                    "epa_pg", "epa_per_touch", "rush_epa_pg", "rec_epa_pg", "rank",
                    "def_epa_pg", "def_rank", "net_pg", "receptions"]].to_numpy()
        hover = ("<b>#%{customdata[9]} %{customdata[0]}</b> · %{customdata[1]}"
                 " · %{customdata[2]} games<br>")
        if pos == "RB":
            hover += ("%{customdata[3]:.0f} carries · %{customdata[4]:.0f} targets<br>"
                      "RB EPA: <b>%{customdata[5]:+.1f}</b>/game"
                      " (%{customdata[6]:+.3f}/touch)<br>"
                      "Rushing %{customdata[7]:+.1f} · Receiving %{customdata[8]:+.1f} per game")
        else:
            hover += (f"%{{customdata[4]:.0f}} targets · %{{customdata[13]:.0f}} catches<br>"
                      f"{pos} EPA: <b>%{{customdata[5]:+.1f}}</b>/game"
                      " (%{customdata[6]:+.3f}/touch)<br>"
                      "Receiving %{customdata[8]:+.1f} · Rushing %{customdata[7]:+.1f} per game")
        def_hover = def_hover.replace("[D]", "[10]").replace("[R]", "[11]").replace("[N]", "[12]")
        if mode == "rr":
            main, main_name = d["rush_epa_pg"], "Rushing EPA / game"
            second, total, total_name = d["rec_epa_pg"], d["epa_pg"], "Total"
            # Receiving is the same team colour, lighter and dotted, so each
            # column still reads as one player; it rides on top when positive,
            # under when not.
            rec_marker = dict(color=fills, opacity=0.45, line=dict(color=fills, width=1),
                              pattern=dict(shape=".", fgcolor=fills, size=5, solidity=0.5))
            neg_name = pos_name = "Receiving EPA / game"
            neg_marker = pos_marker = rec_marker
        else:
            main, main_name = d["epa_pg"], f"{pos} EPA / game"
        label = {"epa_pg": f"{pos} EPA", "rush_epa_pg": "rushing EPA",
                 "rec_epa_pg": "receiving EPA", "net_pg": "net effect"}[sort_col]
        what = " (rushing + receiving)" if pos == "RB" else " (receiving + rushing)"
        title = f"Ranked by {label} per game" + ("" if split else what)

    if mode == "def":
        hover += def_hover
        # Plotted as −allowed: a defense that gave up EPA pulls below zero
        # (solid grey); one that held offenses under zero stacks on top of the
        # player's bar instead (hatched), so the two never read as the same thing.
        second, total, total_name = -d["def_epa_pg"], d["net_pg"], "Net effect"
        neg_name, neg_marker = "Defense gave back", dict(color="#9aa0ae", opacity=0.55)
        pos_name, pos_marker = "Defense added", dict(
            color="rgba(154,160,174,0.15)", line=dict(color="#9aa0ae", width=1),
            pattern=dict(shape="/", fgcolor="#9aa0ae", size=6))
    hover += "<extra></extra>"

    if not split:
        second = main * 0          # nothing stacks on or hangs under the bar

    fig = go.Figure()
    fig.add_bar(
        x=d["key"], y=main, name=main_name,
        marker=dict(color=fills, line=dict(color=trims, width=2.5)),
        customdata=custom, hovertemplate=hover,
    )
    if split:
        # Bases are set by hand (overlay, not plotly's "relative" stacking,
        # which restarts a trace with gaps from zero).
        same_style = neg_name == pos_name
        fig.add_bar(
            x=d["key"], y=second.where(second < 0), base=main.clip(upper=0),
            name=neg_name, marker=neg_marker, legendgroup=neg_name,
            customdata=custom, hovertemplate=hover,
        )
        fig.add_bar(
            x=d["key"], y=second.where(second >= 0), base=main.clip(lower=0),
            name=pos_name, marker=pos_marker, legendgroup=pos_name,
            showlegend=not same_style,
            customdata=custom, hovertemplate=hover,
        )
        fig.add_scatter(
            x=d["key"], y=total, mode="markers", name=total_name,
            marker=dict(symbol="diamond", size=10, color="#1e1e2e",
                        line=dict(color="#ffffff", width=1.5)),
            customdata=custom, hovertemplate=hover,
        )

    # Fix the y range so a headshot + name fit above the tallest column. The
    # plot area is ~PLOT_PX tall; everything below is sized in those pixels.
    HEIGHT, M_TOP, M_BOT = 680, 70, 40
    PLOT_PX = HEIGHT - M_TOP - M_BOT
    SHOT_PX, NAME_PX = 36, 92
    tops = main.clip(lower=0) + second.clip(lower=0)
    bottoms = main.clip(upper=0) + second.clip(upper=0)
    span = max(tops.max(), 0) - min(bottoms.min(), 0)
    lo = min(bottoms.min(), 0) - 0.06 * span
    r = (SHOT_PX + NAME_PX + 14) / PLOT_PX
    hi = (max(tops.max(), 0) - r * lo) / (1 - r)
    unit = (hi - lo) / PLOT_PX          # data units per pixel

    # Headshots and names all at once: adding them one by one re-checks the
    # whole layout each time, which made this chart the page's slowest part.
    shots_img, names = [], []
    for row, top in zip(d.itertuples(), tops):
        url = shots.get(row.player_id)
        if url:
            shots_img.append(dict(
                source=_face(url), xref="x", yref="y", x=row.key, y=top + 8 * unit,
                sizex=0.95, sizey=SHOT_PX * unit, sizing="contain",
                xanchor="center", yanchor="bottom", layer="above",
            ))
        names.append(dict(
            x=row.key, y=top, yshift=SHOT_PX + 11, showarrow=False,
            text=(f"<b>{row.last}</b>" if row.player_display_name == sel_player
                  else row.last),
            textangle=-90, xanchor="center", yanchor="bottom",
            font=dict(size=11, color="#1e1e2e"),
        ))
    fig.update_layout(images=list(fig.layout.images) + shots_img,
                      annotations=list(fig.layout.annotations) + names)

    layout = dict(PLOTLY_LAYOUT)
    layout["yaxis"] = dict(PLOTLY_LAYOUT["yaxis"], zeroline=True,
                           zerolinecolor="#1e1e2e", zerolinewidth=1.5,
                           title="Expected points per game", range=[lo, hi])
    layout["xaxis"] = dict(PLOTLY_LAYOUT["xaxis"], title=None, tickangle=0,
                           tickmode="array", tickvals=d["key"].tolist(),
                           ticktext=[str(n) for n in d["rank"]],
                           tickfont=dict(size=10, color="#8a8fa3"))
    layout["margin"] = dict(l=20, r=20, t=M_TOP, b=M_BOT)
    fig.update_layout(
        **layout, barmode="overlay", height=HEIGHT, bargap=0.22, title=title,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        showlegend=split,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Caption + table ──
    if pos == "QB" and mode == "def":
        st.caption(
            "Regular season, per game the QB started (the game he led his team in "
            "dropbacks). **Bars above the line** are the QB's own passing + rushing EPA. "
            "**Grey bars below** are the EPA opposing offenses produced against his defense "
            "in those same games; where a defense held offenses under zero, it *added* "
            "value, and its hatched bar stacks on top of the QB's instead. The **◆** is the "
            "net: QB EPA minus what his defense allowed. Defense rank in the hover is over "
            "the team's whole season. Opposing EPA counts passing and rushing plays only, "
            "so it is a box-score defense measure, not play-by-play."
        )
    elif pos == "QB":
        st.caption(
            "Regular season, per game the QB started (the game he led his team in "
            "dropbacks). Each bar is the QB's own passing + rushing EPA: the expected "
            "points his plays added over what the down, distance and field position "
            "predicted. Hover for EPA per dropback. Switch to **QB EPA vs defense** to see "
            "what his defense gave back in the same games."
        )
    elif pos in ("WR", "TE") and mode == "def":
        st.caption(
            "Regular season, per game played (at least one target or carry). **Bars above "
            f"the line** are the {pos}'s own receiving + rushing EPA. **Grey bars below** are "
            "the EPA opposing offenses produced against his defense in those same games; "
            "where a defense held offenses under zero, its hatched bar stacks on top instead. "
            f"The **◆** is the net: {pos} EPA minus what his defense allowed. A pass catcher's "
            "own EPA is small next to a defense's, so the net leans on the defense; rank by "
            f"**{pos} EPA** to see the players themselves in order."
        )
    elif pos in ("WR", "TE"):
        st.caption(
            "Regular season, per game played (at least one target or carry). Each bar is "
            f"the {pos}'s receiving EPA plus the odd carry: the expected points his targets "
            "added over what the down, distance and field position predicted. Targets that "
            "fall incomplete or are intercepted count against him, so volume alone doesn't "
            f"carry a {pos} up this chart. Switch to **{pos} EPA vs defense** to see what his "
            "defense gave back in the same games."
        )
    elif mode == "def":
        st.caption(
            "Regular season, per game the back played (at least one carry or target). "
            "**Bars above the line** are his own rushing + receiving EPA. **Grey bars below** "
            "are the EPA opposing offenses produced against his defense in those same games; "
            "where a defense held offenses under zero, its hatched bar stacks on top instead. "
            "The **◆** is the net: RB EPA minus what his defense allowed. A back's own EPA "
            "is small next to a defense's, so the net mostly reflects the defense; rank by "
            "**RB EPA** to see the backs themselves in order."
        )
    elif mode == "rr":
        st.caption(
            "Regular season, per game with at least one carry or target. The **solid bar** "
            "is rushing EPA; the **lighter dotted bar** is receiving EPA, stacked on top "
            "when it added value and hung below when it cost some. The **◆** is the total. "
            "Rushing EPA runs negative for most backs (an average run loses expected "
            "points), so a back near zero on the ground is doing well, and receiving is "
            "where many make their value."
        )
    else:
        st.caption(
            "Regular season, per game with at least one carry or target. Each bar is the "
            "back's rushing + receiving EPA. Most backs sit below zero, because an average "
            "run loses expected points; a positive number is genuinely good. Hover for EPA "
            "per touch and the rushing/receiving split, or switch to **Rushing vs "
            "receiving** to see it on the chart."
        )

    if pos == "QB":
        cols = (["rank", "player_display_name", "team", "starts", "qb_epa_pg", "qb_epa_per_db"]
                + (["def_epa_pg", "def_rank", "net_pg"] if split else []))
    elif pos == "RB":
        cols = (["rank", "player_display_name", "team", "games", "carries", "targets",
                 "epa_pg", "epa_per_touch", "rush_epa_pg", "rec_epa_pg"]
                + (["def_epa_pg", "def_rank", "net_pg"] if mode == "def" else []))
    else:
        cols = (["rank", "player_display_name", "team", "games", "targets", "receptions",
                 "epa_pg", "epa_per_touch", "rec_epa_pg", "rush_epa_pg"]
                + (["def_epa_pg", "def_rank", "net_pg"] if mode == "def" else []))
    with st.expander(f"{pos} EPA table"):
        st.dataframe(
            d[cols].rename(columns={
                "rank": "Rank", "player_display_name": pos, "team": "Team",
                "starts": "Starts", "games": "Games", "carries": "Carries",
                "targets": "Targets", "receptions": "Catches", "qb_epa_pg": "QB EPA/g",
                "qb_epa_per_db": "EPA/dropback", "def_epa_pg": "Def EPA allowed/g",
                "def_rank": "Def rank", "net_pg": "Net/g", "epa_pg": f"{pos} EPA/g",
                "epa_per_touch": "EPA/touch", "rush_epa_pg": "Rush EPA/g",
                "rec_epa_pg": "Rec EPA/g"}).round({
                "QB EPA/g": 2, "EPA/dropback": 3, "Def EPA allowed/g": 2, "Net/g": 2,
                f"{pos} EPA/g": 2, "EPA/touch": 3, "Rush EPA/g": 2, "Rec EPA/g": 2}),
            hide_index=True, use_container_width=True,
        )


if stat_type in ("Passing", "Rushing", "Receiving"):
    _epa_section()
