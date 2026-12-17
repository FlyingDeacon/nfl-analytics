import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px

from utils.styles import NFL_CSS, TEAM_COLORS, TEAM_CHART_COLORS, PLOTLY_LAYOUT
from utils.data_loader import load_weekly, load_teams, get_logo
from utils.nav import render_sidebar_nav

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
    if st.button("🔍 Search Individual Player", use_container_width=True, key="btn_player_search"):
        st.switch_page("pages/6_Player_Search.py")

weekly = load_weekly()
teams  = load_teams()

if weekly.empty:
    st.warning("No weekly player data found. Run load_nfl_data.py first.")
    st.stop()

# ── Sidebar ──────────────────────────────────────────────────────────────────
if "ps_v" not in st.session_state:
    st.session_state["ps_v"] = 0
_v = st.session_state["ps_v"]

seasons = sorted(weekly["season"].dropna().unique().astype(int), reverse=True)
sel_season = st.sidebar.selectbox("Season", seasons, key=f"ps_season_{_v}")
stat_type  = st.sidebar.radio("Stat Category", ["Passing", "Rushing", "Receiving"], key=f"ps_stat_{_v}")
top_n      = st.sidebar.slider("Show top N players", 5, 50, 20, key=f"ps_top_n_{_v}")

# Player autocomplete
name_col_detect = next((c for c in ["player_display_name", "player_name", "name"] if c in weekly.columns), None)
if name_col_detect:
    season_players = sorted(
        weekly[weekly["season"] == sel_season][name_col_detect].dropna().unique().tolist()
    )
    sel_player = st.sidebar.selectbox(
        "Search Player", ["All Players"] + season_players, key=f"ps_player_{_v}"
    )
else:
    sel_player = "All Players"

if st.sidebar.button("Reset Filters", key="ps_reset", use_container_width=True):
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
        ["🥇 #1", "🥈 #2", "🥉 #3"],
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
    for idx, (_, row) in enumerate(agg_df.iterrows()):
        url = get_logo(row[team_col], teams)
        if url:
            fig.add_layout_image(dict(
                source=url, xref="x", yref="y",
                x=idx, y=row[cfg["sort"]] + y_max * 0.01,
                sizex=0.8, sizey=logo_h,
                xanchor="center", yanchor="bottom", layer="above",
            ))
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


# ── QB EPA vs. the defense behind him ────────────────────────────────────────
def _qb_epa_section() -> None:
    import plotly.graph_objects as go
    from utils.qb_epa import qb_epa_vs_defense

    st.markdown("<br>", unsafe_allow_html=True)
    # segmented_control can be deselected (returns None), so fall back.
    VIEW_DEFAULT = "QB EPA vs defense"
    view = st.segmented_control(
        "Chart", ["QB EPA", "QB EPA vs defense"], default=VIEW_DEFAULT,
        key=f"ps_qb_view_{_v}", label_visibility="collapsed",
    ) or VIEW_DEFAULT
    with_def = view == VIEW_DEFAULT
    st.markdown(f"#### {sel_season} QB EPA" +
                (" — and what his defense gave back" if with_def else " per game"))

    qbs = qb_epa_vs_defense(weekly, sel_season)
    if qbs.empty:
        st.info("No regular-season games for this season yet.")
        return

    max_starts = int(qbs["starts"].max())
    c1, c2, _ = st.columns([1.4, 1.4, 2])
    with c1:
        min_starts = st.slider("Minimum starts", 1, max_starts,
                               max(1, round(max_starts * 0.4)),
                               key=f"ps_qb_min_starts_{_v}")
    sort_by = "QB EPA"
    if with_def:
        with c2:
            sort_by = st.radio("Rank by", ["QB EPA", "Net effect"], horizontal=True,
                               key=f"ps_qb_sort_{_v}")

    d = qbs[qbs["starts"] >= min_starts].copy()
    if d.empty:
        st.info("No QBs meet that many starts.")
        return
    d = d.sort_values("qb_epa_pg" if sort_by == "QB EPA" else "net_pg",
                      ascending=False).reset_index(drop=True)

    # Category key only (unique even for a QB traded mid-season); the axis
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

    custom = d[["player_display_name", "team", "starts", "qb_epa_pg", "qb_epa_per_db",
                "def_epa_pg", "def_rank", "net_pg", "rank"]].to_numpy()
    hover = ("<b>#%{customdata[8]} %{customdata[0]}</b> · %{customdata[1]}"
             " · %{customdata[2]} starts<br>"
             "QB EPA: <b>%{customdata[3]:+.1f}</b>/game (%{customdata[4]:+.3f}/dropback)")
    if with_def:
        hover += ("<br>Defense allowed: <b>%{customdata[5]:+.1f}</b>/game"
                  " (defense rank %{customdata[6]} of 32)<br>"
                  "Net: <b>%{customdata[7]:+.1f}</b>/game")
    hover += "<extra></extra>"

    q = d["qb_epa_pg"]
    # QB-only view: no defense, so nothing stacks on or hangs under the bar.
    def_val = -d["def_epa_pg"] if with_def else q * 0
    fills = [TEAM_CHART_COLORS.get(t, ("#4f46e5", "#1e1e2e"))[0] for t in d["team"]]
    trims = [TEAM_CHART_COLORS.get(t, ("#4f46e5", "#1e1e2e"))[1] for t in d["team"]]

    fig = go.Figure()
    fig.add_bar(
        x=d["key"], y=q, name="QB EPA / game",
        marker=dict(color=fills, line=dict(color=trims, width=2.5)),
        customdata=custom, hovertemplate=hover,
    )
    # Plotted as −allowed: a defense that gave up EPA pulls below zero (solid
    # grey); one that held offenses under zero stacks on top of the QB's bar
    # instead (hatched), so the two never read as the same thing. Bases are set
    # by hand (overlay, not plotly's "relative" stacking, which restarts a
    # trace with gaps from zero).
    if with_def:
        fig.add_bar(
            x=d["key"], y=def_val.where(def_val < 0), base=q.clip(upper=0),
            name="Defense gave back",
            marker=dict(color="#9aa0ae", opacity=0.55),
            customdata=custom, hovertemplate=hover,
        )
        fig.add_bar(
            x=d["key"], y=def_val.where(def_val >= 0), base=q.clip(lower=0),
            name="Defense added",
            marker=dict(color="rgba(154,160,174,0.15)", line=dict(color="#9aa0ae", width=1),
                        pattern=dict(shape="/", fgcolor="#9aa0ae", size=6)),
            customdata=custom, hovertemplate=hover,
        )
        fig.add_scatter(
            x=d["key"], y=d["net_pg"], mode="markers", name="Net effect",
            marker=dict(symbol="diamond", size=10, color="#1e1e2e",
                        line=dict(color="#ffffff", width=1.5)),
            customdata=custom, hovertemplate=hover,
        )

    # Fix the y range so a headshot + name fit above the tallest column. The
    # plot area is ~PLOT_PX tall; everything below is sized in those pixels.
    HEIGHT, M_TOP, M_BOT = 680, 70, 40
    PLOT_PX = HEIGHT - M_TOP - M_BOT
    SHOT_PX, NAME_PX = 36, 92
    tops = q.clip(lower=0) + def_val.clip(lower=0)
    bottoms = q.clip(upper=0) + def_val.clip(upper=0)
    lo = min(bottoms.min(), 0) * 1.08 - 0.5
    r = (SHOT_PX + NAME_PX + 14) / PLOT_PX
    hi = (max(tops.max(), 0) - r * lo) / (1 - r)
    unit = (hi - lo) / PLOT_PX          # data units per pixel

    for row, top in zip(d.itertuples(), tops):
        url = shots.get(row.player_id)
        if url:
            fig.add_layout_image(dict(
                source=_face(url), xref="x", yref="y", x=row.key, y=top + 8 * unit,
                sizex=0.95, sizey=SHOT_PX * unit, sizing="contain",
                xanchor="center", yanchor="bottom", layer="above",
            ))
        fig.add_annotation(
            x=row.key, y=top, yshift=SHOT_PX + 11, showarrow=False,
            text=(f"<b>{row.last}</b>" if row.player_display_name == sel_player
                  else row.last),
            textangle=-90, xanchor="center", yanchor="bottom",
            font=dict(size=11, color="#1e1e2e"),
        )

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
        **layout, barmode="overlay", height=HEIGHT, bargap=0.22,
        title=f"Ranked by {'QB EPA' if sort_by == 'QB EPA' else 'net effect'} per game"
              + ("" if with_def else " (passing + rushing)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        showlegend=with_def,
    )
    st.plotly_chart(fig, use_container_width=True)

    if with_def:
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
    else:
        st.caption(
            "Regular season, per game the QB started (the game he led his team in "
            "dropbacks). Each bar is the QB's own passing + rushing EPA: the expected "
            "points his plays added over what the down, distance and field position "
            "predicted. Hover for EPA per dropback. Switch to **QB EPA vs defense** to see "
            "what his defense gave back in the same games."
        )

    with st.expander("QB EPA table"):
        st.dataframe(
            d[["rank", "player_display_name", "team", "starts", "qb_epa_pg", "qb_epa_per_db"]
              + (["def_epa_pg", "def_rank", "net_pg"] if with_def else [])].rename(columns={
                "rank": "Rank", "player_display_name": "QB", "team": "Team",
                "starts": "Starts", "qb_epa_pg": "QB EPA/g", "qb_epa_per_db": "EPA/dropback",
                "def_epa_pg": "Def EPA allowed/g", "def_rank": "Def rank",
                "net_pg": "Net/g"}).round({"QB EPA/g": 2, "EPA/dropback": 3,
                                           "Def EPA allowed/g": 2, "Net/g": 2}),
            hide_index=True, use_container_width=True,
        )


if stat_type == "Passing":
    _qb_epa_section()
