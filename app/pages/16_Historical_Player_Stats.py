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
import plotly.graph_objects as go

from utils.styles import NFL_CSS, TEAM_COLORS, PLOTLY_LAYOUT
from utils.data_loader import load_weekly, load_schedules, get_base_dir, _file_mtime
from utils.nav import render_sidebar_nav
from utils.filters import filter_bar
from utils.mint import load_or_build, history_path, mint_input
from utils.awards import mvp_place, honors_icon, legend_icon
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
S_MTIME = _file_mtime(RAW / "schedules.csv")


@st.cache_data(show_spinner="Updating MINT for the latest games (about a minute)…")
def _mint(w_mtime: float, s_mtime: float, h_mtime: float, code_mtime: float):
    # Reads the saved data/derived/mint.parquet; refits only when weekly.csv or
    # schedules.csv has changed since it was written.
    return load_or_build(RAW, get_base_dir() / "data" / "derived",
                         load_weekly(w_mtime), load_schedules(s_mtime))


@st.cache_data(show_spinner=False)
def _faces(w_mtime: float) -> dict:
    w = load_weekly(w_mtime)
    hp = history_path(RAW)
    if hp.exists():          # 1999-2015 players are only in MINT's history file
        w = pd.concat([pd.read_parquet(hp, columns=["player_id", "season", "week", "headshot_url"]),
                       w[["player_id", "season", "week", "headshot_url"]]], ignore_index=True)
    if "headshot_url" not in w.columns:
        return {}
    s = (w.dropna(subset=["headshot_url"]).sort_values(["season", "week"])
         .groupby("player_id")["headshot_url"].last())
    # nfl.com's CDN crops to the face and shrinks the 5 MB original to a thumbnail.
    return s.str.replace("/f_auto,q_auto/", "/f_png,q_auto,c_thumb,g_face,w_96,h_96/",
                         regex=False).to_dict()


import utils.mint as _mint_mod
allm, info = _mint(W_MTIME, S_MTIME, _file_mtime(history_path(RAW)),
                   _file_mtime(Path(_mint_mod.__file__)))
if allm.empty:
    st.warning("No player data found. Run load_nfl_data.py first.")
    st.stop()

PPW = info["points_per_win"]
faces = _faces(W_MTIME)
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
w_all = load_weekly(W_MTIME)
cur_week = int(w_all.loc[w_all["season"] == CUR, "week"].max())


@st.cache_data(show_spinner=False)
def _leaders(w_mtime: float, h_mtime: float) -> pd.DataFrame:
    """Each season's regular-season leaders in passing yards and passing TDs."""
    w = mint_input(RAW, load_weekly(w_mtime))
    w = w[w["season_type"] == "REG"]
    t = w.groupby(["season", "player_id"])[["passing_yards", "passing_tds"]].sum().reset_index()
    for c, flag in (("passing_yards", "yds_lead"), ("passing_tds", "td_lead")):
        t[flag] = t[c] == t.groupby("season")[c].transform("max")   # ties share it
    return t[t["yds_lead"] | t["td_lead"]][["season", "player_id", "yds_lead", "td_lead"]]


q = q.merge(_leaders(W_MTIME, _file_mtime(history_path(RAW))),
            on=["season", "player_id"], how="left")
q[["yds_lead", "td_lead"]] = q[["yds_lead", "td_lead"]].fillna(False).astype(bool)
q["mvp"] = [mvp_place(y, n) for y, n in zip(q["season"], q["player"])]
q["honors"] = [honors_icon(m, y, t) for m, y, t in zip(q["mvp"], q["yds_lead"], q["td_lead"])]
# A blank image, so a row without honors shows nothing rather than "None".
_BLANK = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
q["honors"] = q["honors"].fillna(_BLANK)
HONORS = st.column_config.ImageColumn("Honors", width=112,
                                      help="AP MVP finish, passing-yards leader, passing-TD leader. "
                                           "See the key above the table.")


def _legend(current: bool = False) -> None:
    items = [("mvp1", "MVP"), ("mvp2", "2nd in MVP vote"), ("mvp3", "3rd in MVP vote"),
             ("yards", "Led NFL in passing yards"), ("tds", "Led NFL in passing TDs")]
    if current:
        items = [("yards", f"Leads NFL in passing yards (through week {cur_week})"),
                 ("tds", "Leads NFL in passing TDs")]
    chips = "".join(f'<span class="hon-chip"><img src="{legend_icon(k)}" alt="">{t}</span>'
                    for k, t in items)
    st.markdown(f'<div class="hon-legend"><span class="hon-key">Key</span>{chips}</div>',
                unsafe_allow_html=True)

# ── How MINT works: the illustrated explainer ───────────────────────────────
st.markdown("""<style>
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
<div class="official"><span class="tag">Official</span>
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
    c1, c2 = st.columns([3, 1.4], vertical_alignment="bottom")
    view = c1.segmented_control("View", VIEWS, default=VIEWS[0], key="hps_view") or VIEWS[0]
    c2.selectbox("Position", ["QB"], key="hps_pos",
                 help="Running backs and receivers are coming later.")

st.markdown("""<style>
.mint-note { font-size: 0.85rem; color: #4a3b2b; margin: -4px 0 10px; }
.hon-legend { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px;
  background: var(--stock-light); border: 2px solid var(--ink); border-radius: 5px;
  box-shadow: 3px 3px 0 var(--ink); padding: 8px 12px; margin: 4px 0 12px; }
.hon-key { font-family: var(--font-label); font-weight: 700; font-size: .72rem; letter-spacing: .16em;
  text-transform: uppercase; background: var(--ink); color: #f8f0dc; border-radius: 3px; padding: 1px 8px; }
.hon-chip { display: inline-flex; align-items: center; gap: 6px; font-size: .84rem; color: var(--ink); }
.hon-chip img { height: 28px; width: auto; }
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


def _table(df, cols, config, height=None):
    st.dataframe(df[cols], hide_index=True, use_container_width=True,
                 column_config=config, height=height or "auto", row_height=40)


# ══════════════════════════════════════════════════════════════════════════════
if view == "All-Time Leaders":
    car = (q.sort_values("season").groupby("player_id").agg(
        player=("player", "last"), team=("team", "last"), face=("face", "last"),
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
    car = car.sort_values("mint", ascending=False).reset_index(drop=True)
    car["rank"] = range(1, len(car) + 1)

    st.markdown(f"#### Career MINT leaders, {first}–{CUR}")
    st.markdown(f'<div class="mint-note">{CUR} is in progress (through week {cur_week}). '
                f'Careers are counted from {first}, the first season with play-by-play, so anyone who '
                f'started earlier (Brett Favre, Peyton Manning\'s 1998 rookie year) is missing those years.</div>',
                unsafe_allow_html=True)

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
                   f"Seasons are numbered from his first with play-by-play ({first} at the earliest), "
                   "counting only seasons he played; a dip is a season below replacement. "
                   "Hover a point for the year and team.")

    _table(car, ["rank", "face", "player", "team", "years", "seasons", "games", "dropbacks",
                 "epa_db", "above_avg", "mint", "wins", "per_season", "best"], {
        "rank": st.column_config.NumberColumn("#", width="small"),
        "face": FACE, "player": "QB", "team": "Last team", "years": "Years",
        "seasons": "Seasons", "games": "Games",
        "dropbacks": st.column_config.NumberColumn("Dropbacks", format="%d"),
        "epa_db": st.column_config.NumberColumn("EPA/db vs avg", help=HELP_EPA, format="%+.3f"),
        "above_avg": _pts("Pts vs avg", HELP_AVG),
        "mint": _pts("Career MINT", HELP_MINT, car["mint"].max()),
        "wins": st.column_config.NumberColumn("Wins", format="%+.1f"),
        "per_season": _pts("MINT / season", "Career MINT divided by seasons played."),
        "best": st.column_config.TextColumn("Best season"),
    }, height=620)

# ══════════════════════════════════════════════════════════════════════════════
elif view == "Best Seasons":
    st.markdown(f"#### Best single seasons, {first}–{CUR}")
    with st.container():
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        yr = c1.slider("Seasons", first, CUR, (first, CUR), key="hps_yrs")
        full = c2.toggle(f"Full seasons only (leave out {CUR})", value=False, key="hps_full")
    b = q[q["season"].between(*yr)]
    if full:
        b = b[b["season"] < CUR]
    b = b.sort_values("mint", ascending=False).reset_index(drop=True)
    b["rank"] = range(1, len(b) + 1)
    b["wins"] = b["mint"] / PPW
    b["range"] = b["se"].map(lambda s: f"± {s:.0f}")
    st.markdown('<div class="mint-note">The ± column is the rough uncertainty in each '
                'season\'s MINT; seasons within it of each other are close to a tie.</div>',
                unsafe_allow_html=True)
    _legend()
    _table(b, ["rank", "face", "player", "honors", "season", "team", "games", "n_pass", "epa_db",
               "above_avg", "mint", "wins", "range"], {
        "rank": st.column_config.NumberColumn("#", width="small"),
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
        "rank": st.column_config.NumberColumn("#", width="small"),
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
