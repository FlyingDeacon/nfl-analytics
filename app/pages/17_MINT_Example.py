"""MINT, worked out: Cam Newton's 2015 season, step by step.

Linked from the OFFICIAL formula on Historical Player Stats (no sidebar link
of its own). Every number is read from the saved MINT results and the
nflverse player logs, so the walkthrough stays right if MINT is refit.
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from utils.styles import NFL_CSS, PLOTLY_LAYOUT
from utils.data_loader import get_base_dir, _file_mtime, load_weekly
from utils.mint import explain
from utils.nav import render_sidebar_nav
from utils.art import cartoon

st.set_page_config(page_title="MINT, worked out · NFL", page_icon="🧮", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)
render_sidebar_nav(current_page="17_MINT_Example")

if st.button("← Back to Historical Player Stats", key="mx_back"):
    st.switch_page("pages/16_Historical_Player_Stats.py")

PLAYER, SEASON = "Cam Newton", 2015
BASE = get_base_dir() / "data"
MINT = BASE / "derived" / "mint.parquet"
HIST = BASE / "raw" / "mint_history.parquet"


@st.cache_data(show_spinner=False)
def _load(m_mtime: float, h_mtime: float):
    m = pd.read_parquet(MINT)
    info = json.loads(MINT.with_suffix(".json").read_text())["info"]
    h = pd.read_parquet(HIST)
    w = h[(h["season"] == SEASON) & (h["season_type"] == "REG")]
    return m, info, w


m, info, w = _load(_file_mtime(MINT), _file_mtime(HIST))


@st.cache_data(show_spinner="Working out the adjustments…")
def _explain(m_mtime: float, h_mtime: float) -> dict:
    """Re-solve the season's model to split each rate into its adjustments."""
    return explain(BASE / "raw", load_weekly(), info, PLAYER, SEASON)


ex = _explain(_file_mtime(MINT), _file_mtime(HIST))
row = m[(m["player"] == PLAYER) & (m["season"] == SEASON)].iloc[0]
me = w[w["player_display_name"] == PLAYER]
box = me.sum(numeric_only=True)
qbs = w[w["position"] == "QB"]
season_qbs = m[(m["season"] == SEASON) & (m["position"] == "QB")].sort_values("mint", ascending=False)
rank = int((season_qbs["mint"] > row["mint"]).sum()) + 1
face = me["headshot_url"].dropna().iloc[-1] if "headshot_url" in me and me["headshot_url"].notna().any() else ""
face = face.replace("/f_auto,q_auto/", "/f_png,q_auto,c_thumb,g_face,w_160,h_160/")

PPW = info["points_per_win"]
P, R = info["pass"], info["rush"]
n_pass, n_rush = int(row["n_pass"]), int(row["n_rush"])
rp, rr = float(row["rate_pass"]), float(row["rate_rush"])
rep_p, rep_r = P["replacement"]["QB"], R["replacement"]["QB"]
v_pass, v_rush = n_pass * (rp - rep_p), n_rush * (rr - rep_r)
total = float(row["mint"])
# Raw rates, before any adjustment, for the "first look" step.
raw_p = box["passing_epa"] / n_pass
lg_p = qbs["passing_epa"].sum() / (qbs["attempts"] + qbs["sacks"]).sum()
raw_r = box["rushing_epa"] / n_rush
lg_r = qbs["rushing_epa"].sum() / qbs["carries"].sum()
alpha_r = R["epa_weight"]


def f(x, d=0, sign=False):
    s = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    return s.replace("-", "−")


st.markdown("""<style>
.mx-hero { display: grid; grid-template-columns: 170px 1fr auto; gap: 22px; align-items: center;
  background: var(--stock-light); border: 2.5px solid var(--ink); border-radius: 6px;
  box-shadow: 5px 5px 0 var(--ink); padding: 18px 22px; margin: 6px 0 26px; position: relative; }
.mx-hero::before { content: "Worked example"; position: absolute; top: -13px; left: 14px;
  font-family: var(--font-label); font-weight: 700; font-size: .74rem; letter-spacing: .16em;
  text-transform: uppercase; color: #fff; background: var(--red); border: 2px solid var(--ink);
  padding: 1px 20px 1px 10px; clip-path: polygon(0 0,100% 0,calc(100% - 9px) 50%,100% 100%,0 100%); }
.mx-face { width: 150px; height: 150px; border-radius: 50%; border: 3px solid var(--ink);
  background: #0085ca; overflow: hidden; box-shadow: 3px 3px 0 var(--mustard); display: grid; place-items: center; }
.mx-face img { width: 100%; height: 100%; object-fit: cover; }
.mx-name { font-family: var(--font-display); font-size: 2rem; line-height: 1; color: var(--ink); }
.mx-sub { font-family: var(--font-label); letter-spacing: .12em; text-transform: uppercase;
  font-size: .8rem; color: #6b5a44; margin: 4px 0 10px; }
.mx-lede { font-size: .97rem; line-height: 1.5; color: var(--ink); max-width: 620px; }
.mx-big { text-align: center; background: var(--ink); color: #f8f0dc; border-radius: 6px; padding: 12px 20px; }
.mx-big .v { font-family: var(--font-display); font-size: 2.6rem; color: var(--mustard); line-height: 1; }
.mx-big .l { font-family: var(--font-label); letter-spacing: .14em; font-size: .7rem; text-transform: uppercase; }
.mx-big .w { font-size: .9rem; margin-top: 6px; }

.mx-step { position: relative; background: var(--stock-light); border: 2px solid var(--ink);
  border-radius: 6px; padding: 22px 20px 16px; margin: 26px 0 0; }
.mx-step .n { position: absolute; top: -16px; left: 16px; width: 32px; height: 32px; border-radius: 50%;
  background: var(--mustard); border: 2.5px solid var(--ink); display: grid; place-items: center;
  font-family: var(--font-display); font-size: 1rem; }
.mx-step .h { position: absolute; top: -13px; left: 56px; background: var(--ink); color: #f8f0dc;
  font-family: var(--font-label); font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  font-size: .76rem; padding: 2px 10px; border-radius: 3px; }
.mx-step p { margin: 0 0 10px; font-size: .95rem; line-height: 1.5; color: var(--ink); }
.mx-step .why { font-size: .84rem; color: #5a4a36; border-left: 4px solid var(--mustard);
  padding: 2px 0 2px 10px; margin-top: 10px; }

.mx-chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 4px; }
.mx-chip { background: #fff; border: 2px solid var(--ink); border-radius: 5px; padding: 5px 10px 4px;
  min-width: 86px; text-align: center; }
.mx-chip .v { font-family: var(--font-display); font-size: 1.25rem; color: var(--ink); line-height: 1.1; }
.mx-chip .l { font-family: var(--font-label); font-size: .64rem; letter-spacing: .1em;
  text-transform: uppercase; color: #6b5a44; }
.mx-chip.pass { border-color: #c8322b; } .mx-chip.rush { border-color: #1f6b37; }
.mx-group { font-family: var(--font-label); font-weight: 700; letter-spacing: .12em; font-size: .72rem;
  text-transform: uppercase; margin: 10px 0 2px; }
.mx-group.pass { color: #c8322b; } .mx-group.rush { color: #1f6b37; }

.mx-two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.mx-card { border: 2px solid var(--ink); border-radius: 5px; background: #fff; padding: 10px 14px; }
.mx-card .t { font-family: var(--font-label); font-weight: 700; letter-spacing: .12em; font-size: .74rem;
  text-transform: uppercase; margin-bottom: 6px; }
.mx-card.pass .t { color: #c8322b; } .mx-card.rush .t { color: #1f6b37; }
.mx-eq { font-family: Georgia, 'Times New Roman', serif; font-size: 1.02rem; line-height: 1.9; color: var(--ink); }
.mx-eq b { font-family: var(--font-display); font-weight: 400; font-size: 1.12rem; }
.mx-eq .res { background: var(--mustard); border: 2px solid var(--ink); border-radius: 4px;
  padding: 0 7px; font-family: var(--font-display); font-size: 1.12rem; }
.mx-eq small { display: block; font-family: inherit; font-size: .78rem; color: #6b5a44; line-height: 1.4; }

.mx-ledger { width: 100%; border-collapse: collapse; font-size: .86rem; margin-top: 2px; }
.mx-ledger th { font-family: var(--font-label); font-size: .64rem; letter-spacing: .1em; text-transform: uppercase;
  color: #6b5a44; text-align: right; padding: 0 4px 4px; font-weight: 600; }
.mx-ledger td { padding: 6px 4px; border-top: 1px dashed #cdbf9f; vertical-align: top; }
.mx-ledger td.lab b { display: block; color: var(--ink); }
.mx-ledger td.lab small { display: block; color: #6b5a44; font-size: .76rem; line-height: 1.35; }
.mx-ledger td.v, .mx-ledger td.run { text-align: right; white-space: nowrap; font-family: var(--font-display);
  font-size: 1rem; }
.mx-ledger tr.up td.v { color: #1f6b37; } .mx-ledger tr.down td.v { color: #c8322b; }
.mx-ledger tr.flat td.v { color: #8a7a62; }
.mx-ledger td.run { color: #6b5a44; }
.mx-ledger tr.end td { border-top: 2.5px solid var(--ink); }
.mx-ledger tr.end td.run { color: var(--ink); }
.mx-ledger tr.end td.run, .mx-ledger tr.end td.lab b { font-size: 1.05rem; }
.mx-ledger tr.end td.run { background: var(--mustard); border: 2px solid var(--ink); border-radius: 4px; }
.mx-recv { margin-top: 14px; border: 2px solid var(--ink); border-radius: 5px; background: #fff; padding: 10px 14px; }
.mx-recv .t { font-family: var(--font-label); font-weight: 700; letter-spacing: .12em; font-size: .74rem;
  text-transform: uppercase; color: #c8322b; margin-bottom: 4px; }
.mx-recv p { font-size: .88rem; margin: 0 0 8px; }
.mx-recv p.foot { font-size: .82rem; color: #5a4a36; margin: 8px 0 0; }
.mx-rlist { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 2px 18px; }
.mx-rlist .r { display: flex; justify-content: space-between; border-bottom: 1px dotted #cdbf9f;
  font-size: .86rem; padding: 2px 0; }
.mx-rlist .pos { color: #1f6b37; font-family: var(--font-display); }
.mx-rlist .neg { color: #c8322b; font-family: var(--font-display); }
.mx-how { margin: 12px 0 4px; background: var(--stock); border: 2px dashed var(--ink); border-radius: 5px;
  padding: 10px 14px; }
.mx-how .t { font-family: var(--font-label); font-weight: 700; letter-spacing: .1em; font-size: .74rem;
  text-transform: uppercase; color: var(--ink); margin-bottom: 4px; }
.mx-how p { font-size: .86rem; margin: 0 0 6px; }
.mx-how ol { margin: 4px 0 0; padding-left: 20px; }
.mx-how li { font-size: .86rem; line-height: 1.5; margin-bottom: 7px; color: var(--ink); }
.mx-how .calc { display: block; margin: 5px 0; text-align: center; font-family: Georgia, 'Times New Roman', serif;
  font-size: 1rem; background: #fff; border: 1.5px solid var(--ink); border-radius: 4px; padding: 3px 8px; }
.mx-how .calc b { background: var(--mustard); padding: 0 5px; border-radius: 3px; }
.mx-total { margin-top: 26px; background: var(--ink); color: #f8f0dc; border-radius: 6px; padding: 16px 20px;
  text-align: center; font-family: Georgia, 'Times New Roman', serif; font-size: 1.15rem; line-height: 2; }
.mx-total b { color: var(--mustard); font-family: var(--font-display); font-weight: 400; font-size: 1.35rem; }
.mx-total .big { font-family: var(--font-display); font-size: 1.9rem; color: var(--mustard); }
@media (max-width: 760px) {
  .mx-hero { grid-template-columns: 1fr; justify-items: center; text-align: center; }
  .mx-two { grid-template-columns: 1fr; }
}
</style>""", unsafe_allow_html=True)


def chip(v, label, kind=""):
    return f'<div class="mx-chip {kind}"><div class="v">{v}</div><div class="l">{label}</div></div>'


def step(n, head, body):
    st.markdown(f'<div class="mx-step"><span class="n">{n}</span><span class="h">{head}</span>{body}</div>',
                unsafe_allow_html=True)


img = f'<img src="{face}" alt="">' if face else cartoon("qb_pass", 130)
st.markdown(f"""<div class="mx-hero">
<div class="mx-face">{img}</div>
<div>
<div class="mx-name">{PLAYER}</div>
<div class="mx-sub">Carolina Panthers · {SEASON} · AP MVP · 15–1 regular season</div>
<div class="mx-lede">MINT asks one question: <b>how many points did this QB add over the backup a
team could sign off the street?</b> Here is every step of the math for Cam's MVP season, using the
same numbers the leaderboards use.</div>
</div>
<div class="mx-big"><div class="l">{SEASON} MINT</div><div class="v">{f(total, 1, True)}</div>
<div class="w">points · <b>{f(total / PPW, 1, True)}</b> wins<br>#{rank} of {len(season_qbs)} QBs</div></div>
</div>""", unsafe_allow_html=True)

# ── 1 · The stat line ───────────────────────────────────────────────────────
pass_chips = "".join([
    chip(f(box["attempts"]), "Attempts", "pass"), chip(f(box["completions"]), "Completions", "pass"),
    chip(f(box["passing_yards"]), "Pass yards", "pass"), chip(f(box["passing_tds"]), "Pass TD", "pass"),
    chip(f(box["interceptions"]), "INT", "pass"), chip(f(box["sacks"]), "Sacks", "pass"),
    chip(f(abs(box["sack_yards"])), "Sack yards lost", "pass"),
    chip(f(box["sack_fumbles_lost"]), "Sack fumbles lost", "pass")])
rush_chips = "".join([
    chip(f(box["carries"]), "Carries", "rush"), chip(f(box["rushing_yards"]), "Rush yards", "rush"),
    chip(f(box["rushing_tds"]), "Rush TD", "rush"), chip(f(box["rushing_first_downs"]), "Rush 1st downs", "rush"),
    chip(f(box["rushing_fumbles_lost"]), "Rush fumbles lost", "rush")])
step(1, "Start with the stat line", f"""
<p>These are every number MINT reads for a QB: his regular-season passing and rushing, {int(row['games'])} games.</p>
<div class="mx-group pass">Passing</div><div class="mx-chips">{pass_chips}</div>
<div class="mx-group rush">Rushing</div><div class="mx-chips">{rush_chips}</div>
<div class="why">MINT works <b>play by play</b>, not from these totals. The totals are here so you can
see what the plays added up to, and the rushing ones feed step 3.</div>""")

# ── 2 · Count the plays ─────────────────────────────────────────────────────
step(2, "Count his plays", f"""
<div class="mx-two">
<div class="mx-card pass"><div class="t">Pass plays · dropbacks</div><div class="mx-eq">
{f(box['attempts'])} attempts + {f(box['sacks'])} sacks = <span class="res">{n_pass}</span>
<small>A sack counts as a pass play: the QB dropped back and the play went nowhere. Leaving sacks
out would flatter QBs who hold the ball.</small></div></div>
<div class="mx-card rush"><div class="t">Run plays · carries</div><div class="mx-eq">
<span class="res">{n_rush}</span> carries
<small>Designed runs and scrambles alike. Cam's {n_rush} carries were the most by any QB that year,
which is why rushing matters so much for him.</small></div></div>
</div>""")

# ── 3 · Grade every play ───────────────────────────────────────────────────
step(3, "Grade every play with EPA", f"""
<p><b>EPA (expected points added)</b> scores each snap by how much it changed the points his team
could expect from that drive. A 3rd-and-8 completion for 9 yards is worth a lot; a 2-yard checkdown on
3rd-and-8 is worth less than nothing. Adding up all of Cam's plays:</p>
<div class="mx-two">
<div class="mx-card pass"><div class="t">Passing</div><div class="mx-eq">
{f(box['passing_epa'], 1, True)} EPA ÷ {n_pass} dropbacks = <b>{f(raw_p, 3, True)}</b> per dropback
<small>League average QB that year: {f(lg_p, 3, True)} per dropback, so Cam was
{f(raw_p - lg_p, 3, True)} better on raw numbers.</small></div></div>
<div class="mx-card rush"><div class="t">Rushing</div><div class="mx-eq">
{f(box['rushing_epa'], 1, True)} EPA ÷ {n_rush} carries = <b>{f(raw_r, 3, True)}</b> per carry
<small>League average QB carry: {f(lg_r, 3, True)}, so Cam was {f(raw_r - lg_r, 3, True)} better.
Run EPA swings a lot by luck, so MINT blends it: {alpha_r:.0%} EPA + {1 - alpha_r:.0%} what his
stat line (yards, TDs, first downs, fumbles) usually produces.</small></div></div>
</div>""")

# ── 4 · Take out the help ─────────────────────────────────────────────────
def ledger(rows, final_label):
    """A walk from the raw edge to the final rate, one adjustment per line."""
    out, run = [], 0.0
    for i, (label, note, v) in enumerate(rows):
        run += v
        cls = "start" if i == 0 else ("up" if v > 0.0005 else "down" if v < -0.0005 else "flat")
        out.append(f'<tr class="{cls}"><td class="lab"><b>{label}</b><small>{note}</small></td>'
                   f'<td class="v">{"0.000" if abs(v) < 0.0005 else f(v, 3, True)}</td>'
                   f'<td class="run">{f(run, 3, True)}</td></tr>')
    out.append(f'<tr class="end"><td class="lab"><b>{final_label}</b></td><td></td>'
               f'<td class="run">{f(run, 3, True)}</td></tr>')
    return ('<table class="mx-ledger"><tr><th></th><th>Change</th><th>Running total</th></tr>'
            + "".join(out) + "</table>")


xp, xr, recv = ex["pass"], ex["rush"], ex["receivers"]
top_r = [(k, v) for k, v in recv.items() if abs(v) >= 0.5]
best = ", ".join(f"{k} {f(v, 1, True)}" for k, v in top_r[:3] if v > 0)
worst = ", ".join(f"{k} {f(v, 1, True)}" for k, v in reversed(top_r[-3:]) if v < 0)
rec_total = sum(recv.values())
rec_word = "below" if rec_total < 0 else "above"
recv_rows = "".join(
    f'<div class="r"><span>{k}</span><span class="{"pos" if v > 0 else "neg"}">{f(v, 1, True)}</span></div>'
    for k, v in recv.items() if abs(v) >= 0.5)

tr = ex["top_receiver"]
nm = tr["name"].split()[-1]
role_note = ("That is almost exactly what the model expects from any player in his role with his "
             f"workload ({f(tr['role'], 3, True)}): it reads his production as mostly volume and role, "
             "and credits anything beyond that to his QB."
             if abs(tr["rate"] - tr["role"]) < 0.01 else
             f"What the model expects from any player in his role with his workload is "
             f"{f(tr['role'], 3, True)}, so his own skill moves him "
             f"{'up' if tr['rate'] > tr['role'] else 'down'} from there.")
top_note = f"""<div class="mx-how">
<div class="t">How {tr['name']}'s {f(tr['credit'], 1, True)} is figured</div>
<p>It is <b>not</b> his raw EPA ({f(tr['epa'], 1, True)}). It is the model's estimate of what
<b>he</b> added over an average target, after splitting each play's credit with his QB and the defense.</p>
<ol>
<li><b>Grade every target.</b> Each one gets a blended score: {tr['epa_weight']:.0%} receiving EPA and
{1 - tr['epa_weight']:.0%} what his catch line (catches, yards, TDs, first downs, fumbles lost) usually
produces, because EPA on single catches swings a lot by luck. His {f(tr['targets'])} targets
({f(tr['catches'])} catches, {f(tr['yards'])} yards, {f(tr['tds'])} TD) scored
<b>{f(tr['signal'], 3, True)}</b> per target. The league's average target scored
{f(tr['league_signal'], 3, True)}.</li>
<li><b>Split the credit.</b> The model fits every {SEASON} target at once as
<i>receiver + quarterback + defense</i>, then shrinks each estimate toward what is typical for his role.
{nm}'s own share comes out to <b>{f(tr['rate'], 3, True)}</b> per target; the rest of his
{f(tr['signal'], 3, True)} belongs to his QB's throws and the defenses he faced. {role_note}</li>
<li><b>Compare with an average target, times volume.</b>
<span class="calc">{f(tr['targets'])} targets × ({f(tr['rate'], 3, True)} − {f(tr['avg_target'], 3, True)})
= <b>{f(tr['credit'], 1, True)} points</b></span>
The {f(tr['avg_target'], 3, True)} is the average target after the same adjustments, which is why it is
lower than the raw {f(tr['league_signal'], 3, True)}.</li>
</ol>
<p class="foot">Every receiver's number is figured the same way.</p>
</div>"""

step(4, "Take out the help, and the luck", f"""
<p>Raw EPA gives the QB credit for everything that happened on his plays. MINT fits a model on every
play of the {SEASON} season that splits that credit between the QB and the people around him, then
walks his number from <b>raw</b> to <b>his own</b>. Here is each adjustment, per play, against the
average QB:</p>

<div class="mx-two">
<div class="mx-card pass"><div class="t">Passing · per dropback</div>
{ledger([
    ("Raw edge", "From step 3: his EPA per dropback minus the league's.", xp["raw"]),
    ("Receivers", f"His targets as a group were {rec_word} average, so "
     + ("he gets some credit back" if xp["receivers"] > 0 else "some credit goes to them")
     + " (see the list below).", xp["receivers"]),
    ("Opponents", "The defenses he faced were " + ("easier" if xp["opponents"] < 0 else "tougher")
     + " than average, so his number is "
     + ("trimmed" if xp["opponents"] < 0 else "raised") + ".", xp["opponents"]),
    ("Sample size", "One season is a small sample, so the estimate is pulled part of the way toward "
     "what a QB with his workload usually does.", xp["sample"]),
], "Cam's own passing")}</div>

<div class="mx-card rush"><div class="t">Rushing · per carry</div>
{ledger([
    ("Raw edge", "From step 3: his EPA per carry minus the average QB carry.", xr["raw"]),
    ("Stat-line blend", f"Run EPA is noisy, so {1 - alpha_r:.0%} of the grade comes from what his yards, "
     "TDs, first downs and fumbles usually produce.", xr["blend"]),
    ("Blockers", "Carolina's run blocking, judged from every Panther who carried the ball.", xr["blockers"]),
    ("Opponents", "The run defenses he faced.", xr["opponents"]),
    ("Sample size & workload", f"Pulled toward what a QB with {n_rush / row['games']:.0f} carries a game usually does. "
     "Heavy-use running QBs tend to be very good runners, so here the pull is <i>up</i>.", xr["sample"]),
], "Cam's own running")}</div>
</div>

<div class="mx-recv">
<div class="t">Where the receiver line comes from</div>
<p>Every pass to a receiver is also graded for the <b>receiver</b>: yards after the catch, contested
catches, drops, all compared with an average target from the same QB. Each player's total is the points
he added over an average target. Carolina's {SEASON} pass catchers came to
<b>{f(rec_total, 1, True)} points</b> combined, {rec_word} average:</p>
<div class="mx-rlist">{recv_rows}</div>
{top_note}
<p class="foot">{best} helped Cam; {worst} cost him. MINT takes the group's total off his passing
({'a minus total, so it adds back' if rec_total < 0 else 'a plus total, so it comes off'}), spread over
his {n_pass} dropbacks: {f(-rec_total, 1, True)} ÷ {n_pass} = {f(-rec_total / n_pass, 3, True)} per
dropback. Every QB's receivers get the same treatment, so measured against the average QB's that
becomes the {f(xp['receivers'], 3, True)} in the ledger.
Receivers here include running backs and tight ends who were targeted.</p>
</div>
<div class="why">All of these are measured against the <b>{SEASON} league average</b>, so every era is
judged against its own competition. The model does these steps together; they are shown one at a time
so you can see each one's size, and they add up exactly to the final number.</div>""")

# ── 5 · The backup ─────────────────────────────────────────────────────────
step(5, "Measure against a backup", f"""
<p>Being average has value: plenty of teams can't find an average QB. So MINT's baseline is a
<b>replacement-level</b> QB, the average of every passer outside the league's 32 starting jobs that
season (the backups and fill-ins teams actually turn to).</p>
<div class="mx-two">
<div class="mx-card pass"><div class="t">Passing gap</div><div class="mx-eq">
Cam {f(rp, 3, True)} − backup ({f(rep_p, 3, True)}) = <span class="res">{f(rp - rep_p, 3, True)}</span> per dropback
</div></div>
<div class="mx-card rush"><div class="t">Rushing gap</div><div class="mx-eq">
Cam {f(rr, 3, True)} − backup ({f(rep_r, 3, True)}) = <span class="res">{f(rr - rep_r, 3, True)}</span> per carry
</div></div>
</div>""")

# ── 6 · Multiply by plays ──────────────────────────────────────────────────
step(6, "Multiply by his plays", f"""
<p>A small edge on every play adds up. Plays × edge per play = points added over the backup:</p>
<div class="mx-two">
<div class="mx-card pass"><div class="t">Passing points</div><div class="mx-eq">
{n_pass} × {f(rp - rep_p, 3, True)} = <span class="res">{f(v_pass, 1, True)}</span> points
</div></div>
<div class="mx-card rush"><div class="t">Rushing points</div><div class="mx-eq">
{n_rush} × {f(rr - rep_r, 3, True)} = <span class="res">{f(v_rush, 1, True)}</span> points
</div></div>
</div>
<div class="why">Rushing gave Cam {v_rush / total:.0%} of his value. Most QBs get almost none from their legs.</div>""")

# ── 7 · Wins ───────────────────────────────────────────────────────────────
step(7, "Turn points into wins", f"""
<p>Over 1999–today, about <b>{PPW:.1f} points</b> of season scoring margin add one win to a team's
record. So:</p>
<div class="mx-eq" style="text-align:center">{f(total, 1, True)} points ÷ {PPW:.1f} =
<span class="res">{f(total / PPW, 1, True)} wins</span> over a replacement QB</div>
<div class="why">Uncertainty: about ± {row['se']:.0f} points. MINT is an estimate, so two seasons within
that range of each other are close to a tie.</div>""")

st.markdown(f"""<div class="mx-total">
MINT = {n_pass} × ({f(rp, 3, True)} − {f(rep_p, 3, True)}) &nbsp;+&nbsp; {n_rush} × ({f(rr, 3, True)} − {f(rep_r, 3, True)})<br>
= <b>{f(v_pass, 1, True)}</b> passing + <b>{f(v_rush, 1, True)}</b> rushing
= <span class="big">{f(total, 1, True)}</span> points &nbsp;·&nbsp; <b>{f(total / PPW, 1, True)}</b> wins
</div>""", unsafe_allow_html=True)

# ── How it compares ──────────────────────────────────────────────────────────
st.markdown(f"#### How it compares: the top {SEASON} QBs")
top = season_qbs.head(8).copy()
top["rank"] = range(1, len(top) + 1)
st.dataframe(top[["rank", "player", "team", "n_pass", "n_rush", "value_pass", "value_rush", "mint"]],
             hide_index=True, use_container_width=True, column_config={
                 "rank": st.column_config.NumberColumn("Rank", width="small"), "player": "QB",
                 "team": "Team", "n_pass": "Dropbacks", "n_rush": "Carries",
                 "value_pass": st.column_config.NumberColumn("Passing pts", format="%+.1f"),
                 "value_rush": st.column_config.NumberColumn("Rushing pts", format="%+.1f"),
                 "mint": st.column_config.NumberColumn("MINT", format="%+.1f")})
fig = go.Figure()
names = top["player"][::-1]
fig.add_bar(y=names, x=top["value_pass"][::-1], orientation="h", name="Passing",
            marker=dict(color="#c8322b", line=dict(color="#2a2119", width=1.5)))
fig.add_bar(y=names, x=top["value_rush"][::-1], orientation="h", name="Rushing",
            marker=dict(color="#1f6b37", line=dict(color="#2a2119", width=1.5)))
lay = dict(PLOTLY_LAYOUT)
lay["xaxis"] = dict(PLOTLY_LAYOUT["xaxis"], title="MINT points over a replacement QB", zeroline=True)
lay["yaxis"] = dict(PLOTLY_LAYOUT["yaxis"], title="")
lay["margin"] = dict(l=10, r=20, t=40, b=20)
fig.update_layout(**lay, title_text="", barmode="relative", height=360,
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
st.plotly_chart(fig, use_container_width=True)
pass_rank = int((season_qbs["value_pass"] > row["value_pass"]).sum()) + 1
st.caption(f"Red is passing value, green is rushing value. On passing alone Cam ranks {pass_rank}th; "
           f"his {f(v_rush, 0, True)} rushing points lift him to #{rank}.")
