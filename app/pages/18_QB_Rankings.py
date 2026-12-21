"""Mini game: rank all 32 starting QBs head to head, then grade yourself on MINT."""
import html
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from utils.styles import NFL_CSS
from utils.data_loader import load_teams, get_base_dir, get_logo, _file_mtime
from utils.helmets import helmet_img
from utils.mint import load_extras
from utils.nav import render_sidebar_nav

st.set_page_config(page_title="QB Rankings · NFL", page_icon="🕹️", layout="wide")
st.markdown(NFL_CSS, unsafe_allow_html=True)
render_sidebar_nav(current_page="18_QB_Rankings")

SEASON = 2026
# Everyone gets one matchup per round, against someone with a similar record,
# so five rounds (80 picks) is enough to sort the whole league.
ROUNDS = 5
DERIVED = get_base_dir() / "data" / "derived"

# (lowest rank agreement, title, quip), best first
GRADES = [
    (0.75, "GM Level", "Totally tubular! You're a certified front-office wizard. Somebody get this "
                       "hotshot a headset and a corner office, fer sure."),
    (0.55, "Head Scout", "Radical picks, dude! You've been studying the game tape, not just the "
                         "Trapper Keeper. That's some choice scouting."),
    (0.35, "Armchair Coach", "Not bad, not bodacious. You're like a mixtape with a few killer "
                             "tracks and a whole lotta filler. Chill and watch more film."),
    (0.15, "Benchwarmer", "Gag me with a spoon! Some of those picks were grody to the max. "
                          "Did you choose 'em by hairdo?"),
    (-2.0, "Total Newbie", "Like, what a space cadet! Barf city. Go rewind some game tapes, "
                           "and be kind when you do."),
]


@st.cache_data(show_spinner=False)
def _qbs(mtime: float) -> pd.DataFrame:
    """One QB per team (the one with the most dropbacks this season) with MINT."""
    t = pd.read_parquet(DERIVED / "mint.parquet")
    q = t[(t["season"] == SEASON) & (t["position"] == "QB")]
    q = q.sort_values("n_pass", ascending=False).drop_duplicates("team")
    faces = load_extras(DERIVED)[1]
    # The saved headshots are 96px thumbnails; ask the CDN for a bigger cut.
    q = q.assign(face=q["player_id"].map(faces).fillna("").str.replace("w_96,h_96", "w_480,h_480"))
    return q[["player_id", "player", "team", "face", "mint"]].reset_index(drop=True)


QBS = _qbs(_file_mtime(DERIVED / "mint.parquet"))
TEAMS = load_teams()
N = len(QBS)


def _pairings(wins: list, played: set, rng: random.Random) -> list:
    """Pair neighbors in the standings, skipping rematches where possible."""
    pool = sorted(range(N), key=lambda i: (-wins[i], rng.random()))
    pairs = []
    while len(pool) > 1:
        a = pool.pop(0)
        k = next((k for k, b in enumerate(pool) if frozenset((a, b)) not in played), 0)
        pair = [a, pool.pop(k)]
        rng.shuffle(pair)           # which side each one lands on
        pairs.append(tuple(pair))
    return pairs


def _replay(seed: int, picks: list) -> tuple:
    """(next matchup or None, list of (winner, loser)) after `picks`.

    Rebuilt from the picks on every run, which makes Undo a simple pop."""
    rng = random.Random(seed)
    wins, played, results = [0] * N, set(), []
    done = iter(picks)
    for _ in range(ROUNDS):
        for a, b in _pairings(wins, played, rng):
            w = next(done, None)
            if w is None:
                return (a, b), results
            loser = b if w == a else a
            wins[w] += 1
            played.add(frozenset((a, b)))
            results.append((w, loser))
    return None, results


def _strengths(results: list) -> list:
    """Bradley-Terry rating, so beating a strong QB counts for more than beating
    a weak one. Each QB also splits one game with an average one, which keeps
    the unbeaten and winless finite."""
    wins = [0.5] * N
    for w, _ in results:
        wins[w] += 1
    s = [1.0] * N
    for _ in range(200):
        denom = [1 / (x + 1) for x in s]
        for w, loser in results:
            v = 1 / (s[w] + s[loser])
            denom[w] += v
            denom[loser] += v
        s = [wins[i] / denom[i] for i in range(N)]
    return s


def _card(i: int) -> str:
    r = QBS.iloc[i]
    logo = get_logo(r["team"], TEAMS)
    face = f'<img class="qbg-face" src="{html.escape(r["face"])}" alt="">' if r["face"] else ""
    crest = f'<img class="qbg-logo" src="{html.escape(logo)}" alt="">' if logo else ""
    return (f'<div class="qbg-card"><div class="qbg-art">{face}</div>'
            f'<div class="qbg-badges">{crest}{helmet_img(r["team"], size=64)}</div>'
            f'<div class="qbg-name">{html.escape(r["player"])}</div></div>')


def _pick(i: int) -> None:
    st.session_state["qbg_picks"].append(i)


def _undo() -> None:
    st.session_state["qbg_picks"].pop()


def _restart() -> None:
    st.session_state["qbg_seed"] = random.randrange(10**9)
    st.session_state["qbg_picks"] = []


st.markdown("""<style>
/* the two quarterbacks stay side by side, even on a phone */
.st-key-qbg_duel [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; }
.st-key-qbg_duel [data-testid="stColumn"] { flex: 1 1 0 !important; min-width: 0 !important; }
.qbg-card { border: 3px solid var(--ink); border-radius: 10px; background: var(--stock-light);
  box-shadow: 5px 5px 0 var(--ink); padding: 10px 8px; text-align: center; margin-bottom: 6px; }
.st-key-qbg_duel { max-width: 760px; margin: 0 auto; }
.qbg-art { height: clamp(120px, 34vw, 260px); display: flex; align-items: flex-end;
  justify-content: center; }
.qbg-face { width: 100% !important; height: 100% !important; object-fit: contain; }
.qbg-badges { display: flex; justify-content: center; align-items: center; gap: 10px;
  border-top: 3px solid var(--ink); padding-top: 8px; }
.qbg-logo { width: 46px; height: 46px; object-fit: contain; }
.qbg-name { font-family: var(--font-display); text-transform: uppercase; margin-top: 6px;
  font-size: clamp(0.95rem, 2.4vw, 1.5rem); line-height: 1.15; min-height: 2.3em; }
.qbg-grade { border: 3px solid var(--ink); border-radius: 10px; background: var(--stock-light);
  box-shadow: 5px 5px 0 var(--red); padding: 16px 20px; margin-bottom: 1rem; }
.qbg-grade b { font-family: var(--font-display); font-weight: 400; font-size: 2rem;
  color: var(--red); text-transform: uppercase; display: block; }
</style>""", unsafe_allow_html=True)

st.markdown("""
<div class="nfl-page-header">
    <div class="icon">🕹️</div>
    <div>
        <div class="title">QB Showdown</div>
        <div class="subtitle">Pick your guy, rank all 32, then see how you stack up against MINT</div>
    </div>
</div>
<div class="gold-rule"></div>
""", unsafe_allow_html=True)

if "qbg_seed" not in st.session_state:
    _restart()
picks = st.session_state["qbg_picks"]
matchup, results = _replay(st.session_state["qbg_seed"], picks)
total = ROUNDS * (N // 2)

if matchup:
    st.progress(len(picks) / total, text=f"Pick {len(picks) + 1} of {total}")
    with st.container(key="qbg_duel"):
        for col, i in zip(st.columns(2), matchup):
            col.markdown(_card(i), unsafe_allow_html=True)
            col.button("Pick this QB", key=f"qbg_{len(picks)}_{i}", on_click=_pick, args=(i,),
                       use_container_width=True)
    c1, c2 = st.columns(2)
    c1.button("Undo last pick", on_click=_undo, disabled=not picks, use_container_width=True)
    c2.button("Start over", on_click=_restart, disabled=not picks, use_container_width=True)
else:
    s = _strengths(results)
    out = QBS.assign(strength=s, wins=[sum(w == i for w, _ in results) for i in range(N)])
    out["you"] = out["strength"].rank(ascending=False, method="first").astype(int)
    out["mint_rank"] = out["mint"].rank(ascending=False, method="first").astype(int)
    out["gap"] = out["mint_rank"] - out["you"]
    # Spearman rank correlation: 1 is MINT's exact order, 0 is a coin flip
    agree = 1 - 6 * float((out["gap"] ** 2).sum()) / (N * (N * N - 1))
    title, quip = next((t, q) for floor, t, q in GRADES if agree >= floor)
    st.markdown(f'<div class="qbg-grade"><b>{title}</b>{quip}</div>', unsafe_allow_html=True)
    k1, k2, k3 = st.columns(3)
    k1.metric("Match with MINT", f"{max(agree, 0):.0%}",
              help="Rank correlation between your order and MINT's. 100% is the same order.")
    hype = out.loc[out["gap"].idxmax()]
    snub = out.loc[out["gap"].idxmin()]
    k2.metric("You're hyped on", hype["player"], f"MINT has him #{hype['mint_rank']}", delta_color="off")
    k3.metric("You're sleeping on", snub["player"], f"MINT has him #{snub['mint_rank']}", delta_color="off")
    st.dataframe(
        out.sort_values("you")[["you", "face", "player", "team", "mint_rank", "gap", "mint"]],
        hide_index=True, use_container_width=True, height=36 * (N + 1) + 3,
        column_config={
            "you": "Your rank", "face": st.column_config.ImageColumn(""), "player": "QB",
            "team": "Team", "mint_rank": "MINT rank",
            "gap": st.column_config.NumberColumn("Gap", format="%+d",
                                                 help="Plus: you rank him higher than MINT does."),
            "mint": st.column_config.NumberColumn(f"{SEASON} MINT", format="%+.0f"),
        })
    st.button("Run it back", on_click=_restart, type="primary")

st.caption(f"One QB per team: whoever has the most {SEASON} dropbacks. MINT is this season's total "
           "so far, so missed games count against a QB.")
