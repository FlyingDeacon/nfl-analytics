"""The NFL playoff bracket, drawn in the site's 80s card style with helmets.

render_bracket() takes the seven seeds in each conference and lays out the
whole tournament: AFC on the left, NFC on the right, the Super Bowl in the
middle, every round flowing toward it, so the AFC helmets face right and the
NFC helmets face left.

Each game is filled in from whatever is known:
  * a real result (`results`), shown with the score;
  * otherwise a forecast (`predict`), which picks the favourite and shows
    each side's chance, so a projected bracket runs all the way to a champion;
  * otherwise the slot waits ("TBD") until the games before it are played.

The NFL re-seeds after the Wild Card round: the 1 seed hosts the lowest seed
left, and the other two winners meet, the higher seed at home.
"""
from __future__ import annotations

import html
from typing import Callable, Optional

from utils.art import icon
from utils.helmets import helmet_img

# A forecast: (home team, away team, neutral site) -> P(home team wins)
Predict = Callable[[str, str, bool], float]

# Column headings, and the tag on each game box (the conference final's tag
# names the conference: "AFC Championship")
ROUND_NAMES = ("Wild Card Round", "Divisional Round", "Conference Championship", "Super Bowl")
GAME_TAGS = ("Wild Card", "Divisional", "{conf} Championship")


def _roman(n: int) -> str:
    out = ""
    for v, s in ((50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out += s
            n -= v
    return out


def super_bowl_name(season: int) -> str:
    """The Super Bowl that ends `season` (the 2026 season ends in LXI)."""
    return f"Super Bowl {_roman(season - 1965)}"


class _Game:
    """One game: two slots, home first. A slot is (team, seed) or None."""

    def __init__(self, home, away, results, predict, neutral=False):
        self.home, self.away, self.neutral = home, away, neutral
        self.score = None    # {team: points}
        self.prob = None     # {team: chance}
        self.winner = None   # (team, seed)
        if home is None or away is None:
            return
        h, a = home[0], away[0]
        res = (results or {}).get(frozenset((h, a)))
        if res is not None:
            self.score = res
            self.winner = home if res[h] > res[a] else away
        elif predict is not None:
            p = float(predict(h, a, neutral))
            self.prob = {h: p, a: 1 - p}
            self.winner = home if p >= 0.5 else away


def _conference(seeds, results, predict):
    """The three rounds of one conference: lists of _Game."""
    s = [(t, i + 1) for i, t in enumerate(seeds)]
    wc = [_Game(s[1], s[6], results, predict),
          _Game(s[2], s[5], results, predict),
          _Game(s[3], s[4], results, predict)]
    if all(g.winner for g in wc):
        left = sorted([g.winner for g in wc], key=lambda x: x[1])
        div = [_Game(s[0], left[2], results, predict),
               _Game(left[0], left[1], results, predict)]
    else:
        div = [_Game(s[0], None, results, predict), _Game(None, None, results, predict)]
    if all(g.winner for g in div):
        a, b = sorted([g.winner for g in div], key=lambda x: x[1])
        con = _Game(a, b, results, predict)
    else:
        con = _Game(None, None, results, predict)
    return wc, div, con


def _slot(slot, game, notes, flip):
    """One team's line in a game box."""
    if slot is None:
        return ('<div class="brk-team tbd"><span class="brk-seed">·</span>'
                '<span class="brk-q">?</span><span class="brk-name"><b>TBD</b></span>'
                '<span class="brk-num"></span></div>')
    team, seed = slot
    cls = "brk-team"
    if game is not None and game.winner is not None:
        cls += " win" if game.winner == slot else " lose"
    # A real score goes on the right; a forecast's chance goes under the name
    num = ""
    note = html.escape(notes.get(team, ""))
    if game is not None and game.score is not None:
        num = str(int(game.score[team]))
    elif game is not None and game.prob is not None:
        note += f' · <em>{game.prob[team]:.0%}</em>'
    return (f'<div class="{cls}"><span class="brk-seed">{seed}</span>'
            f'{helmet_img(team, size=34, flip=flip)}'
            f'<span class="brk-name"><b>{html.escape(team)}</b><small>{note}</small></span>'
            f'<span class="brk-num">{num}</span></div>')


def _box(game, notes, flip, tag, extra=""):
    return (f'<div class="brk-game{extra}"><div class="brk-tag">{html.escape(tag)}</div>'
            f'{_slot(game.home, game, notes, flip)}{_slot(game.away, game, notes, flip)}</div>')


def render_bracket(seeds: dict, season: int, notes: Optional[dict] = None,
                   results: Optional[dict] = None, predict: Optional[Predict] = None,
                   caption: str = "") -> str:
    """The bracket as one block of HTML for st.markdown.

    seeds:   {"AFC": [7 teams, 1 seed first], "NFC": [...]}
    notes:   small text under each team, e.g. its record
    results: {frozenset({team, team}): {team: points, team: points}}
    predict: forecast used where there is no result (see Predict)
    """
    notes = notes or {}
    cols = {}
    champs = {}
    for conf in ("AFC", "NFC"):
        flip = conf == "NFC"
        wc, div, con = _conference(seeds[conf], results, predict)
        top = (seeds[conf][0], 1)
        bye = (f'<div class="brk-game bye">{_slot(top, None, notes, flip)}'
               f'<div class="brk-bye">First-round bye</div></div>')
        cols[conf] = [
            bye + "".join(_box(g, notes, flip, GAME_TAGS[0]) for g in wc),
            "".join(_box(g, notes, flip, GAME_TAGS[1]) for g in div),
            _box(con, notes, flip, GAME_TAGS[2].format(conf=conf), " con"),
        ]
        champs[conf] = con.winner

    sb = _Game(champs["AFC"], champs["NFC"], results, predict, neutral=True)
    # The Super Bowl box: AFC champion faces right, NFC champion faces left
    sb_box = (f'<div class="brk-game sb"><div class="brk-tag">'
              f'{html.escape(super_bowl_name(season))}</div>{_slot(sb.home, sb, notes, False)}'
              f'{_slot(sb.away, sb, notes, True)}</div>')
    if sb.winner:
        word = "Champion" if sb.score is not None else "Projected champion"
        crown = (f'<div class="brk-champ"><small>{word}</small>'
                 f'{helmet_img(sb.winner[0], size=64)}<b>{html.escape(sb.winner[0])}</b></div>')
    else:
        crown = '<div class="brk-champ"><small>Champion</small><b>?</b></div>'

    def col(label, body, cls=""):
        return (f'<div class="brk-col{cls}"><div class="brk-round">{label}</div>'
                f'<div class="brk-stack">{body}</div></div>')

    afc = "".join(col(n, b) for n, b in zip(ROUND_NAMES[:3], cols["AFC"]))
    nfc = "".join(col(n, b) for n, b in zip(reversed(ROUND_NAMES[:3]), reversed(cols["NFC"])))
    mid = col(html.escape(super_bowl_name(season)),
              f'<div class="brk-trophy">{icon("trophy", 54)}</div>{sb_box}{crown}', " mid")
    cap = f'<div class="brk-caption">{html.escape(caption)}</div>' if caption else ""
    return (f'{BRACKET_CSS}<div class="brk-flip"><div class="brk-wrap"><div class="brk">'
            f'<div class="brk-conf afc">AFC</div><div class="brk-conf sbh"></div>'
            f'<div class="brk-conf nfc">NFC</div>'
            f'{afc}{mid}{nfc}</div></div>{cap}</div>')


BRACKET_CSS = """<style>
@keyframes brkFlip {
from { transform: perspective(1600px) rotateY(-90deg); opacity: 0; }
55% { opacity: 1; }
to { transform: perspective(1600px) rotateY(0deg); opacity: 1; }
}
.brk-flip { animation: brkFlip 0.7s cubic-bezier(.2,.7,.25,1) both; transform-origin: center; }
.brk-wrap {
background: var(--stock-dark);
border: 3px solid var(--ink); border-radius: 10px;
box-shadow: 5px 5px 0 var(--ink);
padding: 14px 12px 16px;
overflow-x: auto;
background-image: repeating-linear-gradient(135deg, rgba(42,33,25,.035) 0 6px, transparent 6px 12px);
}
.brk {
display: grid; min-width: 1060px;
grid-template-columns: repeat(3, minmax(0, 1fr)) 1.1fr repeat(3, minmax(0, 1fr));
grid-template-rows: auto auto;
column-gap: 8px;
}
.brk-conf {
font-family: var(--font-display); font-size: 1.5rem; letter-spacing: .04em;
color: var(--stock-light); text-align: center; padding: 3px 0 5px;
border: 2.5px solid var(--ink); border-radius: 6px; box-shadow: 3px 3px 0 var(--ink);
margin-bottom: 12px; text-shadow: 2px 2px 0 var(--ink);
}
.brk-conf.afc { grid-column: 1 / 4; background: var(--red); }
.brk-conf.nfc { grid-column: 5 / 8; background: var(--royal); }
.brk-conf.sbh { border: none; box-shadow: none; background: none; }
.brk-col { display: flex; flex-direction: column; min-height: 560px; }
.brk-round {
font-family: var(--font-label); font-weight: 700; font-size: .7rem;
letter-spacing: .12em; text-transform: uppercase; text-align: center; line-height: 1.15;
color: var(--ink-soft); border-bottom: 2px solid var(--ink); padding-bottom: 3px;
margin-bottom: 8px; min-height: 2.6em;
display: flex; align-items: flex-end; justify-content: center;
}
.brk-col.mid .brk-round { color: var(--red); font-size: .8rem; }
.brk-tag {
font-family: var(--font-label); font-weight: 700; font-size: .6rem;
letter-spacing: .14em; text-transform: uppercase; text-align: center;
background: var(--ink); color: var(--stock-light); padding: 2px 4px 1px;
white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.brk-game.con .brk-tag { background: var(--mustard); color: var(--ink); }
.brk-game.sb .brk-tag { background: var(--red); color: var(--stock-light); font-size: .64rem; }
.brk-stack { flex: 1; display: flex; flex-direction: column; justify-content: space-around; gap: 10px; }
.brk-col.mid .brk-stack { justify-content: center; gap: 12px; }
.brk-game {
background: var(--stock-light);
border: 2.5px solid var(--ink); border-radius: 6px;
box-shadow: 3px 3px 0 var(--ink);
overflow: hidden;
}
.brk-game.con { border-color: var(--ink); box-shadow: 4px 4px 0 var(--mustard), 4px 4px 0 1px var(--ink); }
.brk-game.sb { border-width: 3px; box-shadow: 5px 5px 0 var(--mustard), 5px 5px 0 2px var(--ink); }
.brk-team {
display: grid; grid-template-columns: 17px 34px minmax(0, 1fr) auto;
align-items: center; gap: 4px; padding: 4px 6px 4px 5px; min-height: 44px;
}
.brk-team + .brk-team { border-top: 1.5px dashed #b9a57d; }
.brk-team img.helmet { display: block; width: 34px; height: auto; filter: drop-shadow(1px 1px 0 rgba(42,33,25,.35)); }
.brk-seed {
width: 17px; height: 17px; border-radius: 50%;
background: var(--ink); color: var(--stock-light);
font-family: var(--font-label); font-weight: 700; font-size: .7rem;
display: flex; align-items: center; justify-content: center;
}
.brk-name { display: flex; flex-direction: column; line-height: 1.05; min-width: 0; }
.brk-name b { font-family: var(--font-display); font-weight: 400; font-size: .95rem; color: var(--ink); white-space: nowrap; }
.brk-name small {
font-family: var(--font-label); font-size: .66rem; letter-spacing: .06em;
color: var(--muted); white-space: nowrap;
}
.brk-name small em { font-style: normal; font-weight: 700; color: var(--red); }
.brk-num { font-family: var(--font-label); font-weight: 700; font-size: .85rem; color: var(--ink); white-space: nowrap; }
.brk-team.win { background: var(--mustard-soft); }
.brk-team.win .brk-seed { background: var(--red); }
.brk-team.lose { opacity: .5; }
.brk-team.lose img.helmet { filter: grayscale(.6); }
.brk-team.tbd .brk-seed { background: #b9a57d; }
.brk-team.tbd b { color: #a8946c; }
.brk-q {
width: 30px; height: 27px; margin: 0 2px; border: 2px dashed #b9a57d; border-radius: 16px 16px 6px 10px;
display: flex; align-items: center; justify-content: center;
font-family: var(--font-display); color: #b9a57d; font-size: .95rem;
}
.brk-game.bye { border-style: solid; }
.brk-bye {
font-family: var(--font-label); font-size: .64rem; letter-spacing: .14em; text-transform: uppercase;
text-align: center; background: var(--ink); color: var(--mustard); padding: 2px 0;
}
.brk-trophy { display: flex; justify-content: center; }
.brk-trophy svg { filter: drop-shadow(2px 2px 0 rgba(42,33,25,.4)); }
.brk-champ {
display: flex; flex-direction: column; align-items: center; gap: 2px;
background: var(--red); color: var(--stock-light);
border: 3px solid var(--ink); border-radius: 8px; box-shadow: 4px 4px 0 var(--ink);
padding: 6px 8px 8px; transform: rotate(-2deg);
}
.brk-champ small {
font-family: var(--font-label); font-weight: 700; font-size: .66rem;
letter-spacing: .18em; text-transform: uppercase; color: var(--mustard);
}
.brk-champ b { font-family: var(--font-display); font-weight: 400; font-size: 1.5rem; text-shadow: 2px 2px 0 var(--ink); }
.brk-champ img.helmet { filter: drop-shadow(2px 2px 0 rgba(0,0,0,.35)); }
.brk-caption { font-size: .8rem; color: var(--muted); margin-top: 10px; }
</style>"""


def seed_conferences(df, order: list) -> dict:
    """Seeds 1-7 in each conference from a standings-like frame.

    df needs team, conference and division columns plus the `order` columns,
    best first. Division winners take seeds 1-4, the next three best teams
    are the wild cards.
    """
    df = df.sort_values(order, ascending=False)
    out = {}
    for conf, c in df.groupby("conference"):
        leaders = c.drop_duplicates("division")
        rest = c[~c["team"].isin(leaders["team"])]
        out[conf] = leaders["team"].tolist()[:4] + rest["team"].tolist()[:3]
    return out


def flip_css(*keys: str) -> str:
    """CSS that flips a st.container(key=...) in, to match the bracket.

    The bracket turns on a real 3D rotation, but a container with a table in
    it can't: Streamlit's tables size themselves from their on-screen width as
    they appear, and a half-turned card is only a sliver wide, so the table
    would stay a sliver. Instead the container opens out from a vertical line
    down its middle (a clip, which leaves its width alone), which reads as the
    same card turning over.
    """
    sel = ", ".join(f".st-key-{k}" for k in keys)
    return ("<style>@keyframes brkReveal {"
            "from { clip-path: inset(0 50% 0 50%); opacity: .2; }"
            "to { clip-path: inset(0 0 0 0); opacity: 1; } }"
            f"{sel} {{ animation: brkReveal 0.55s cubic-bezier(.2,.7,.25,1) both; }}</style>")


def postseason_results(schedules, season: int) -> dict:
    """{frozenset({team, team}): {team: points}} for played playoff games."""
    ps = schedules[(schedules["season"] == season)
                   & schedules["game_type"].isin(["WC", "DIV", "CON", "SB"])
                   & schedules["home_score"].notna() & schedules["away_score"].notna()]
    return {frozenset((r.home_team, r.away_team)):
            {r.home_team: r.home_score, r.away_team: r.away_score}
            for r in ps.itertuples()}
