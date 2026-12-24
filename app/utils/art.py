"""Hand-drawn SVG artwork in the style of 1970s/80s football cards.

Everything here is original: thick warm-black ink outlines, flat spot colours
(red, mustard, kelly, royal, cream) and simple cartoon figures like the little
drawings on old card backs. No artwork is copied from real cards, so the site
owns all of it outright.

ICONS are 48x48 and used for page headers, sidebar links, home cards and the
mobile nav.

The card-back cartoons are hand-drawn pictures from a sheet of 20
(data/art/card_cartoons_sheet.webp), cut out by scripts/cut_card_cartoons.py
into app/static/cartoons/ and picked to suit the player's position.
"""
import base64
import zlib
from pathlib import Path
from urllib.parse import quote

INK = "#2a2119"
RED = "#c8322b"
MUSTARD = "#e8b43a"
CREAM = "#f8f0dc"
KELLY = "#2e8a49"
ROYAL = "#1f4f9a"
ORANGE = "#e0702a"
BROWN = "#8a4a24"
SKIN = "#f1c59b"

def _s(width=2.6):
    return f'stroke="{INK}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"'


_S = _s()


def _svg(body: str, box: str = "0 0 48 48") -> str:
    # One line, no blank lines: Markdown would read indented SVG as a code block
    body = " ".join(body.split())
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" fill="none">{body}</svg>'


_MVP_TROPHY = base64.b64encode(
    (Path(__file__).resolve().parent.parent / "static" / "cartoons" / "trophy_mvp.png").read_bytes()
).decode()
_BLANK_HELMET = base64.b64encode(
    (Path(__file__).resolve().parent.parent / "static" / "helmets" / "blank.png").read_bytes()
).decode()

# ── Icons ────────────────────────────────────────────────────────────────────
_ICONS = {
    # Grandstand with a pennant
    "home": f"""
        <path d="M6 40 V22 L24 10 L42 22 V40 Z" fill="{CREAM}" {_S}/>
        <path d="M14 40 V30 H34 V40" fill="{RED}" {_S}/>
        <path d="M14 34 H34" {_S}/>
        <path d="M24 10 V3" {_S}/><path d="M24 3 L33 5.5 L24 8 Z" fill="{MUSTARD}" {_S}/>
        <path d="M4 40 H44" {_S}/>""",
    # Three bars and a star
    "ratings": f"""
        <rect x="7" y="26" width="9" height="15" fill="{KELLY}" {_S}/>
        <rect x="19.5" y="18" width="9" height="23" fill="{MUSTARD}" {_S}/>
        <rect x="32" y="11" width="9" height="30" fill="{RED}" {_S}/>
        <path d="M4 41 H44" {_S}/>
        <path d="M11.5 8 l1.6 3.4 3.7.4-2.8 2.5.8 3.6-3.3-1.9-3.3 1.9.8-3.6-2.8-2.5 3.7-.4z" fill="{CREAM}" {_S}/>""",
    # Crystal ball
    "projections": f"""
        <circle cx="24" cy="21" r="14" fill="{ROYAL}" {_S}/>
        <path d="M16 15 Q19 10 24 10" stroke="{CREAM}" stroke-width="3" stroke-linecap="round"/>
        <path d="M27 22 l1.2 2.6 2.8.3-2.1 1.9.6 2.8-2.5-1.4-2.5 1.4.6-2.8-2.1-1.9 2.8-.3z" fill="{MUSTARD}" {_S}/>
        <path d="M13 37 H35 L32 43 H16 Z" fill="{MUSTARD}" {_S}/>""",
    "lock": f"""
        <path d="M16 22 V15 a8 8 0 0 1 16 0 V22" fill="none" {_s(3.2)}/>
        <rect x="10" y="21" width="28" height="21" rx="3" fill="{MUSTARD}" {_S}/>
        <circle cx="24" cy="30" r="3" fill="{INK}"/><path d="M24 31 V36" {_S}/>""",
    # Football jersey
    "jersey": f"""
        <path d="M17 6 Q24 11 31 6 L43 12 L39 22 L34 20 V42 H14 V20 L9 22 L5 12 Z" fill="{RED}" {_S}/>
        <path d="M17 6 Q24 13 31 6" {_S}/>
        <path d="M5 12 L9 22 M43 12 L39 22" {_S}/>
        <text x="24" y="35" text-anchor="middle" font-family="Alfa Slab One, Georgia, serif"
              font-size="15" fill="{CREAM}" stroke="{INK}" stroke-width="1">7</text>""",
    "schedule": f"""
        <rect x="6" y="9" width="36" height="33" rx="3" fill="{CREAM}" {_S}/>
        <path d="M6 12 a3 3 0 0 1 3-3 H39 a3 3 0 0 1 3 3 V19 H6 Z" fill="{RED}" {_S}/>
        <path d="M15 5 V13 M33 5 V13" {_S}/>
        <ellipse cx="24" cy="30.5" rx="8" ry="5" transform="rotate(-25 24 30.5)" fill="{BROWN}" {_S}/>
        <path d="M21 31 L27 29 M22.5 28.8 l1 2.6 M25 28 l1 2.6" stroke="{CREAM}" stroke-width="1.4" stroke-linecap="round"/>""",
    "trends": f"""
        <rect x="5" y="7" width="38" height="34" rx="3" fill="{CREAM}" {_S}/>
        <path d="M5 33 H43 M5 25 H43 M5 17 H43" stroke="{INK}" stroke-width="1" opacity=".35"/>
        <path d="M10 33 L18 24 L25 28 L36 14" stroke="{RED}" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M30 13 L37 13 L37 20" stroke="{RED}" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>""",
    "trophy": f"""
        <path d="M14 7 H34 V18 a10 10 0 0 1 -20 0 Z" fill="{MUSTARD}" {_S}/>
        <path d="M14 11 H8 Q8 21 16 23 M34 11 H40 Q40 21 32 23" {_S}/>
        <path d="M24 28 V34" {_S}/>
        <path d="M16 42 H32 L30 34 H18 Z" fill="{RED}" {_S}/>
        <path d="M20 12 V18" stroke="{CREAM}" stroke-width="2.6" stroke-linecap="round"/>""",
    "versus": f"""
        <path d="M24 4 L28.5 9.5 35.5 8 36.5 15 43 18 39.5 24 43 30 36.5 33 35.5 40 28.5 38.5 24 44 19.5 38.5 12.5 40 11.5 33 5 30 8.5 24 5 18 11.5 15 12.5 8 19.5 9.5 Z" fill="{RED}" {_S}/>
        <text x="24" y="29.5" text-anchor="middle" font-family="Alfa Slab One, Georgia, serif"
              font-size="14" fill="{CREAM}" stroke="{INK}" stroke-width="0.8">VS</text>""",
    "football": f"""
        <ellipse cx="24" cy="24" rx="19" ry="11.5" transform="rotate(-35 24 24)" fill="{BROWN}" {_S}/>
        <path d="M17 31 L31 17" stroke="{CREAM}" stroke-width="2.4" stroke-linecap="round"/>
        <path d="M20 24.5 l3.5 3.5 M23 21.5 l3.5 3.5 M26 18.5 l3.5 3.5" stroke="{CREAM}" stroke-width="2" stroke-linecap="round"/>
        <path d="M10.5 26 Q13 21 15 19 M37.5 22 Q35 27 33 29" stroke="{CREAM}" stroke-width="2" stroke-linecap="round"/>""",
    "report": f"""
        <rect x="9" y="8" width="30" height="35" rx="3" fill="{CREAM}" {_S}/>
        <rect x="17" y="4" width="14" height="8" rx="2" fill="{MUSTARD}" {_S}/>
        <path d="M14 21 l2.5 2.5 4.5-5 M14 31 l2.5 2.5 4.5-5" stroke="{KELLY}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M25 21 H34 M25 31 H34" {_S}/>
        <text x="33" y="42" text-anchor="middle" font-family="Alfa Slab One, Georgia, serif" font-size="11" fill="{RED}">A</text>""",
    "crown": f"""
        <path d="M6 16 L15 25 L24 10 L33 25 L42 16 L38 37 H10 Z" fill="{MUSTARD}" {_S}/>
        <rect x="9" y="37" width="30" height="6" fill="{RED}" {_S}/>
        <circle cx="24" cy="29" r="3" fill="{RED}" {_s(1.6)}/>
        <circle cx="6" cy="15" r="2.4" fill="{CREAM}" {_s(1.6)}/>
        <circle cx="24" cy="8.5" r="2.4" fill="{CREAM}" {_s(1.6)}/>
        <circle cx="42" cy="15" r="2.4" fill="{CREAM}" {_s(1.6)}/>""",
    "card": f"""
        <rect x="10" y="4" width="28" height="40" rx="3" fill="{CREAM}" {_S}/>
        <ellipse cx="24" cy="19" rx="9" ry="11" fill="{ROYAL}" {_S}/>
        <circle cx="24" cy="17" r="4" fill="{SKIN}" stroke="{INK}" stroke-width="1.6"/>
        <path d="M17 27 Q24 20 31 27" fill="{RED}" stroke="{INK}" stroke-width="1.6"/>
        <rect x="13" y="33" width="22" height="6" fill="{RED}" {_s(2)}/>""",
    "scoreboard": f"""
        <rect x="5" y="9" width="38" height="25" rx="3" fill="{INK}" {_S}/>
        <rect x="9" y="14" width="13" height="15" rx="1.5" fill="#3a2e22"/>
        <rect x="26" y="14" width="13" height="15" rx="1.5" fill="#3a2e22"/>
        <text x="15.5" y="26.5" text-anchor="middle" font-family="Oswald, Arial Narrow, sans-serif" font-weight="700" font-size="12" fill="{MUSTARD}">21</text>
        <text x="32.5" y="26.5" text-anchor="middle" font-family="Oswald, Arial Narrow, sans-serif" font-weight="700" font-size="12" fill="{MUSTARD}">17</text>
        <path d="M16 34 V43 M32 34 V43" {_S}/><path d="M10 43 H38" {_S}/>""",
    "axe": f"""
        <path d="M30 8 L40 18 L14 44 L9 39 Z" fill="{BROWN}" {_S}/>
        <path d="M22 6 Q34 4 38 14 L30 20 Q27 12 18 12 Z" fill="#c9c3b6" {_S}/>
        <path d="M24 9 Q31 9 34 14" stroke="{CREAM}" stroke-width="1.6" stroke-linecap="round"/>""",
    "mvp": f"""<image href="data:image/png;base64,{_MVP_TROPHY}" x="14" y="0" width="20" height="48"/>""",
    # The team-helmet art with its logo painted out (static/helmets/blank.png)
    "helmet": f"""<image href="data:image/png;base64,{_BLANK_HELMET}" x="0" y="1.6" width="48" height="44.8"/>""",
}

# Which icon each page header uses (keyed by the render_sidebar_nav current_page
# slug) and each sidebar link uses (keyed by the link's href).
PAGE_ICONS = {
    "Home": "home", "Team_Ratings": "ratings", "Record_Predictions": "projections",
    "Player_Stats": "jersey", "Schedule": "schedule", "Historical": "trends",
    "Fantasy": "trophy", "Player_Comparison": "versus", "Draft_Simulator": "football",
    "Board_Report_Card": "report", "Fantasy_Football_League": "crown",
    "Player_Search": "card", "Weekly_Matchups": "scoreboard", "Chopped_Survivor": "axe",
    "Team_Profile": "helmet", "Fantasy_Predictions": "projections",
    "Current_Standings": "trophy", "Historical_Player_Stats": "trends", "MINT_Example": "report",
    "QB_Rankings": "versus",
    "MVP_Marble_Race": "mvp",
    "Head_to_Head": "versus",
}


def icon(name: str, size: int = 48) -> str:
    """Inline SVG icon markup, sized in px."""
    return _svg(_ICONS[name]).replace("<svg ", f'<svg width="{size}" height="{size}" ', 1)


def icon_uri(name: str) -> str:
    """The icon as a CSS url() value, for backgrounds."""
    return f'url("data:image/svg+xml;utf8,{quote(_svg(_ICONS[name]))}")'


# ── Card-back cartoons ───────────────────────────────────────────────────────
_TOON_DIR = Path(__file__).resolve().parent.parent / "static" / "cartoons"
_TOON_URL = "app/static/cartoons"

_DEFENCE = ["tackle", "wrap_tackle", "fumble", "ref_flag"]
_OFFICIALS = ["ref_whistle", "ref_first_down", "chain_gang", "ref_timeout", "ref_hips", "coach"]

# The cartoons that suit each position, most fitting first
TOONS_BY_POSITION = {
    "QB": ["qb_pass", "ref_touchdown", "center_snap"],
    "RB": ["runner", "stiff_arm", "dive_pylon", "wrap_tackle"],
    "FB": ["stiff_arm", "runner", "wrap_tackle"],
    "WR": ["diving_catch", "high_catch", "dive_pylon", "ref_touchdown"],
    "TE": ["high_catch", "stiff_arm", "ref_touchdown"],
    "K": ["field_goal"], "PK": ["field_goal"],
    "P": ["punt"],
    "C": ["center_snap"], "G": ["center_snap"], "T": ["center_snap"],
    "OL": ["center_snap"], "OT": ["center_snap"], "OG": ["center_snap"],
    **{pos: _DEFENCE for pos in
       ["DL", "DE", "DT", "NT", "LB", "OLB", "ILB", "MLB", "DB", "CB", "S", "SS", "FS"]},
}


def cartoon_for(pos: str, seed: str = "") -> str:
    """The name of a cartoon that suits the position.

    `seed` (say the player's name and season) picks among the position's
    cartoons, so different cards show different pictures but one card always
    shows the same one.
    """
    pool = TOONS_BY_POSITION.get(str(pos).upper(), _OFFICIALS)
    return pool[zlib.crc32(seed.encode()) % len(pool)]


def cartoon(name: str, width: int = 120) -> str:
    """An <img> of the named card-back cartoon (class "toon-img")."""
    path = _TOON_DIR / f"{name}.png"
    if not path.exists():
        name, path = "ref_whistle", _TOON_DIR / "ref_whistle.png"
    st = path.stat()
    return (f'<img class="toon-img" src="{_TOON_URL}/{name}.png?v={int(st.st_mtime)}{st.st_size}" '
            f'width="{width}" alt="">')
