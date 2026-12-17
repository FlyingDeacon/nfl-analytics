"""Hand-drawn SVG artwork in the style of 1970s/80s football cards.

Everything here is original: thick warm-black ink outlines, flat spot colours
(red, mustard, kelly, royal, cream) and simple cartoon figures like the little
drawings on old card backs. No artwork is copied from real cards, so the site
owns all of it outright.

ICONS are 48x48 and used for page headers, sidebar links, home cards and the
mobile nav. CARTOONS are 140x120 card-back panels picked by position.
"""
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
    "helmet": f"""
        <path d="M8 30 C6 16 16 7 27 7 C38 7 44 15 42 25 L35 26 L33 32 L21 34 C16 38 10 36 8 30 Z" fill="{RED}" {_S}/>
        <path d="M20 8 C14 12 11 19 12 27" stroke="{CREAM}" stroke-width="3" stroke-linecap="round"/>
        <circle cx="25" cy="24" r="2.6" fill="{INK}"/>
        <path d="M35 26 H45 M33 31 H45 M44 24 V34" stroke="#9a948a" stroke-width="2.6" stroke-linecap="round"/>""",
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
}


def icon(name: str, size: int = 48) -> str:
    """Inline SVG icon markup, sized in px."""
    return _svg(_ICONS[name]).replace("<svg ", f'<svg width="{size}" height="{size}" ', 1)


def icon_uri(name: str) -> str:
    """The icon as a CSS url() value, for backgrounds."""
    return f'url("data:image/svg+xml;utf8,{quote(_svg(_ICONS[name]))}")'


# ── Card-back cartoons ───────────────────────────────────────────────────────
def _head(cx, cy, jersey):
    """Cartoon head in a helmet, facing right."""
    return f"""
        <circle cx="{cx}" cy="{cy}" r="11" fill="{SKIN}" {_S}/>
        <path d="M{cx-11} {cy+1} A11 11 0 0 1 {cx+11} {cy-2} L{cx+3} {cy-1} Z" fill="{jersey}" {_S}/>
        <path d="M{cx+5} {cy+1} H{cx+14} M{cx+13} {cy-1} V{cy+8} M{cx+5} {cy+6} H{cx+14}" stroke="#9a948a" stroke-width="2" stroke-linecap="round"/>
        <circle cx="{cx+6}" cy="{cy+3}" r="1.3" fill="{INK}"/>
        <path d="M{cx+3} {cy+7} q3 2 6 0" stroke="{INK}" stroke-width="1.5" stroke-linecap="round"/>"""


def _ball(cx, cy, rot=-30, rx=8, ry=5):
    return f"""
        <ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" transform="rotate({rot} {cx} {cy})" fill="{BROWN}" {_S}/>
        <path d="M{cx-3} {cy} H{cx+3}" transform="rotate({rot} {cx} {cy})" stroke="{CREAM}" stroke-width="1.5" stroke-linecap="round"/>"""


def _ground():
    return f'<path d="M8 112 H132" {_S}/><path d="M20 116 H40 M70 116 H95" stroke="{INK}" stroke-width="1.5" stroke-linecap="round" opacity=".5"/>'


_CARTOONS = {
    # Quarterback winding up to throw
    "passer": lambda c: f"""
        {_ground()}
        <path d="M58 50 L66 50 L76 82 L52 82 Z" fill="{c}" {_S}/>
        <text x="64" y="74" text-anchor="middle" font-family="Alfa Slab One, Georgia, serif" font-size="12" fill="{CREAM}">12</text>
        <path d="M56 82 L48 110 M72 82 L84 110" {_s(4)}/>
        <path d="M58 54 L40 38 L36 22" {_s(4)}/>
        <path d="M70 54 L88 62" {_s(4)}/>
        {_head(64, 38, c)}
        {_ball(34, 18, -40)}
        <path d="M22 12 q-6 4-4 10 M16 20 q-4 3-2 8" stroke="{INK}" stroke-width="1.8" stroke-linecap="round" fill="none"/>""",
    # Running back in full stride, ball tucked
    "runner": lambda c: f"""
        {_ground()}
        <path d="M14 58 H34 M10 70 H30 M16 82 H34" stroke="{INK}" stroke-width="2.2" stroke-linecap="round"/>
        <path d="M58 50 L72 46 L84 76 L60 82 Z" fill="{c}" {_S}/>
        <text x="70" y="70" text-anchor="middle" font-family="Alfa Slab One, Georgia, serif" font-size="12" fill="{CREAM}">32</text>
        <path d="M62 82 L44 96 L40 110 M80 78 L96 92 L112 90" {_s(4)}/>
        <path d="M60 56 L46 66" {_s(4)}/>
        {_ball(80, 62, -20)}
        <path d="M74 54 L86 60" {_s(4)}/>
        {_head(72, 36, c)}""",
    # Receiver leaping for the ball
    "catcher": lambda c: f"""
        {_ground()}
        <path d="M60 52 L74 52 L78 84 L56 84 Z" fill="{c}" {_S}/>
        <text x="67" y="76" text-anchor="middle" font-family="Alfa Slab One, Georgia, serif" font-size="12" fill="{CREAM}">88</text>
        <path d="M58 84 L50 100 L56 108 M76 84 L88 96" {_s(4)}/>
        <path d="M62 56 L54 26 M72 56 L80 26" {_s(4)}/>
        {_head(67, 40, c)}
        {_ball(67, 16, 0, 10, 6)}
        <path d="M50 8 l-6 -4 M84 8 l6 -4 M67 2 V-2" stroke="{INK}" stroke-width="1.8" stroke-linecap="round"/>""",
    # Referee signalling touchdown
    "referee": lambda c: f"""
        {_ground()}
        <path d="M56 50 H84 L82 86 H58 Z" fill="{CREAM}" {_S}/>
        <path d="M62 50 V86 M70 50 V86 M78 50 V86" stroke="{INK}" stroke-width="3"/>
        <path d="M60 86 L56 110 M80 86 L84 110" {_s(4)}/>
        <path d="M58 54 L44 16 M82 54 L96 16" {_s(4)}/>
        <circle cx="44" cy="14" r="3.5" fill="{SKIN}" {_s(1.8)}/>
        <circle cx="96" cy="14" r="3.5" fill="{SKIN}" {_s(1.8)}/>
        <circle cx="70" cy="38" r="11" fill="{SKIN}" {_S}/>
        <path d="M59 35 A11 11 0 0 1 81 35 Z" fill="{INK}"/>
        <path d="M58 35 H86" {_S}/>
        <circle cx="66" cy="40" r="1.3" fill="{INK}"/><circle cx="74" cy="40" r="1.3" fill="{INK}"/>
        <ellipse cx="70" cy="45" rx="2.6" ry="2" fill="{INK}"/>
        <path d="M100 30 l8 -4 M100 22 l9 0 M34 30 l-8 -4 M34 22 l-9 0" stroke="{INK}" stroke-width="1.8" stroke-linecap="round"/>""",
}


def cartoon(kind: str, jersey: str = RED, width: int = 120) -> str:
    """A card-back cartoon panel: 'passer', 'runner', 'catcher' or 'referee'."""
    body = _CARTOONS.get(kind, _CARTOONS["referee"])(jersey)
    return _svg(body, "0 -6 140 126").replace("<svg ", f'<svg width="{width}" ', 1)


def cartoon_for_position(pos: str) -> str:
    return {"QB": "passer", "RB": "runner", "FB": "runner",
            "WR": "catcher", "TE": "catcher"}.get(str(pos).upper(), "referee")
