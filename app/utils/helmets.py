"""80s-style two-bar helmet icons for every team, in their current colours.

Drawn like the helmet art on 1970s/80s cards and posters: a glossy shell in
profile facing right, thick ink outline, a centre stripe and a two-bar
facemask. The team's own logo (the same image the site already shows) sits on
the side. Teams whose helmet *is* a painted design rather than a decal — the
Bengals' tiger stripes, the Rams' and Vikings' horns, the Eagles' wings, the
Browns' plain shell — get that design drawn instead of a logo.

HELMETS holds each team's current primary helmet: shell colour, facemask
colour and stripe layers (outermost first, as (colour, width) pairs).
"""
import html
import uuid

INK = "#2a2119"

NAVY = "#0b1f3a"
WHITE = "#f7f5ef"
BLACK = "#141414"
GRAY = "#9a9a96"

# abbr: shell, facemask, stripes [(colour, width), ...], special design or None
HELMETS = {
    "ARI": dict(shell=WHITE,     mask=BLACK,     stripes=[]),
    "ATL": dict(shell=BLACK,     mask=BLACK,     stripes=[]),
    "BAL": dict(shell=BLACK,     mask=BLACK,     stripes=[]),
    "BUF": dict(shell=WHITE,     mask="#00338D", stripes=[("#00338D", 13), ("#C60C30", 7)]),
    "CAR": dict(shell="#a5acaf", mask=BLACK,     stripes=[]),
    "CHI": dict(shell="#0B162A", mask="#0B162A", stripes=[(WHITE, 11), ("#E64100", 6)]),
    "CIN": dict(shell="#FB4F14", mask=BLACK,     stripes=[], art="tiger"),
    "CLE": dict(shell="#FF3C00", mask="#311D00", stripes=[("#311D00", 13), (WHITE, 9), ("#311D00", 5)], art="plain"),
    "DAL": dict(shell="#b0b7bc", mask="#041E42", stripes=[("#041E42", 13), (WHITE, 9), ("#041E42", 5)]),
    "DEN": dict(shell="#0A2343", mask="#0A2343", stripes=[]),
    "DET": dict(shell="#b0b7bc", mask="#0076B6", stripes=[]),
    "GB":  dict(shell="#FFB612", mask="#203731", stripes=[("#203731", 13), (WHITE, 9), ("#203731", 5)]),
    "HOU": dict(shell="#03202F", mask="#03202F", stripes=[]),
    "IND": dict(shell=WHITE,     mask="#002C5F", stripes=[("#002C5F", 7)]),
    "JAX": dict(shell=BLACK,     mask=BLACK,     stripes=[]),
    "KC":  dict(shell="#E31837", mask=WHITE,     stripes=[(WHITE, 11), ("#E31837", 5)]),
    "LAC": dict(shell=WHITE,     mask="#0080C6", stripes=[]),
    "LAR": dict(shell="#003594", mask="#003594", stripes=[], art="ram"),
    "LV":  dict(shell="#a5acaf", mask=BLACK,     stripes=[(BLACK, 8)]),
    "MIA": dict(shell=WHITE,     mask="#005778", stripes=[("#008E97", 11), ("#FC4C02", 5)]),
    "MIN": dict(shell="#4F2683", mask="#4F2683", stripes=[], art="viking"),
    "NE":  dict(shell="#b0b7bc", mask="#002244", stripes=[]),
    "NO":  dict(shell="#D3BC8D", mask=BLACK,     stripes=[(WHITE, 11), (BLACK, 6)]),
    "NYG": dict(shell="#0B2265", mask=GRAY,      stripes=[]),
    "NYJ": dict(shell="#125740", mask=WHITE,     stripes=[]),
    "PHI": dict(shell="#004C54", mask=BLACK,     stripes=[], art="wings"),
    "PIT": dict(shell=BLACK,     mask=BLACK,     stripes=[("#FFB612", 7)]),
    "SF":  dict(shell="#B3995D", mask="#AA0000", stripes=[("#AA0000", 13), (WHITE, 8), ("#AA0000", 4)]),
    "SEA": dict(shell="#002244", mask="#002244", stripes=[("#A5ACAF", 9), ("#69BE28", 4)]),
    "TB":  dict(shell="#34302B", mask=BLACK,     stripes=[]),
    "TEN": dict(shell="#0C2340", mask="#0C2340", stripes=[]),
    "WAS": dict(shell="#5A1414", mask=BLACK,     stripes=[]),
}
HELMETS["LA"] = HELMETS["LAR"]

# Shell outline, facing right, traced point by point from vintage two-bar
# helmet art (viewBox 0 0 350 330): a round dome, a rounded rear corner and a
# nearly flat rear edge, then the S-curve dropping into the hanging jaw flap,
# which curves up the front of the jaw into the scooped face opening under a
# rounded brow.
_SHELL = ("M150 11 C200 11 250 30 272 62 C290 90 297 130 296 160 "
          "C296 172 296 180 293 185 C270 185 250 191 241 205 "
          "C233 216 231 236 232 252 C232 278 220 298 198 306 "
          "C178 313 150 310 128 298 C104 284 90 258 74 250 "
          "C56 244 34 244 20 238 C14 222 12 190 13 165 "
          "C14 110 30 60 70 32 C95 16 120 11 150 11 Z")
# Rolled rim along the bottom edge, inset from the outline
_RIM = ("M24 226 C40 231 58 232 76 238 C98 247 112 270 132 284 "
        "C152 296 178 299 196 292 C214 284 222 268 222 248")
# The crown line a centre stripe follows, front brow over the top to the back
_CROWN = "M283 178 C284 120 276 80 250 54 C222 28 186 24 150 24 C100 24 58 44 38 92 C26 120 25 180 27 228"
# Painted designs were drawn on an older 120-unit shell: this maps them on
_ART_FIT = "matrix(2.85 0 0 3.3 -6 -10)"
_W, _H = 350, 330
_S = 2.8   # stroke scale relative to the old 120-unit drawing


def _art(kind: str) -> str:
    """Painted helmet designs drawn in place of a logo decal."""
    if kind == "tiger":
        return "".join(
            f'<path d="{d}" fill="{BLACK}"/>' for d in [
                "M30 14 Q40 26 34 40 Q42 28 40 12 Z", "M48 9 Q56 24 50 38 Q60 24 58 8 Z",
                "M68 9 Q74 22 66 34 Q80 22 76 10 Z", "M86 16 Q88 28 80 36 Q94 28 94 20 Z",
                "M16 40 Q30 44 30 58 Q36 44 20 34 Z", "M44 52 Q58 50 62 62 Q60 46 46 46 Z",
                "M70 44 Q82 44 86 52 Q84 40 72 38 Z"])
    if kind == "viking":
        # White horn with gold trim sweeping up and back from the ear
        return (f'<path d="M74 54 C56 52 40 40 34 14 C48 32 60 38 78 40 Z" '
                f'fill="{WHITE}" stroke="#FFC62F" stroke-width="3" stroke-linejoin="round"/>')
    if kind == "ram":
        # Gold horn curling from the brow over the crown and round the ear
        return ('<path d="M100 40 C96 18 70 12 52 18 C34 24 30 46 42 56 C52 64 66 58 64 48 '
                'C62 40 52 40 50 46" fill="none" stroke="#FFD100" stroke-width="7" '
                'stroke-linecap="round"/>'
                '<path d="M100 40 C96 18 70 12 52 18 C34 24 30 46 42 56" fill="none" '
                'stroke="#fff6c2" stroke-width="2" stroke-linecap="round" opacity=".6"/>')
    if kind == "wings":
        # Silver wing swept back from the brow, feathers trailing
        return (f'<path d="M102 40 C88 22 62 16 36 22 L46 28 L30 32 L44 36 L26 42 L46 44 '
                f'C62 40 80 38 102 46 Z" fill="#c4c8cb" stroke="{WHITE}" stroke-width="2" '
                f'stroke-linejoin="round"/>')
    return ""


def helmet_svg(abbr: str, logo_url: str = None, size: int = 56, flip: bool = False) -> str:
    """Inline SVG of the team's helmet, `size` px wide.

    flip=True faces it left (for the home side of a matchup). The shell turns
    round but a logo decal does not, so lettered logos never read backwards.
    """
    spec = HELMETS.get(str(abbr).upper())
    if spec is None:
        spec = dict(shell="#b0b7bc", mask=GRAY, stripes=[])
    # Unique per call: Streamlit can leave a stale, hidden copy of a block in
    # the page, and a clip-path that resolves to the hidden copy draws nothing.
    cid = f"hc{uuid.uuid4().hex[:10]}"
    shell = spec["shell"]

    stripes = "".join(
        f'<path d="{_CROWN}" stroke="{c}" stroke-width="{w * 2.3}" fill="none" stroke-linecap="butt"/>'
        for c, w in spec["stripes"])

    art = spec.get("art")
    logo = ""
    if art:
        decal = f'<g transform="{_ART_FIT}">{_art(art)}</g>'
    elif logo_url:
        decal = ""
        # Mirror axis is the middle of the viewBox
        lx = _W - 70 - 150 if flip else 70
        logo = (f'<image href="{html.escape(logo_url)}" x="{lx}" y="40" width="150" height="140" '
                f'preserveAspectRatio="xMidYMid meet"/>')
    else:
        decal = ""
        logo = (f'<text x="{_W - 150 if flip else 150}" y="135" text-anchor="middle" font-family="Alfa Slab One, Georgia, serif" '
                 f'font-size="54" fill="{WHITE}" stroke="{INK}" stroke-width="2.5">{html.escape(str(abbr))}</text>')

    m = spec["mask"]
    # Two-bar facemask, as on the reference art: both bars leave one clip on
    # the jaw flap and fan apart — the upper bar running level, the lower bar
    # angling down — joined by a slanted front upright, with rounded ends.
    # Drawn twice — ink underneath, colour on top — so it reads on any shell.
    bars = "M172 258 L334 258 M178 268 C230 285 280 300 322 312 M334 258 L322 312"
    mask = (f'<path d="{bars}" stroke="{INK}" stroke-width="21" stroke-linecap="round" '
            f'stroke-linejoin="round" fill="none"/>'
            f'<path d="{bars}" stroke="{m}" stroke-width="12" stroke-linecap="round" '
            f'stroke-linejoin="round" fill="none"/>'
            f'<path d="M190 254 L320 254" stroke="#fff" stroke-width="3" stroke-linecap="round" opacity=".35"/>'
            f'<rect x="156" y="246" width="40" height="28" rx="8" fill="{m}" stroke="{INK}" stroke-width="5"/>'
            f'<circle cx="166" cy="260" r="4.5" fill="{INK}" opacity=".7"/>'
            f'<circle cx="186" cy="260" r="4.5" fill="{INK}" opacity=".7"/>')

    body = (
        f'<defs><clipPath id="{cid}"><path d="{_SHELL}"/></clipPath></defs>'
        f'<path d="{_SHELL}" fill="{shell}"/>'
        f'<g clip-path="url(#{cid})">{stripes}{decal}'
        # Shading along the lower shell and jaw, gloss high on the dome
        f'<path d="M0 190 C70 250 170 290 300 210 L330 340 H0 Z" fill="#000" opacity=".14"/>'
        f'<path d="M52 118 C62 76 96 44 140 34" stroke="#fff" stroke-width="13" '
        f'stroke-linecap="round" fill="none" opacity=".45"/></g>'
        f'<path d="{_RIM}" fill="none" stroke="{INK}" stroke-width="4" stroke-linecap="round" opacity=".35"/>'
        f'<path d="{_SHELL}" fill="none" stroke="{INK}" stroke-width="8" stroke-linejoin="round"/>'
        f'<circle cx="155" cy="215" r="13" fill="{INK}" opacity=".85"/>'
        f'{mask}'
    )
    if flip:
        body = f'<g transform="translate({_W} 0) scale(-1 1)">{body}</g>'
    body += logo
    h = round(size * _H / _W)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_W} {_H}" width="{size}" '
            f'height="{h}" class="helmet" role="img" aria-label="{html.escape(str(abbr))} helmet">'
            f'{body}</svg>')
