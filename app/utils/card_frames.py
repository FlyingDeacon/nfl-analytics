"""Vector 80s card-front frames, one design per team, in the team's colours.

Every frame is drawn as SVG on a 240 x 330 card, so it stays sharp at any
size. A frame is the coloured card with the photo window cut through it
(even-odd fill), trim around the window, and the period touches of the old
fronts: a banner with the team's name, corner stripes, an arch, side tabs,
a chevron, one round medallion holding the team's helmet, and a ribbon or
plaque for the player's name.

The photo window is the same on every card: 200 x 250 of the 240 x 330 card,
exactly 4:5 portrait (PHOTO_SPEC below), so one photo size fills any team.
The team banner sits in a band above the window, never over the player.

frame(team) returns the SVG and where things sit, as fractions of the card:
  window  the photo window's box (the photo goes behind the frame there)
  plate   the name ribbon or plaque, and whether it is dark (light lettering)
  tilt    degrees the name plate is turned
  medal   the round medallion that holds the helmet
"""
from __future__ import annotations

import math

W, H = 240, 330
INK = "#2a2119"
CREAM = "#f6f0de"
WHITE = "#ffffff"

# Primary, secondary, trim: each team's own colours
COLORS = {
    "ARI": ("#97233F", "#2a2119", "#FFB612"), "ATL": ("#A71930", "#1d1d1d", "#A5ACAF"),
    "BAL": ("#241773", "#1d1d1d", "#9E7C0C"), "BUF": ("#00338D", "#C60C30", WHITE),
    "CAR": ("#0085CA", "#101820", "#BFC0BF"), "CHI": ("#0B162A", "#C83803", WHITE),
    "CIN": ("#FB4F14", "#1d1d1d", WHITE),     "CLE": ("#311D00", "#FF3C00", "#D9B98C"),
    "DAL": ("#041E42", "#869397", WHITE),     "DEN": ("#FB4F14", "#002244", WHITE),
    "DET": ("#0076B6", "#B0B7BC", WHITE),     "GB":  ("#203731", "#FFB612", WHITE),
    "HOU": ("#03202F", "#A71930", WHITE),     "IND": ("#002C5F", "#A2AAAD", WHITE),
    "JAX": ("#006778", "#101820", "#D7A22A"), "KC":  ("#E31837", "#FFB81C", WHITE),
    "LV":  ("#1d1d1d", "#A5ACAF", WHITE),     "LAC": ("#0080C6", "#FFC20E", WHITE),
    "LAR": ("#003594", "#FFA300", "#FFD100"), "MIA": ("#008E97", "#FC4C02", WHITE),
    "MIN": ("#4F2683", "#FFC62F", WHITE),     "NE":  ("#002244", "#C60C30", "#B0B7BC"),
    "NO":  ("#101820", "#D3BC8D", WHITE),     "NYG": ("#0B2265", "#A71930", "#A5ACAF"),
    "NYJ": ("#125740", "#1d1d1d", WHITE),     "PHI": ("#004C54", "#A5ACAF", "#1d1d1d"),
    "PIT": ("#101820", "#FFB612", WHITE),     "SF":  ("#AA0000", "#B3995D", WHITE),
    "SEA": ("#002244", "#69BE28", "#A5ACAF"), "TB":  ("#D50A0A", "#FF7900", "#34302B"),
    "TEN": ("#0C2340", "#4B92DB", "#C8102E"), "WAS": ("#5A1414", "#FFB612", WHITE),
}
NICKNAMES = {
    "ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers",
    "CHI": "Bears", "CIN": "Bengals", "CLE": "Browns", "DAL": "Cowboys", "DEN": "Broncos",
    "DET": "Lions", "GB": "Packers", "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars",
    "KC": "Chiefs", "LV": "Raiders", "LAC": "Chargers", "LAR": "Rams", "MIA": "Dolphins",
    "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants", "NYJ": "Jets",
    "PHI": "Eagles", "PIT": "Steelers", "SF": "49ers", "SEA": "Seahawks", "TB": "Buccaneers",
    "TEN": "Titans", "WAS": "Commanders",
}
# The photo every card front takes, the same for all 32 teams
PHOTO_SPEC = dict(
    aspect="4:5 portrait", size_px=(1200, 1500), min_px=(800, 1000),
    # Keep the player inside this box (fractions of the photo): the name plate
    # covers the foot and the helmet medallion one lower corner; the top is clear
    safe=(0.12, 0.03, 0.88, 0.82),
)
# Corner radius of the card, shared by the art and the page's drop shadow
RADIUS = 4


# ── Colour helpers ───────────────────────────────────────────────────────────

def _rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _shade(c, f):
    """Darker (f < 1) or lighter toward white (f > 1)."""
    r, g, b = _rgb(c)
    if f <= 1:
        return "#%02x%02x%02x" % tuple(int(v * f) for v in (r, g, b))
    k = f - 1
    return "#%02x%02x%02x" % tuple(int(v + (255 - v) * k) for v in (r, g, b))


def _dark(c):
    r, g, b = _rgb(c)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) < 140


# ── Shapes ───────────────────────────────────────────────────────────────────

def _pts(*xy):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)


def _poly(fill, *xy, sw=1.4):
    return f'<polygon points="{_pts(*xy)}" fill="{fill}" stroke="{INK}" stroke-width="{sw}" stroke-linejoin="round"/>'


def ribbon(x0, x1, y, h, fill):
    """A banner with forked tails folded behind each end."""
    d = _shade(fill, 0.68)
    t = 7
    return "".join([
        _poly(d, (x0 - 20, y + t), (x0 + 8, y + t), (x0 + 8, y + h + t), (x0 - 20, y + h + t), (x0 - 11, y + t + h / 2)),
        _poly(d, (x1 + 20, y + t), (x1 - 8, y + t), (x1 - 8, y + h + t), (x1 + 20, y + h + t), (x1 + 11, y + t + h / 2)),
        _poly(_shade(fill, 0.5), (x0, y + h), (x0 + 8, y + h + t), (x0 + 8, y + h)),
        _poly(_shade(fill, 0.5), (x1, y + h), (x1 - 8, y + h + t), (x1 - 8, y + h)),
        f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="{h}" fill="{fill}" stroke="{INK}" stroke-width="1.5"/>',
        f'<line x1="{x0 + 4}" y1="{y + 3.5}" x2="{x1 - 4}" y2="{y + 3.5}" stroke="{_shade(fill, 1.35)}" stroke-width="1.2"/>',
    ])


def plaque(x0, x1, y, h, fill=CREAM, edge=INK):
    """An octagonal name plaque with a double edge."""
    c = 7
    pts = ((x0 + c, y), (x1 - c, y), (x1, y + c), (x1, y + h - c), (x1 - c, y + h),
           (x0 + c, y + h), (x0, y + h - c), (x0, y + c))
    return (f'<polygon points="{_pts(*pts)}" fill="{fill}" stroke="{edge}" stroke-width="4"/>'
            f'<polygon points="{_pts(*pts)}" fill="none" stroke="{INK}" stroke-width="1.2"/>')


def bar(x0, x1, y, h, fill, edge=INK):
    return f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="{h}" fill="{fill}" stroke="{edge}" stroke-width="2"/>'


def slant_band(x0, y0, x1, y1, h, fill):
    """A band from (x0, y0) to (x1, y1), h thick, with a notched tail."""
    ang = math.atan2(y1 - y0, x1 - x0)
    nx, ny = -math.sin(ang) * h, math.cos(ang) * h
    tx, ty = math.cos(ang) * 10, math.sin(ang) * 10
    return _poly(fill, (x0, y0), (x1, y1), (x1 - tx * 0.9 + nx / 2, y1 - ty * 0.9 + ny / 2),
                 (x1 + nx, y1 + ny), (x0 + nx, y0 + ny))







def medal(cx, cy, r, ring):
    return (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{CREAM}" stroke="{ring}" stroke-width="6"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r + 3}" fill="none" stroke="{INK}" stroke-width="1.4"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{r - 3}" fill="none" stroke="{INK}" stroke-width="0.9"/>')


def diag(corner, off, t, fill):
    """A stripe across one corner, parallel to the diagonal, `off` in from it."""
    if corner == "tl":
        p = ((0, off), (off, 0), (off + t, 0), (0, off + t))
    elif corner == "tr":
        p = ((W - off, 0), (W, off), (W, off + t), (W - off - t, 0))
    elif corner == "bl":
        p = ((0, H - off), (off, H), (off + t, H), (0, H - off - t))
    else:
        p = ((W - off, H), (W, H - off), (W, H - off - t), (W - off - t, H))
    return _poly(fill, *p, sw=1.2)


def side_tabs(y, h, fill, x=20):
    return (f'<rect x="0" y="{y}" width="{x}" height="{h}" fill="{fill}" stroke="{INK}" stroke-width="1.2"/>'
            f'<rect x="{W - x}" y="{y}" width="{x}" height="{h}" fill="{fill}" stroke="{INK}" stroke-width="1.2"/>')


def pinstripes(fill, y0=46, y1=250, xs=(4, 8)):
    out = []
    for x in xs:
        out.append(f'<line x1="{x}" y1="{y0}" x2="{x}" y2="{y1}" stroke="{fill}" stroke-width="2"/>')
        out.append(f'<line x1="{W - x}" y1="{y0}" x2="{W - x}" y2="{y1}" stroke="{fill}" stroke-width="2"/>')
    return "".join(out)


def hatch(team, fill, kind="cross"):
    """A fill pattern for the border: crosshatch or a fine grid."""
    pid = f"pat-{team}"
    if kind == "cross":
        body = (f'<path d="M0,0 L12,12 M12,0 L0,12" stroke="{fill}" stroke-width="1.3" opacity=".55"/>')
        size = 12
    else:
        body = (f'<path d="M0,0 H6 M0,0 V6" stroke="{fill}" stroke-width="0.8" opacity=".45"/>')
        size = 6
    defs = (f'<defs><pattern id="{pid}" width="{size}" height="{size}" patternUnits="userSpaceOnUse">'
            f'{body}</pattern></defs>')
    return defs, f'<rect width="{W}" height="{H}" fill="url(#{pid})"/>'


# ── Window shapes ────────────────────────────────────────────────────────────

def rect_window(x0=12, y0=12, x1=228, y1=304, r=6):
    path = (f"M{x0 + r},{y0} H{x1 - r} Q{x1},{y0} {x1},{y0 + r} V{y1 - r} Q{x1},{y1} {x1 - r},{y1} "
            f"H{x0 + r} Q{x0},{y1} {x0},{y1 - r} V{y0 + r} Q{x0},{y0} {x0 + r},{y0} Z")
    return path, (x0, y0, x1, y1)


def arch_window(x0=20, y0=54, x1=220, y1=304, rise=30):
    path = (f"M{x0},{y0 + rise} Q{(x0 + x1) / 2},{y0 - rise * 0.9} {x1},{y0 + rise} "
            f"V{y1} H{x0} Z")
    return path, (x0, y0, x1, y1)


# ── The 32 designs ───────────────────────────────────────────────────────────

# Medallion spots: the helmet sits in one per card, low on the photo's corner
BL, BR = (40, 254), (200, 254)
# The standard photo window, the same on every card: 200 x 250, exactly 4:5.
# It starts below the band across the top of the card that carries the team
# banner, so nothing but the corner medallion and the name plate at the foot
# ever sits over the photo
WIN = (20, 54, 220, 304)


def _design(team):
    """Pieces of one team's frame.

    Every card shares the same 4:5 photo window, so one photo size fits all
    32. On top of it sit the team-name banner, one helmet medallion low in a
    corner, and the player's name plate at the foot; stripes and tabs keep to
    the corners and the rim so the middle of the photo stays clear.
    """
    P, S, T = COLORS[team]
    d = dict(base=P, pattern=None, window=rect_window(*WIN), trim=T, under=[], over=[],
             banner=("ribbon", 44, 196, 14, 28, S), plate=("ribbon", 34, 206, 282, 28, S),
             tilt=0, medal=(*BR, 22, S))

    if team == "ARI":      # cream card, red slanted banner
        d.update(base=CREAM, trim=P, medal=(*BR, 22, P))
        d["under"] = [bar(-2, 6, -2, 334, P)]
        d["banner"] = ("slant", 4, 34, 204, 10, 24, P)
        d["plate"] = ("ribbon", 34, 206, 282, 28, P)
    elif team == "ATL":    # black card, red trim, stripes across the top corner
        d.update(base=S, trim=P)
        d["over"] = [diag("tr", 72, 10, P), diag("tr", 52, 6, T)]
        d["banner"] = ("ribbon", 32, 168, 14, 28, P)
        d["plate"] = ("ribbon", 36, 204, 282, 28, P)
    elif team == "BAL":    # purple arch under a gold scroll
        d.update(window=arch_window(*WIN), trim=T, medal=(*BR, 22, T))
        d["banner"] = ("arc", T)
        d["plate"] = ("plaque", 50, 190, 284, 28, CREAM)
    elif team == "BUF":    # crosshatched blue, red slanted banner
        d.update(pattern=hatch(team, WHITE), medal=(*BL, 24, S))
        d["banner"] = ("slant", 4, 34, 236, 8, 24, S)
        d["plate"] = ("bar", 76, 224, 284, 24, WHITE)
    elif team == "CAR":    # black card, blue rails, slanted name ribbon
        d.update(base=S, trim=P, medal=(*BL, 22, P))
        d["under"] = [pinstripes(P, y0=30, y1=300)]
        d["banner"] = ("ribbon", 44, 196, 14, 28, P)
        d["plate"] = ("slant", 66, 226, 282, 26, S)
        d["tilt"] = -7
    elif team == "CHI":    # navy card, orange ribbons, yard ticks on the rim
        d["under"] = [pinstripes(T, xs=(6,), y0=30, y1=300)]
    elif team == "CIN":    # orange card, black tiger stripes
        d["over"] = [diag("tr", 64, 9, S), diag("tr", 86, 9, S), diag("bl", 64, 9, S), diag("bl", 86, 9, S)]
        d["banner"] = ("ribbon", 32, 166, 14, 28, S)
        d["plate"] = ("bar", 40, 200, 284, 24, CREAM)
    elif team == "CLE":    # brown card, orange side tabs
        d.update(trim=S)
        d["under"] = [side_tabs(70, 40, S), side_tabs(78, 8, T)]
        d["plate"] = ("bar", 30, 210, 284, 22, S)
    elif team == "DAL":    # navy card, silver banner and side bands
        d.update(trim=S)
        d["under"] = [side_tabs(120, 60, S)]
        d["plate"] = ("plaque", 34, 206, 282, 28, CREAM)
    elif team == "DEN":    # orange card, navy banner and bar
        d.update(trim=S, medal=(*BR, 24, S))
        d["plate"] = ("bar", 30, 210, 284, 24, S)
    elif team == "DET":    # Honolulu blue grid, silver slanted banner
        d.update(pattern=hatch(team, WHITE, "grid"))
        d["banner"] = ("slant", 4, 34, 236, 8, 24, S)
    elif team == "GB":     # green card, gold rails
        d.update(trim=S)
        d["under"] = [pinstripes(S, y0=30, y1=300)]
        d["plate"] = ("plaque", 50, 190, 284, 28, CREAM)
    elif team == "HOU":    # deep navy, white slanted banner, red stripe low
        d.update(medal=(*BL, 22, S))
        d["over"] = [diag("br", 86, 12, S), diag("br", 64, 6, T)]
        d["banner"] = ("slant", 4, 34, 204, 10, 24, WHITE)
        d["plate"] = ("plaque", 36, 204, 282, 28, CREAM)
    elif team == "IND":    # white card, blue trim and banner
        d.update(base=WHITE, trim=P, medal=(*BR, 22, P))
        d["banner"] = ("ribbon", 44, 196, 14, 28, P)
        d["plate"] = ("plaque", 40, 200, 284, 28, CREAM)
    elif team == "JAX":    # teal card, black and gold bands
        d.update(medal=(*BL, 22, T))
        d["over"] = [diag("tl", 80, 14, S), diag("br", 80, 14, S), diag("br", 60, 6, T)]
        d["banner"] = ("ribbon", 62, 206, 14, 28, T)
        d["plate"] = ("bar", 30, 210, 284, 24, T)
    elif team == "KC":     # red card, gold banner right across the top
        d.update(trim=S)
        d["banner"] = ("bar", 10, 32, S, P)
        d["plate"] = ("ribbon", 36, 204, 282, 28, _shade(P, 0.8))
    elif team == "LV":     # silver card, black bars
        d.update(base=S, trim=INK, medal=(*BL, 22, P))
        d["over"] = [diag("tl", 56, 14, P), diag("tl", 78, 6, P), diag("br", 56, 14, P), diag("br", 78, 6, P)]
        d["banner"] = ("ribbon", 56, 204, 14, 28, P)
        d["plate"] = ("ribbon", 34, 206, 282, 28, _shade(S, 1.3))
    elif team == "LAC":    # powder blue, gold trim, white banner
        d.update(trim=S, medal=(*BR, 24, S))
        d["banner"] = ("ribbon", 44, 196, 14, 28, WHITE)
        d["plate"] = ("bar", 30, 210, 284, 24, S)
    elif team == "LAR":    # royal blue arch under a gold scroll
        d.update(window=arch_window(*WIN), trim=T, medal=(*BL, 22, S))
        d["banner"] = ("arc", S)
        d["plate"] = ("plaque", 50, 190, 284, 28, CREAM)
    elif team == "MIA":    # aqua card, orange and white side stripes
        d["under"] = [side_tabs(150, 10, S), side_tabs(166, 10, WHITE)]
        d["plate"] = ("bar", 34, 206, 284, 24, WHITE)
    elif team == "MIN":    # purple card, gold chevron carrying the name
        d.update(trim=S)
        d["over"] = [_poly(S, (-2, -2), (242, -2), (242, 38), (120, 52), (-2, 38)),
                     _poly(P, (-2, -2), (242, -2), (242, 30), (120, 43), (-2, 30))]
        d["under"] = [side_tabs(120, 60, S)]
        d["banner"] = ("text", 17, 28, S)
    elif team == "NE":     # navy card, red and white stripes
        d.update(trim=T, medal=(*BL, 22, S))
        d["over"] = [diag("tl", 66, 14, S), diag("tl", 86, 6, WHITE), diag("br", 66, 14, S), diag("br", 86, 6, WHITE)]
        d["banner"] = ("ribbon", 58, 206, 14, 28, S)
    elif team == "NO":     # black card, old-gold double rule
        d.update(trim=S)
        d["under"] = [f'<rect x="3" y="3" width="234" height="324" rx="3" fill="none" stroke="{S}" stroke-width="2"/>']
        d["plate"] = ("ribbon", 40, 200, 282, 28, S)
    elif team == "NYG":    # blue card, red banner and side tabs
        d.update(trim=WHITE)
        d["under"] = [side_tabs(130, 40, S)]
        d["plate"] = ("plaque", 50, 190, 284, 28, CREAM)
    elif team == "NYJ":    # white card, green banner and foot
        d.update(base=WHITE, trim=P, medal=(*BR, 24, P))
        d["under"] = [bar(-2, 242, 302, 34, P)]
        d["banner"] = ("ribbon", 44, 196, 14, 28, P)
        d["plate"] = ("plaque", 34, 206, 282, 28, CREAM)
    elif team == "PHI":    # midnight green card, silver rails
        d.update(trim=S)
        d["under"] = [pinstripes(S, y0=30, y1=300)]
    elif team == "PIT":    # black card, gold corner bands
        d.update(trim=S)
        d["over"] = [diag("tr", 60, 16, S), diag("bl", 60, 16, S)]
        d["banner"] = ("ribbon", 32, 166, 14, 28, S)
        d["plate"] = ("ribbon", 40, 200, 282, 28, S)
    elif team == "SF":     # red card, two gold banners crossing up top
        d.update(trim=S)
        d["over"] = [slant_band(26, 48, 236, 28, 8, _shade(S, 0.8))]
        d["banner"] = ("slant", 4, 32, 204, 8, 24, S)
        d["plate"] = ("bar", 30, 210, 284, 24, CREAM)
    elif team == "SEA":    # navy card, action-green and grey stripes
        d.update(trim=T, medal=(*BL, 22, S))
        d["over"] = [diag("tl", 60, 12, S), diag("tl", 78, 8, T), diag("br", 60, 12, S), diag("br", 78, 8, T)]
        d["banner"] = ("ribbon", 58, 206, 14, 28, S)
        d["plate"] = ("bar", 30, 210, 284, 24, CREAM)
    elif team == "TB":     # red card, pewter banner, orange side tabs
        d["under"] = [side_tabs(110, 8, S), side_tabs(124, 8, S)]
        d["banner"] = ("ribbon", 40, 200, 14, 28, T)
    elif team == "TEN":    # navy card, Titan blue and red stripes
        d.update(trim=S, medal=(*BL, 22, S))
        d["over"] = [diag("tl", 66, 12, S), diag("tl", 84, 6, T), diag("br", 66, 12, S), diag("br", 84, 6, T)]
        d["banner"] = ("ribbon", 58, 206, 14, 28, S)
        d["plate"] = ("ribbon", 40, 200, 282, 28, S)
    elif team == "WAS":    # burgundy card, gold banner and side bands
        d.update(trim=S, medal=(*BL, 22, S))
        d["under"] = [side_tabs(150, 14, S), side_tabs(170, 6, WHITE)]
        d["banner"] = ("ribbon", 40, 200, 14, 28, S)
    return d


# ── Lettering ────────────────────────────────────────────────────────────────

def label(cx, cy, maxw, h, text, fill, angle=0.0, color=None):
    """Slab lettering centred on (cx, cy), sized to fit maxw x h, readable on fill."""
    n = max(len(text), 3)
    size = min(h * 0.68, maxw / (n * 0.9))
    dark = _dark(fill)
    col = color or (WHITE if dark else INK)
    outline = (f' stroke="{INK}" stroke-width="{size * 0.08:.2f}" paint-order="stroke"'
               if col == WHITE or (color and _dark(fill)) else "")
    rot = f' transform="rotate({angle:.2f} {cx:.1f} {cy:.1f})"' if angle else ""
    return (f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" dominant-baseline="central" '
            f'font-family="\'Alfa Slab One\', Georgia, serif" font-size="{size:.2f}" '
            f'letter-spacing="{size * 0.04:.2f}" fill="{col}"{outline}{rot}>{text}</text>')


def team_banner(team, spec):
    """The banner carrying the team's name, in the design's chosen form."""
    name = NICKNAMES[team].upper()
    kind = spec[0]
    if kind == "ribbon":
        _, x0, x1, y, h, fill = spec
        return ribbon(x0, x1, y, h, fill) + label((x0 + x1) / 2, y + h / 2 + 0.5, (x1 - x0) - 20, h, name, fill)
    if kind == "slant":
        _, x0, y0, x1, y1, h, fill = spec
        ang = math.atan2(y1 - y0, x1 - x0)
        nx, ny = -math.sin(ang) * h, math.cos(ang) * h
        # Centred on the band, nudged off the notched tail at its far end
        cx, cy = (x0 + x1) / 2 + nx / 2 - math.cos(ang) * 3, (y0 + y1) / 2 + ny / 2 - math.sin(ang) * 3
        length = math.hypot(x1 - x0, y1 - y0)
        return slant_band(x0, y0, x1, y1, h, fill) + label(cx, cy, length * 0.72, h, name, fill, math.degrees(ang))
    if kind == "bar":
        _, y, h, fill, color = spec
        return (bar(-2, W + 2, y, h, fill)
                + label(W / 2, y + h / 2 + 0.5, W - 40, h, f"★ {name} ★", fill, color=color))
    if kind == "arc":
        _, fill = spec
        pid = f"arc-{team}"
        n = max(len(name), 3)
        size = min(15.0, 150 / (n * 0.74))
        col = WHITE if _dark(fill) else INK
        outline = f' stroke="{INK}" stroke-width="{size * 0.08:.2f}" paint-order="stroke"' if col == WHITE else ""
        return (f'<path d="M50,30 Q120,-4 190,30 L190,52 Q120,18 50,52 Z" fill="{fill}" stroke="{INK}" stroke-width="1.5"/>'
                + _poly(_shade(fill, 0.68), (50, 30), (32, 34), (40, 44), (32, 54), (50, 52))
                + _poly(_shade(fill, 0.68), (190, 30), (208, 34), (200, 44), (208, 54), (190, 52))
                + f'<path id="{pid}" d="M50,41 Q120,7 190,41" fill="none"/>'
                f'<text font-family="\'Alfa Slab One\', Georgia, serif" font-size="{size:.2f}" fill="{col}" '
                f'dominant-baseline="central" letter-spacing="{size * 0.05:.2f}"{outline}>'
                f'<textPath href="#{pid}" startOffset="50%" text-anchor="middle">{name}</textPath></text>')
    if kind == "text":   # lettering straight onto the design (the Vikings chevron)
        _, cy, h, color = spec
        return label(W / 2, cy, 170, h, name, COLORS[team][0], color=color)
    return ""


_CACHE: dict = {}


def frame(team: str) -> dict:
    """The team's frame SVG and the boxes the page sets content on."""
    if team in _CACHE:
        return _CACHE[team]
    d = _design(team)
    win_path, (wx0, wy0, wx1, wy1) = d["window"]
    defs, pattern = d["pattern"] if d["pattern"] else ("", "")

    kind, px0, px1, py, ph, pfill = d["plate"]
    if kind == "ribbon":
        plate_svg = ribbon(px0, px1, py, ph, pfill)
    elif kind == "plaque":
        plate_svg = plaque(px0, px1, py, ph, pfill, d["trim"] if d["trim"] != CREAM else INK)
    elif kind == "slant":
        plate_svg = slant_band(px0 - 10, py + 18, px1, py - 4, ph, pfill)
    else:
        plate_svg = bar(px0, px1, py, ph, pfill)

    banner_svg = team_banner(team, d["banner"])

    svg = (
        f'<svg class="cfx-frame" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
        f'preserveAspectRatio="none" aria-hidden="true">{defs}'
        f'<clipPath id="clip-{team}"><path d="M0,0 H{W} V{H} H0 Z {win_path}" clip-rule="evenodd"/></clipPath>'
        # Everything is trimmed to the card's rounded corners
        f'<clipPath id="card-{team}"><rect width="{W}" height="{H}" rx="{RADIUS}"/></clipPath>'
        f'<g clip-path="url(#card-{team})">'
        # The card itself, with the window cut through it
        f'<g clip-path="url(#clip-{team})"><rect width="{W}" height="{H}" fill="{d["base"]}"/>{pattern}'
        f'<rect x="6" y="6" width="{W - 12}" height="{H - 12}" rx="5" fill="none" '
        f'stroke="{_shade(d["base"], 1.45) if _dark(d["base"]) else _shade(d["base"], 0.8)}" stroke-width="1.2"/>'
        + "".join(d["under"]) + "</g>"
        # Trim round the window: team colour, then a fine ink rule
        f'<path d="{win_path}" fill="none" stroke="{d["trim"]}" stroke-width="7"/>'
        f'<path d="{win_path}" fill="none" stroke="{INK}" stroke-width="1.4"/>'
        + "".join(d["over"]) + banner_svg + medal(*d["medal"]) + plate_svg
        # Outer edge of the card
        + f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="{RADIUS - 1}" fill="none" stroke="{INK}" stroke-width="2"/>'
        "</g></svg>"
    )

    if kind == "slant":
        plate_box = (px0 / W, (py - 2) / H, px1 / W, (py + ph + 6) / H)
    else:
        plate_box = (px0 / W, py / H, px1 / W, (py + ph) / H)
    cx, cy, r, _ring = d["medal"]
    medal_box = ((cx - r) / W, (cy - r) / H, (cx + r) / W, (cy + r) / H)

    out = dict(svg=svg, window=(wx0 / W, wy0 / H, wx1 / W, wy1 / H),
               window_path=win_path, plate=plate_box, plate_dark=_dark(pfill),
               tilt=d["tilt"], medal=medal_box, medal_faces_left=cx > W / 2)
    _CACHE[team] = out
    return out
