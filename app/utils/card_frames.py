"""Vector 80s card-front frames, one design per team, in the team's colours.

Every frame is drawn as SVG on a 240 x 330 card, so it stays sharp at any
size. A frame is the coloured card with the photo window cut through it
(even-odd fill), trim around the window, and the period touches of the old
fronts: angled banners, corner stripes, an arch, side tabs, a chevron, one
round medallion holding the team's helmet, and a ribbon or plaque for the
name. The photo window fills nearly the whole card.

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
NICKNAMES = {"KC": "Chiefs"}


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


def side_tabs(y, h, fill, x=12):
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


def arch_window(x0=12, y0=40, x1=228, y1=304, rise=38):
    path = (f"M{x0},{y0 + rise} Q{(x0 + x1) / 2},{y0 - rise * 0.9} {x1},{y0 + rise} "
            f"V{y1} H{x0} Z")
    return path, (x0, y0, x1, y1)


# ── The 32 designs ───────────────────────────────────────────────────────────

# Medallion spots: the helmet sits in one per card
TL, TR, TC = (40, 40), (200, 40), (120, 30)
BL, BR = (40, 254), (200, 254)


def _design(team):
    """Pieces of one team's frame: base colour, window, decorations, plate, medal.

    The photo window fills nearly the whole card; corner stripes and banners
    print over it. Every card has one round medallion holding the helmet.
    """
    P, S, T = COLORS[team]
    d = dict(base=P, pattern=None, window=rect_window(), trim=T, under=[], over=[],
             plate=("ribbon", 34, 206, 282, 28, S), tilt=0, medal=(*TL, 23, S))

    if team == "ARI":      # cream card, a red L-shaped banner
        d.update(base=CREAM, window=rect_window(34, 38, 230, 302), trim=P, medal=(*TR, 22, P))
        d["under"] = [bar(10, 26, -2, 334, P)]
        d["over"] = [slant_band(4, 30, 158, 14, 24, P)]
        d["plate"] = ("ribbon", 70, 214, 284, 26, P)
    elif team == "ATL":    # black card, red trim, stripes across the corner
        d.update(base=S, trim=P, medal=(*TL, 23, P))
        d["over"] = [diag("tr", 72, 10, P), diag("tr", 52, 6, T)]
        d["plate"] = ("ribbon", 36, 204, 282, 28, P)
    elif team == "BAL":    # purple arch, helmet as the keystone
        d.update(window=arch_window(12, 40, 228, 304), trim=T, medal=(*TC, 22, T))
        d["plate"] = ("plaque", 50, 190, 284, 28, CREAM)
    elif team == "BUF":    # crosshatched blue, red banner
        d.update(pattern=hatch(team, WHITE), window=rect_window(12, 50, 228, 304), medal=(*BL, 24, S))
        d["over"] = [slant_band(8, 40, 232, 16, 22, S)]
        d["plate"] = ("bar", 76, 224, 284, 24, WHITE)
    elif team == "CAR":    # black card, blue trim, slanted ribbon
        d.update(base=S, trim=P, medal=(*TL, 23, P))
        d["under"] = [pinstripes(P, xs=(4, 8), y0=30, y1=300)]
        d["plate"] = ("slant", 70, 236, 282, 26, S)
        d["tilt"] = -7
    elif team == "CHI":    # navy card, orange ribbon
        d["plate"] = ("ribbon", 36, 204, 282, 28, S)
    elif team == "CIN":    # orange card, black tiger stripes
        d["over"] = [diag("tr", 64, 9, S), diag("tr", 86, 9, S), diag("bl", 64, 9, S), diag("bl", 86, 9, S)]
        d["plate"] = ("bar", 40, 200, 282, 24, CREAM)
    elif team == "CLE":    # brown card, orange side tabs, plain bar
        d.update(trim=S, medal=(*BR, 22, S))
        d["under"] = [side_tabs(70, 40, S), side_tabs(78, 8, T)]
        d["plate"] = ("bar", 30, 176, 284, 22, S)
    elif team == "DAL":    # navy card, silver bands
        d.update(trim=S)
        d["under"] = [side_tabs(120, 60, S)]
        d["plate"] = ("plaque", 34, 206, 282, 28, CREAM)
    elif team == "DEN":    # orange card, navy bar
        d.update(trim=S, medal=(*BR, 24, S))
        d["plate"] = ("bar", 24, 172, 284, 24, S)
    elif team == "DET":    # Honolulu blue grid, silver banner
        d.update(pattern=hatch(team, WHITE, "grid"), window=rect_window(12, 50, 228, 304), medal=(*BR, 22, S))
        d["over"] = [slant_band(8, 40, 232, 16, 22, S)]
        d["plate"] = ("ribbon", 34, 172, 284, 26, S)
    elif team == "GB":     # green card, gold rails
        d.update(trim=S, medal=(*TR, 22, S))
        d["under"] = [pinstripes(S, xs=(4, 8), y0=30, y1=300)]
        d["plate"] = ("plaque", 52, 188, 284, 28, CREAM)
    elif team == "HOU":    # deep navy, red stripe, white banner
        d.update(medal=(*TR, 22, S))
        d["over"] = [diag("br", 86, 12, S), diag("br", 64, 6, T), slant_band(6, 52, 150, 28, 22, WHITE)]
        d["plate"] = ("plaque", 36, 204, 282, 28, CREAM)
    elif team == "IND":    # white card, blue trim
        d.update(base=WHITE, trim=P, window=rect_window(12, 36, 228, 304), medal=(*TC, 22, P))
        d["plate"] = ("plaque", 40, 200, 284, 28, CREAM)
    elif team == "JAX":    # teal card, black and gold bands
        d.update(medal=(*TR, 22, T))
        d["over"] = [diag("tl", 80, 14, S), diag("br", 80, 14, S), diag("br", 60, 6, T)]
        d["plate"] = ("bar", 30, 198, 284, 24, T)
    elif team == "KC":     # red card, gold team banner up top
        d.update(window=rect_window(12, 46, 228, 304), trim=S, medal=(*BR, 22, S))
        d["over"] = [bar(-2, 242, 6, 32, S)]
        d["top_text"] = (f"★ {NICKNAMES[team].upper()} ★", P)
        d["plate"] = ("ribbon", 36, 172, 284, 26, P)
    elif team == "LV":     # silver card, black bars
        d.update(base=S, trim=INK, medal=(*TR, 22, P))
        d["over"] = [diag("tl", 56, 14, P), diag("tl", 78, 6, P), diag("br", 56, 14, P), diag("br", 78, 6, P)]
        d["plate"] = ("ribbon", 34, 206, 282, 28, _shade(S, 1.3))
    elif team == "LAC":    # powder blue, gold trim, banner up top
        d.update(trim=S, window=rect_window(12, 44, 228, 304), medal=(*BR, 24, S))
        d["over"] = [ribbon(56, 184, 12, 22, WHITE)]
        d["plate"] = ("bar", 26, 172, 284, 24, S)
    elif team == "LAR":    # royal blue arch, gold scroll up top
        d.update(window=arch_window(12, 50, 228, 304), trim=T, medal=(*BL, 22, S))
        d["over"] = [f'<path d="M58,34 Q120,0 182,34 L182,54 Q120,20 58,54 Z" fill="{S}" stroke="{INK}" stroke-width="1.5"/>']
        d["plate"] = ("plaque", 70, 206, 284, 28, CREAM)
    elif team == "MIA":    # aqua card, orange and white side stripes
        d["under"] = [side_tabs(150, 10, S), side_tabs(166, 10, WHITE)]
        d["plate"] = ("bar", 34, 206, 284, 24, WHITE)
    elif team == "MIN":    # purple card, gold chevron
        d.update(window=rect_window(12, 54, 228, 304), trim=S, medal=(*BR, 22, S))
        d["over"] = [_poly(S, (-2, -2), (242, -2), (242, 34), (120, 62), (-2, 34)),
                     _poly(P, (-2, -2), (242, -2), (242, 24), (120, 50), (-2, 24))]
        d["under"] = [side_tabs(120, 60, S)]
        d["plate"] = ("ribbon", 36, 172, 284, 26, S)
    elif team == "NE":     # navy card, red and white stripes
        d.update(trim=T, medal=(*TR, 22, S))
        d["over"] = [diag("tl", 66, 14, S), diag("tl", 86, 6, WHITE), diag("br", 66, 14, S), diag("br", 86, 6, WHITE)]
        d["plate"] = ("ribbon", 34, 206, 282, 28, S)
    elif team == "NO":     # black card, old-gold double rule
        d.update(trim=S)
        d["under"] = [f'<rect x="4" y="4" width="232" height="322" rx="4" fill="none" stroke="{S}" stroke-width="2"/>']
        d["plate"] = ("ribbon", 40, 200, 282, 28, S)
    elif team == "NYG":    # blue card, red side tabs
        d.update(trim=WHITE, window=rect_window(12, 36, 228, 304), medal=(*TC, 22, S))
        d["under"] = [side_tabs(130, 40, S)]
        d["plate"] = ("plaque", 66, 174, 284, 28, CREAM)
    elif team == "NYJ":    # white card, green rails, name banner up top
        d.update(base=WHITE, trim=P, window=rect_window(12, 50, 228, 300), medal=(*BR, 24, P))
        d["under"] = [bar(-2, 242, 300, 34, P)]
        d["over"] = [ribbon(16, 188, 16, 26, CREAM)]
        d["plate"] = ("top", 16, 188, 16, 26, CREAM)
    elif team == "PHI":    # midnight green card, silver rails
        d.update(trim=S)
        d["under"] = [pinstripes(S, xs=(4, 8), y0=30, y1=300)]
        d["plate"] = ("ribbon", 36, 204, 282, 28, S)
    elif team == "PIT":    # black card, gold corner bands
        d.update(trim=S, medal=(*TC, 22, S))
        d["over"] = [diag("tr", 60, 16, S), diag("bl", 60, 16, S)]
        d["plate"] = ("ribbon", 40, 200, 282, 28, S)
    elif team == "SF":     # red card, two gold banners crossing up top
        d.update(trim=S, window=rect_window(12, 56, 228, 304), medal=(*BR, 22, S))
        d["over"] = [slant_band(4, 30, 200, 12, 20, S), slant_band(40, 54, 236, 36, 20, _shade(S, 0.85))]
        d["plate"] = ("bar", 26, 172, 284, 24, CREAM)
    elif team == "SEA":    # navy card, action-green and grey stripes
        d.update(trim=T, medal=(*TR, 22, S))
        d["over"] = [diag("tl", 60, 12, S), diag("tl", 78, 8, T), diag("br", 60, 12, S), diag("br", 78, 8, T)]
        d["plate"] = ("bar", 30, 198, 284, 24, CREAM)
    elif team == "TB":     # red card, orange side tabs
        d["under"] = [side_tabs(110, 8, S), side_tabs(124, 8, S)]
        d["plate"] = ("ribbon", 36, 204, 282, 28, S)
    elif team == "TEN":    # navy card, Titan blue and red stripes
        d.update(trim=S, medal=(*TR, 22, S))
        d["over"] = [diag("tl", 66, 12, S), diag("tl", 84, 6, T), diag("br", 66, 12, S), diag("br", 84, 6, T)]
        d["plate"] = ("ribbon", 40, 200, 282, 28, S)
    elif team == "WAS":    # burgundy card, gold side bands
        d.update(trim=S, medal=(*BL, 22, S))
        d["under"] = [side_tabs(150, 14, S), side_tabs(170, 6, WHITE)]
        d["plate"] = ("ribbon", 40, 200, 284, 26, S)
    return d


_CACHE: dict = {}


def frame(team: str) -> dict:
    """The team's frame SVG and the boxes the page sets content on."""
    if team in _CACHE:
        return _CACHE[team]
    d = _design(team)
    win_path, (wx0, wy0, wx1, wy1) = d["window"]
    defs, pattern = d["pattern"] if d["pattern"] else ("", "")

    kind, px0, px1, py, ph, pfill = d["plate"]
    if kind == "ribbon" or kind == "top":
        plate_svg = ribbon(px0, px1, py, ph, pfill) if kind == "ribbon" else ""
    elif kind == "plaque":
        plate_svg = plaque(px0, px1, py, ph, pfill, d["trim"] if d["trim"] != CREAM else INK)
    elif kind == "slant":
        plate_svg = slant_band(px0 - 10, py + 18, px1, py - 4, ph, pfill)
    else:
        plate_svg = bar(px0, px1, py, ph, pfill)

    top_text = ""
    if d.get("top_text"):
        txt, col = d["top_text"]
        top_text = (f'<text x="120" y="35" text-anchor="middle" font-family="Alfa Slab One, serif" '
                    f'font-size="21" fill="{col}" stroke="{INK}" stroke-width=".8" '
                    f'letter-spacing="1">{txt}</text>')

    svg = (
        f'<svg class="cfx-frame" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
        f'preserveAspectRatio="none" aria-hidden="true">{defs}'
        f'<clipPath id="clip-{team}"><path d="M0,0 H{W} V{H} H0 Z {win_path}" clip-rule="evenodd"/></clipPath>'
        # The card itself, with the window cut through it
        f'<g clip-path="url(#clip-{team})"><rect width="{W}" height="{H}" fill="{d["base"]}"/>{pattern}'
        f'<rect x="6" y="6" width="{W - 12}" height="{H - 12}" rx="5" fill="none" '
        f'stroke="{_shade(d["base"], 1.45) if _dark(d["base"]) else _shade(d["base"], 0.8)}" stroke-width="1.2"/>'
        + "".join(d["under"]) + "</g>"
        # Trim round the window: team colour, then a fine ink rule
        f'<path d="{win_path}" fill="none" stroke="{d["trim"]}" stroke-width="7"/>'
        f'<path d="{win_path}" fill="none" stroke="{INK}" stroke-width="1.4"/>'
        + "".join(d["over"]) + medal(*d["medal"]) + plate_svg + top_text
        # Outer edge of the card
        + f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="7" fill="none" stroke="{INK}" stroke-width="2"/>'
        "</svg>"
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
