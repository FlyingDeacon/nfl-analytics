"""Season honors for the MINT tables: AP MVP finish plus passing leaders.

MVP finishes are the top three in AP MVP voting. Sources: mvpvoting.wordpress.com
(1999-2022 vote tables) and the AP's published results for 2023-2025 (as
carried by WTOP/Fox Sports, CBS Sports and Pro Football Reference). Ties share a
place: 2003 had co-MVPs, and a tie for 2nd or 3rd gives every tied player that
medal. Before 2022 each voter named one player, so in lopsided years (2010,
2019) nobody else drew a vote and there is no 2nd or 3rd.

Only quarterbacks are listed for now, since the page ranks only QBs; non-QB
finishers (Faulk, Tomlinson, Peterson...) simply have no row to decorate.
Names are spelled as nflverse spells them ("Mike Vick").
"""
from __future__ import annotations

import base64
import io
from functools import lru_cache
from pathlib import Path

MVP = {  # season: (gold, silver, bronze), each a tuple of names
    1999: (("Kurt Warner",), ("Peyton Manning",), ()),
    2000: ((), ("Donovan McNabb",), ()),
    2001: (("Kurt Warner",), (), ("Brett Favre",)),
    2002: (("Rich Gannon",), ("Brett Favre",), ("Steve McNair",)),
    2003: (("Peyton Manning", "Steve McNair"), ("Tom Brady",), ()),
    2004: (("Peyton Manning",), ("Mike Vick",), ()),
    2005: ((), ("Peyton Manning",), ("Tom Brady",)),
    2006: ((), ("Drew Brees",), ("Peyton Manning",)),
    2007: (("Tom Brady",), ("Brett Favre",), ()),
    2008: (("Peyton Manning",), ("Chad Pennington",), ()),
    2009: (("Peyton Manning",), ("Drew Brees",), ("Philip Rivers",)),
    2010: (("Tom Brady",), (), ()),
    2011: (("Aaron Rodgers",), ("Drew Brees",), ()),
    2012: ((), ("Peyton Manning",), ()),
    2013: (("Peyton Manning",), ("Tom Brady",), ()),
    2014: (("Aaron Rodgers",), (), ("Tony Romo",)),
    2015: (("Cam Newton",), ("Tom Brady", "Carson Palmer"), ()),
    2016: (("Matt Ryan",), ("Tom Brady",), ("Derek Carr",)),
    2017: (("Tom Brady",), (), ("Carson Wentz",)),
    2018: (("Patrick Mahomes",), ("Drew Brees",), ()),
    2019: (("Lamar Jackson",), (), ()),
    2020: (("Aaron Rodgers",), ("Josh Allen",), ("Patrick Mahomes",)),
    2021: (("Aaron Rodgers",), ("Tom Brady",), ()),
    2022: (("Patrick Mahomes",), ("Jalen Hurts",), ("Josh Allen",)),
    2023: (("Lamar Jackson",), ("Dak Prescott",), ()),
    2024: (("Josh Allen",), ("Lamar Jackson",), ()),
    2025: (("Matthew Stafford",), ("Drake Maye",), ("Josh Allen",)),
}


def mvp_place(season: int, name: str) -> int:
    """1, 2 or 3 for a top-three AP MVP finish, else 0."""
    for place, names in enumerate(MVP.get(int(season), ((), (), ())), start=1):
        if name in names:
            return place
    return 0


# ── Icons ────────────────────────────────────────────────────────────────────
# Drawn with Pillow at 4x and shrunk, so the edges stay smooth at table size.
_REF = Path(__file__).resolve().parent.parent / "static" / "cartoons" / "ref_touchdown.png"
_INK = (42, 33, 25, 255)
_MEDAL = {1: ((232, 180, 58), (176, 128, 24), "1"),
          2: ((196, 200, 206), (128, 134, 142), "2"),
          3: ((205, 127, 60), (140, 82, 34), "3")}
S = 4  # supersampling


def _medal(place: int, px: int):
    from PIL import Image, ImageDraw, ImageFont
    face, rim, label = _MEDAL[place]
    w = px * S
    im = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # ribbon: two red/blue tails behind the disc
    d.polygon([(w * .22, 0), (w * .44, 0), (w * .56, w * .45), (w * .34, w * .45)], fill=(200, 50, 43, 255))
    d.polygon([(w * .56, 0), (w * .78, 0), (w * .66, w * .45), (w * .44, w * .45)], fill=(31, 64, 120, 255))
    r0, c = w * .34, (w * .5, w * .62)
    d.ellipse([c[0] - r0, c[1] - r0, c[0] + r0, c[1] + r0], fill=rim + (255,), outline=_INK, width=S * 2)
    r1 = r0 * .74
    d.ellipse([c[0] - r1, c[1] - r1, c[0] + r1, c[1] + r1], fill=face + (255,))
    try:
        font = ImageFont.truetype("Arial Bold.ttf", int(r1 * 1.25))
    except OSError:
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(r1 * 1.25))
        except OSError:
            font = ImageFont.load_default()
    d.text(c, label, fill=_INK, font=font, anchor="mm")
    return im.resize((px, px), Image.LANCZOS)


def _football(px: int):
    from PIL import Image, ImageDraw
    w = px * S
    im = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    ball = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    d = ImageDraw.Draw(ball)
    d.ellipse([w * .06, w * .26, w * .94, w * .74], fill=(139, 69, 34, 255), outline=_INK, width=S * 2)
    d.line([(w * .2, w * .5), (w * .28, w * .5)], fill=(255, 255, 255, 255), width=S * 2)
    d.line([(w * .72, w * .5), (w * .8, w * .5)], fill=(255, 255, 255, 255), width=S * 2)
    d.line([(w * .36, w * .5), (w * .64, w * .5)], fill=(255, 255, 255, 255), width=S * 2)
    for x in (.4, .47, .54, .61):
        d.line([(w * x, w * .44), (w * x, w * .56)], fill=(255, 255, 255, 255), width=S * 2)
    im.alpha_composite(ball.rotate(30, resample=Image.BICUBIC))
    return im.resize((px, px), Image.LANCZOS)


def _ref(px: int):
    from PIL import Image
    im = Image.open(_REF).convert("RGBA")
    # Cut inside the cartoon's rounded card frame, keeping just the ref.
    w0, h0 = im.size
    im = im.crop((int(w0 * .1), int(h0 * .03), int(w0 * .9), int(h0 * .9)))
    # Clear the cartoon's near-white backdrop so only the ref shows.
    px_data = [(r, g, b, 0) if r > 238 and g > 238 and b > 238 else (r, g, b, a)
               for r, g, b, a in im.getdata()]
    im.putdata(px_data)
    im = im.crop(im.getbbox())
    h = px
    return im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS)


def _uri(im) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@lru_cache(maxsize=None)
def honors_icon(mvp: int, yards: bool, tds: bool, px: int = 22, cell: int = 40) -> str | None:
    """One strip of icons for a table cell, as a data URI (None if no honors).

    st.dataframe draws one image per cell, so the honors are composed side by
    side into a single picture.
    """
    from PIL import Image
    parts = ([_medal(mvp, px)] if mvp else []) + ([_football(px)] if yards else []) \
        + ([_ref(px)] if tds else [])
    if not parts:
        return None
    gap = px // 8
    gap = max(gap, 3)
    strip = Image.new("RGBA", (sum(p.width for p in parts) + gap * (len(parts) - 1), cell), (0, 0, 0, 0))
    x = 0
    for p in parts:
        strip.alpha_composite(p, (x, (cell - p.height) // 2))
        x += p.width + gap
    return _uri(strip)


@lru_cache(maxsize=None)
def legend_icon(kind: str, px: int = 36) -> str:
    """A single icon for the legend: "mvp1", "mvp2", "mvp3", "yards" or "tds"."""
    if kind.startswith("mvp"):
        return _uri(_medal(int(kind[-1]), px))
    return _uri(_football(px) if kind == "yards" else _ref(px))
