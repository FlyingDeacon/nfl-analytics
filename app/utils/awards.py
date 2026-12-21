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
import csv
import io
import re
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
_STATIC = Path(__file__).resolve().parent.parent / "static"
_REF = Path(__file__).resolve().parent.parent / "static" / "cartoons" / "ref_touchdown.png"
_INK = (42, 33, 25, 255)
_MEDAL = {1: ((232, 180, 58), (176, 128, 24), "1"),
          2: ((196, 200, 206), (128, 134, 142), "2"),
          3: ((205, 127, 60), (140, 82, 34), "3")}
S = 4  # supersampling


def _font(size: int):
    """Pillow's built-in scalable font: present everywhere, Streamlit Cloud
    included (system fonts like Arial aren't installed there)."""
    from PIL import ImageFont
    return ImageFont.load_default(size=size)


def _num(d, xy, label: str, size: int) -> None:
    """A bold count: the built-in font is regular weight, so thicken it with a stroke."""
    d.text(xy, label, fill=_INK, font=_font(size), anchor="mm",
           stroke_width=max(1, size // 30), stroke_fill=_INK)


def _medal(place: int, px: int, label: str | None = None):
    from PIL import Image, ImageDraw, ImageFont
    face, rim, label0 = _MEDAL[place]
    label = label or label0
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
    _num(d, c, label, int(r1 * 1.35))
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


def _jacket(px: int):
    """The Hall of Fame gold jacket."""
    from PIL import Image
    im = Image.open(_STATIC / "hof_jacket.png").convert("RGBA")
    return im.resize((max(1, round(im.width * px / im.height)), px), Image.LANCZOS)


@lru_cache(maxsize=None)
def jacket_icon(px: int = 36) -> str:
    """The jacket on its own, for legends and tables with no other honors."""
    return _uri(_jacket(px))


def _name_key(name: str) -> str:
    # "Y. A. Tittle" and "Y.A. Tittle" match; Jr. and III stay, so sons don't
    return re.sub(r"[^a-z]", "", str(name).lower())


@lru_cache(maxsize=1)
def _hall() -> dict:
    path = _STATIC.parent.parent / "data" / "raw" / "hof_players.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {_name_key(r["player"]): (int(r["first"]), int(r["last"])) for r in csv.DictReader(f)}


def in_hall(name: str, season: int) -> bool:
    """Is this a Hall of Famer? `season` must fall in his career, so a later
    namesake isn't given the jacket."""
    years = _hall().get(_name_key(name))
    return bool(years) and years[0] <= int(season) <= years[1]


def _uri(im) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@lru_cache(maxsize=None)
def honors_icon(mvp: int, yards: bool, tds: bool, hof: bool = False,
                px: int = 22, cell: int = 40) -> str | None:
    """One strip of icons for a table cell, as a data URI (None if no honors).

    st.dataframe draws one image per cell, so the honors are composed side by
    side into a single picture.
    """
    from PIL import Image
    parts = ([_jacket(28)] if hof else []) \
        + ([_medal(mvp, px)] if mvp else []) + ([_football(px)] if yards else []) \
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


# ── Career trophies: league titles and MVP awards ───────────────────────────
# The winning team's starting QB for each league championship: the NFL title
# game through 1965, the AAFC (1946-49) and AFL (1960-65) title games, and the
# Super Bowl from the 1966 season on (so 1966-69 AFL titles aren't counted
# twice). Seasons before 1936, and 1938-39 and 1951, are left out: in the
# single-wing era, or with two QBs splitting the game, no one passer clearly
# led the team. Super Bowl V (1970) goes to starter Johnny Unitas.
TITLES = {
    1936: "Arnie Herber", 1937: "Sammy Baugh", 1940: "Sid Luckman", 1941: "Sid Luckman",
    1942: "Sammy Baugh", 1943: "Sid Luckman", 1944: "Irv Comp", 1945: "Bob Waterfield",
    1946: ("Sid Luckman", "Otto Graham"), 1947: ("Paul Christman", "Otto Graham"),
    1948: ("Tommy Thompson", "Otto Graham"), 1949: ("Tommy Thompson", "Otto Graham"),
    1950: "Otto Graham", 1952: "Bobby Layne", 1953: "Bobby Layne", 1954: "Otto Graham",
    1955: "Otto Graham", 1956: "Charlie Conerly", 1957: "Tobin Rote", 1958: "Johnny Unitas",
    1959: "Johnny Unitas", 1960: ("Norm Van Brocklin", "George Blanda"),
    1961: ("Bart Starr", "George Blanda"), 1962: ("Bart Starr", "Len Dawson"),
    1963: ("Billy Wade", "Tobin Rote"), 1964: ("Frank Ryan", "Jack Kemp"),
    1965: ("Bart Starr", "Jack Kemp"),
    1966: "Bart Starr", 1967: "Bart Starr", 1968: "Joe Namath", 1969: "Len Dawson",
    1970: "Johnny Unitas", 1971: "Roger Staubach", 1972: "Bob Griese", 1973: "Bob Griese",
    1974: "Terry Bradshaw", 1975: "Terry Bradshaw", 1976: "Ken Stabler", 1977: "Roger Staubach",
    1978: "Terry Bradshaw", 1979: "Terry Bradshaw", 1980: "Jim Plunkett", 1981: "Joe Montana",
    1982: "Joe Theismann", 1983: "Jim Plunkett", 1984: "Joe Montana", 1985: "Jim McMahon",
    1986: "Phil Simms", 1987: "Doug Williams", 1988: "Joe Montana", 1989: "Joe Montana",
    1990: "Jeff Hostetler", 1991: "Mark Rypien", 1992: "Troy Aikman", 1993: "Troy Aikman",
    1994: "Steve Young", 1995: "Troy Aikman", 1996: "Brett Favre", 1997: "John Elway",
    1998: "John Elway", 1999: "Kurt Warner", 2000: "Trent Dilfer", 2001: "Tom Brady",
    2002: "Brad Johnson", 2003: "Tom Brady", 2004: "Tom Brady", 2005: "Ben Roethlisberger",
    2006: "Peyton Manning", 2007: "Eli Manning", 2008: "Ben Roethlisberger", 2009: "Drew Brees",
    2010: "Aaron Rodgers", 2011: "Eli Manning", 2012: "Joe Flacco", 2013: "Russell Wilson",
    2014: "Tom Brady", 2015: "Peyton Manning", 2016: "Tom Brady", 2017: "Nick Foles",
    2018: "Tom Brady", 2019: "Patrick Mahomes", 2020: "Tom Brady", 2021: "Matthew Stafford",
    2022: "Patrick Mahomes", 2023: "Patrick Mahomes", 2024: "Jalen Hurts", 2025: "Sam Darnold",
}

# AP MVP quarterbacks before 1999 (the AP award began in 1957). 1997 was shared
# by Brett Favre and Barry Sanders. 1999 on comes from MVP above.
MVP_CLASSIC = {
    1959: "Johnny Unitas", 1960: "Norm Van Brocklin", 1963: "Y.A. Tittle", 1964: "Johnny Unitas",
    1966: "Bart Starr", 1967: "Johnny Unitas", 1968: "Earl Morrall", 1969: "Roman Gabriel",
    1970: "John Brodie", 1974: "Ken Stabler", 1975: "Fran Tarkenton", 1976: "Bert Jones",
    1978: "Terry Bradshaw", 1980: "Brian Sipe", 1981: "Ken Anderson", 1983: "Joe Theismann",
    1984: "Dan Marino", 1987: "John Elway", 1988: "Boomer Esiason", 1989: "Joe Montana",
    1990: "Joe Montana", 1992: "Steve Young", 1994: "Steve Young", 1995: "Brett Favre",
    1996: "Brett Favre", 1997: "Brett Favre",
}


def _names(v) -> tuple:
    return v if isinstance(v, tuple) else (v,)


def title_count(name: str) -> int:
    return sum(name in _names(v) for v in TITLES.values())


def title_split(name: str) -> tuple[int, int, int, int]:
    """(Super Bowls, pre-Super Bowl NFL titles, AFL titles, AAFC titles).

    In a year with two champions TITLES lists the NFL's passer first; the
    second played in the AAFC (1946-49) or the AFL (1960-65)."""
    sb = nfl = afl = aafc = 0
    for year, v in TITLES.items():
        for league, champ in enumerate(_names(v)):
            if champ != name:
                continue
            if year >= 1966:
                sb += 1
            elif league == 0:
                nfl += 1
            elif year >= 1960:
                afl += 1
            else:
                aafc += 1
    return sb, nfl, afl, aafc


def mvp_count(name: str) -> int:
    modern = sum(name in places[0] for places in MVP.values())
    return modern + sum(name == v for v in MVP_CLASSIC.values())


def _trophy(label: str, px: int):
    """A gold cup with handles, the count on its bowl."""
    from PIL import Image, ImageDraw
    w = px * S
    im = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    gold, dark, lw = (232, 180, 58, 255), (176, 128, 24, 255), S * 2
    # handles, drawn first so the bowl covers their inner ends
    for box in ([w * .0, w * .1, w * .3, w * .44], [w * .7, w * .1, w * 1.0, w * .44]):
        d.ellipse(box, outline=_INK, width=lw * 2)
        d.ellipse(box, outline=gold, width=lw)
    # bowl: wide and deep, so the count can be large
    d.chord([w * .12, -w * .36, w * .88, w * .7], 0, 180, fill=gold, outline=_INK, width=lw)
    d.rectangle([w * .12, w * .02, w * .88, w * .17], fill=gold)
    for x in (.12, .88):
        d.line([(w * x, w * .02), (w * x, w * .17)], fill=_INK, width=lw)
    d.line([(w * .12, w * .02), (w * .88, w * .02)], fill=_INK, width=lw)
    # stem and two-step base
    d.rectangle([w * .44, w * .69, w * .56, w * .8], fill=dark, outline=_INK, width=lw)
    d.rectangle([w * .3, w * .8, w * .7, w * .89], fill=gold, outline=_INK, width=lw)
    d.rectangle([w * .22, w * .89, w * .78, w * .98], fill=dark, outline=_INK, width=lw)
    _num(d, (w * .5, w * .4), label, int(w * .44))
    return im.resize((px, px), Image.LANCZOS)


_CARTOONS = Path(__file__).resolve().parent.parent / "static" / "cartoons"


@lru_cache(maxsize=None)
def _art(name: str):
    from PIL import Image
    return Image.open(_CARTOONS / f"{name}.png").convert("RGBA")


# Where the count sits on each trophy, as a fraction of its height: the
# Lombardi's pedestal, and the open gap between the MVP trophy's two arms.
_COUNT_Y = {"trophy_lombardi": .7, "trophy_mvp": .6,
            "trophy_nfl": .5, "trophy_afl": .5, "trophy_aafc": .5}
# Slim art: the number keeps its full size and may overhang the trophy's sides.
_SLIM = {"trophy_nfl", "trophy_afl", "trophy_aafc"}


def _counted(name: str, label: str, px: int):
    """A trophy picture with its count centred on it, dark with a white halo
    so it reads on silver, gold or the page behind the MVP trophy's gap."""
    from PIL import Image, ImageDraw
    h = px * S
    art = _art(name)
    art = art.resize((max(1, round(art.width * h / art.height)), h), Image.LANCZOS)
    if name in _SLIM:
        size = int(h * .5)
        wide = max(art.width, int(size * .75 * len(label)) + 2 * S)
        pad = Image.new("RGBA", (wide, h), (0, 0, 0, 0))
        pad.alpha_composite(art, ((wide - art.width) // 2, 0))
        art = pad
    else:
        size = int(min(h * .42, art.width * (.95 if len(label) == 1 else .6)))
    d = ImageDraw.Draw(art)
    d.text((art.width / 2, h * _COUNT_Y[name]), label, fill=_INK, font=_font(size), anchor="mm",
           stroke_width=max(2, size // 7), stroke_fill=(255, 255, 255, 255))
    d.text((art.width / 2, h * _COUNT_Y[name]), label, fill=_INK, font=_font(size), anchor="mm",
           stroke_width=max(1, size // 30), stroke_fill=_INK)
    return art.resize((max(1, art.width // S), px), Image.LANCZOS)


@lru_cache(maxsize=None)
def career_icon(titles: tuple, mvps: int, hof: bool = False,
                px: int = 34, cell: int = 40) -> str | None:
    """The gold jacket, one trophy per kind of title with its count, then the
    gold MVP trophy. `titles` is title_split()'s (SB, NFL, AFL, AAFC)."""
    from PIL import Image
    sb, nfl, afl, aafc = titles
    parts = ([_jacket(px)] if hof else []) + \
            ([_counted("trophy_lombardi", str(sb), px)] if sb else []) + \
            ([_counted("trophy_nfl", str(nfl), px)] if nfl else []) + \
            ([_counted("trophy_afl", str(afl), px)] if afl else []) + \
            ([_counted("trophy_aafc", str(aafc), px)] if aafc else []) + \
            ([_counted("trophy_mvp", str(mvps), px)] if mvps else [])
    if not parts:
        return None
    gap = 8
    strip = Image.new("RGBA", (sum(p.width for p in parts) + gap * (len(parts) - 1), cell), (0, 0, 0, 0))
    x = 0
    for p in parts:
        strip.alpha_composite(p, (x, (cell - p.height) // 2))
        x += p.width + gap
    return _uri(strip)


@lru_cache(maxsize=None)
def career_legend_icon(kind: str, px: int = 36) -> str:
    """Legend icons: "title" (silver Lombardi), "nfl" (Ed Thorp), "afl", "aafc"
    or "mvp" (gold MVP trophy)."""
    from PIL import Image
    art = _art({"title": "trophy_lombardi", "nfl": "trophy_nfl", "afl": "trophy_afl",
                "aafc": "trophy_aafc", "mvp": "trophy_mvp"}[kind])
    return _uri(art.resize((max(1, round(art.width * px / art.height)), px), Image.LANCZOS))
