"""The front of a player card: the team's 80s frame over an action photo.

Each team's frame is drawn as vector art (utils/card_frames.py), with the
photo window cut through it. The photo sits behind the frame, so the frame's
banners, shields and stripes print over it; the name goes on the frame's own
name ribbon or plaque, and the helmet in its round medallion where it has one.

A player with no action photo yet gets plain halftone card stock in the window.
"""
import html
from pathlib import Path

from utils.card_frames import COLORS, H, RADIUS, W, frame
from utils.helmets import helmet_img

_STATIC = Path(__file__).resolve().parent.parent / "static"
_ALIASES = {"LA": "LAR", "STL": "LAR", "SD": "LAC", "OAK": "LV", "WSH": "WAS"}
_RATIO = H / W


def _team(abbr) -> str:
    a = str(abbr).upper()
    return _ALIASES.get(a, a)


def static_url(rel: str) -> str:
    """URL of a file under app/static, versioned so a new copy replaces a cached one."""
    st = (_STATIC / rel).stat()
    return f"app/static/{rel}?v={int(st.st_mtime)}{st.st_size}"


def _box(b) -> str:
    """CSS placing an element on a (left, top, right, bottom) fraction box."""
    l, t, r, btm = b
    return (f"left:{l * 100:.2f}%;top:{t * 100:.2f}%;"
            f"width:{(r - l) * 100:.2f}%;height:{(btm - t) * 100:.2f}%;")


def has_front(team) -> bool:
    return _team(team) in COLORS


def card_front_html(team, name, pos, photo: str = "", photo_pos: str = "center 20%") -> str:
    """A card front for one player. `photo` is an image URL; empty for the placeholder."""
    t = _team(team)
    f = frame(t)
    name_e = html.escape(str(name))
    pos_e = html.escape(str(pos or ""))

    if photo:
        window = (f'<img class="cfx-photo" src="{html.escape(photo)}" alt="{name_e}" '
                  f'style="object-position:{photo_pos};">')
    else:
        window = '<div class="cfx-empty"><span>Action shot coming soon</span></div>'

    # The name, sized to fill its plate (container units: % of the card width)
    plate = f["plate"]
    w_cq = (plate[2] - plate[0]) * 100
    h_cq = (plate[3] - plate[1]) * 100 * _RATIO
    chars = len(str(name)) + (len(str(pos)) + 1 if pos else 0)
    size = min(0.56 * h_cq, 0.8 * w_cq / (max(chars, 6) * 0.66))
    cls = "cfx-plate dark" if f["plate_dark"] else "cfx-plate"
    name_html = (f'<div class="{cls}" style="{_box(plate)}font-size:{size:.2f}cqw;'
                 f'transform:rotate({f["tilt"]}deg);">'
                 + (f'<small>{pos_e}</small>' if pos_e else "")
                 + f'<b>{name_e}</b></div>')

    # The helmet sits in the frame's medallion, facing into the card
    helmet = (f'<div class="cfx-medal" style="{_box(f["medal"])}">'
              f'{helmet_img(t, size=60, flip=f["medal_faces_left"])}</div>')

    return (f'<div class="cfx" style="aspect-ratio:{W} / {H};">'
            f'<div class="cfx-window" style="{_box(f["window"])}">{window}</div>'
            f'{f["svg"]}{helmet}{name_html}</div>')


CARD_FRONT_CSS = """<style>
/* Card front: the photo window, the team frame over it, then the lettering */
.cfx { position: relative; width: min(420px, 100%); margin: 0.4rem auto 2.2rem;
    container-type: inline-size; border-radius: RADIUS_CQ; box-shadow: 8px 8px 0 var(--ink); }
.cfx-window { position: absolute; overflow: hidden; background: #f6f0de;
    background-image: radial-gradient(rgba(42,33,25,.13) 1px, transparent 1.2px);
    background-size: 7px 7px; }
.cfx-photo { width: 100%; height: 100%; object-fit: cover; display: block;
    filter: saturate(0.9) contrast(1.05) sepia(0.1); }
.cfx-empty { height: 100%; display: flex; flex-direction: column; align-items: center;
    justify-content: center; gap: 4cqw; padding-bottom: 12%; box-sizing: border-box; }
.cfx-empty span { font-family: var(--font-label); font-weight: 600; font-size: 3.2cqw;
    letter-spacing: .18em; text-transform: uppercase; color: var(--muted); }
.cfx-frame { position: absolute; inset: 0; width: 100%; height: 100%; display: block;
    pointer-events: none; }
/* Grain over the printed frame, like the photo window's halftone */
.cfx::after { content: ""; position: absolute; inset: 0; pointer-events: none;
    border-radius: inherit; background-image: var(--grain); opacity: .5; mix-blend-mode: multiply; }
.cfx-medal { position: absolute; display: flex; align-items: center; justify-content: center; }
.cfx-medal img, .cfx-medal img.helmet { width: 76% !important; height: auto !important; }
.cfx-plate { position: absolute; display: flex; align-items: center; justify-content: center;
    gap: .35em; white-space: nowrap; line-height: 1; color: var(--ink); }
.cfx-plate b { font-family: var(--font-display); font-weight: 400; text-transform: uppercase;
    letter-spacing: .02em; }
.cfx-plate small { font-family: var(--font-label); font-weight: 700; font-size: .62em;
    letter-spacing: .1em; padding: .12em .35em; border: .12em solid currentColor;
    border-radius: .2em; }
.cfx-plate.dark { color: #ffffff; text-shadow: .08em .08em 0 rgba(0,0,0,.55); }
</style>""".replace("RADIUS_CQ", f"{RADIUS / W * 100:.3f}cqw")
