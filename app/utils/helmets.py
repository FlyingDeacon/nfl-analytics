"""80s-style two-bar helmet icons for every team.

The artwork is one transparent sheet of vintage helmets in each team's current
colours and logo, every team drawn facing both ways
(data/art/helmet_sheet_pairs.webp). scripts/cut_helmet_icons.py cuts each
helmet out as app/static/helmets/<team>.png (facing right) and <team>_l.png
(facing left), which Streamlit serves as static files
(server.enableStaticServing in .streamlit/config.toml), so a page full of
helmets loads each image once.

flip=True uses the left-facing helmet, so the two teams in a matchup face each
other. Both are drawn, not mirrored, so lettered logos read correctly.
"""
import html
from pathlib import Path

_DIR = Path(__file__).resolve().parent.parent / "static" / "helmets"
_URL = "app/static/helmets"

# Height / width of the cut-out art, so <img> tags reserve the right space
_RATIO = 110 / 118

# Older and alternate abbreviations in the data
_ALIASES = {"LA": "LAR", "STL": "LAR", "SD": "LAC", "OAK": "LV", "WSH": "WAS"}


def _team(abbr) -> str:
    a = str(abbr).upper()
    return _ALIASES.get(a, a)


def has_helmet(abbr) -> bool:
    return (_DIR / f"{_team(abbr).lower()}.png").exists()


def helmet_img(abbr, size: int = 56, flip: bool = False) -> str:
    """An <img> of the team's helmet, `size` px wide (class "helmet").

    Falls back to the bare abbreviation for a team with no helmet art.
    """
    team = _team(abbr)
    if not has_helmet(team):
        return f"<b>{html.escape(str(abbr))}</b>"
    # Version the URL by the file's size and time, so a re-cut icon replaces
    # the copy a browser has cached
    name = f"{team.lower()}{'_l' if flip else ''}.png"
    st = (_DIR / name).stat()
    ver = f"{int(st.st_mtime)}{st.st_size}"
    return (f'<img class="helmet" src="{_URL}/{name}?v={ver}" '
            f'width="{size}" height="{round(size * _RATIO)}" '
            f'alt="{html.escape(team)} helmet">')
