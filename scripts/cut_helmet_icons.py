"""Cut the team helmet icons out of the 80s helmet sheet.

Source: data/art/helmet_sheet_pairs.webp, a transparent sheet of vintage
two-bar helmets in each team's current colours and logo: 4 teams across and
8 down, each team drawn twice, facing left then facing right. Both helmets
are drawn properly (a lettered logo reads the right way on each), so a
matchup can show the two teams facing each other.

Each helmet is trimmed and saved for Streamlit to serve as a static file:
app/static/helmets/<team>.png faces right, <team>_l.png faces left. Pieces
that stand apart (a facemask bar, a stripe) go with the helmet their middle
lies in.

Run:  python scripts/cut_helmet_icons.py
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "data" / "art" / "helmet_sheet_pairs.webp"
OUT = ROOT / "app" / "static" / "helmets"

# Teams in sheet order, left to right, top to bottom
ORDER = [
    "BUF", "MIA", "NE", "NYJ",
    "BAL", "CIN", "CLE", "PIT",
    "HOU", "IND", "JAX", "TEN",
    "DEN", "KC", "LV", "LAC",
    "DAL", "NYG", "PHI", "WAS",
    "CHI", "DET", "GB", "MIN",
    "ATL", "CAR", "NO", "TB",
    "ARI", "LAR", "SF", "SEA",
]
COLS = 4
PAD = 1


def main():
    a = np.asarray(Image.open(SHEET).convert("RGBA"))
    solid = a[..., 3] > 24
    H, W = solid.shape

    # Rows: bands of the sheet with helmets in them
    rows = ndimage.binary_closing(solid.any(1), iterations=6)
    lab_r, _ = ndimage.label(rows)
    bands = [s[0] for s in ndimage.find_objects(lab_r) if s[0].stop - s[0].start > 40]
    assert len(bands) == len(ORDER) // COLS, bands

    OUT.mkdir(parents=True, exist_ok=True)
    for r, band in enumerate(bands):
        part = solid[band]
        # Columns: 8 helmets a row; split at the emptiest column near each
        # eighth of the width
        col = part.sum(0)
        n_h = COLS * 2
        cuts = [0]
        for k in range(1, n_h):
            x = round(k * W / n_h)
            win = np.arange(x - 30, x + 30)
            cuts.append(int(win[np.argmin(col[win])]))
        cuts.append(W)

        lab, n = ndimage.label(part)
        mids = ndimage.center_of_mass(part, lab, range(1, n + 1))
        owner = np.searchsorted(cuts, [m[1] for m in mids], side="right") - 1
        # Specks of a few pixels at the sheet's edge belong to no helmet
        sizes = ndimage.sum(part, lab, range(1, n + 1))
        owner[sizes < 12] = -1

        for c in range(n_h):
            team = ORDER[r * COLS + c // 2]
            name = f"{team.lower()}{'_l' if c % 2 == 0 else ''}.png"
            mask = np.isin(lab, np.nonzero(owner == c)[0] + 1)
            ys, xs = np.nonzero(mask)
            y0, y1 = max(ys.min() - PAD, 0), min(ys.max() + PAD + 1, part.shape[0])
            x0, x1 = max(xs.min() - PAD, 0), min(xs.max() + PAD + 1, W)
            px = a[band][y0:y1, x0:x1].copy()
            # Drop faint specks of a neighbour that fall in this box
            keep = ndimage.binary_dilation(mask[y0:y1, x0:x1], iterations=2)
            px[..., 3] = np.where(keep, px[..., 3], 0)
            Image.fromarray(px).save(OUT / name, optimize=True)
            print(f"{name}: {x1 - x0}x{y1 - y0}")


if __name__ == "__main__":
    main()
