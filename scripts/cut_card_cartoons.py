"""Cut the card-back cartoons out of the cartoon sheet.

Source: data/art/card_cartoons_sheet.webp, 20 hand-drawn football cartoons
(players, referees, a coach) in 4 rows of 5 on a transparent background. Each
is saved, trimmed, as app/static/cartoons/<name>.png for Streamlit to serve as
a static file. Pieces of a drawing that stand apart (a ball, a flag, motion
lines) go with the drawing their middle lies in, so neighbours that touch
(an outstretched arm) still split cleanly.

Run:  python scripts/cut_card_cartoons.py
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "data" / "art" / "card_cartoons_sheet.webp"
OUT = ROOT / "app" / "static" / "cartoons"

# The drawings in sheet order, left to right, top to bottom
NAMES = [
    ["qb_pass", "ref_touchdown", "stiff_arm", "diving_catch", "field_goal"],
    ["ref_first_down", "tackle", "ref_flag", "center_snap", "high_catch"],
    ["ref_whistle", "punt", "dive_pylon", "ref_timeout", "fumble"],
    ["wrap_tackle", "chain_gang", "runner", "coach", "ref_hips"],
]
PAD = 4


def main():
    img = Image.open(SHEET).convert("RGBA")
    a = np.asarray(img)
    solid = a[..., 3] > 40
    H, W = solid.shape

    # Rows: bands of the sheet with drawing in them
    rows = ndimage.binary_closing(solid.any(1), iterations=25)
    lab_r, nr = ndimage.label(rows)
    bands = [s[0] for s in ndimage.find_objects(lab_r) if s[0].stop - s[0].start > 80]
    assert len(bands) == len(NAMES), bands

    OUT.mkdir(parents=True, exist_ok=True)
    for band, names in zip(bands, NAMES):
        part = solid[band]
        # Columns: split at the emptiest column near each fifth of the width
        col = part.sum(0)
        cuts = [0]
        for k in range(1, len(names)):
            x = round(k * W / len(names))
            win = np.arange(x - 60, x + 60)
            cuts.append(int(win[np.argmin(col[win])]))
        cuts.append(W)

        # Each piece of ink goes to the column its middle lies in
        lab, n = ndimage.label(ndimage.binary_dilation(part, iterations=1))
        mids = ndimage.center_of_mass(part, lab, range(1, n + 1))
        owner = np.searchsorted(cuts, [m[1] for m in mids], side="right") - 1

        for c, name in enumerate(names):
            ids = np.nonzero(owner == c)[0] + 1
            mask = np.isin(lab, ids) & part
            ys, xs = np.nonzero(mask)
            y0, y1 = max(ys.min() - PAD, 0), min(ys.max() + PAD + 1, part.shape[0])
            x0, x1 = max(xs.min() - PAD, 0), min(xs.max() + PAD + 1, W)
            px = a[band][y0:y1, x0:x1].copy()
            keep = ndimage.binary_dilation(mask[y0:y1, x0:x1], iterations=2)
            px[..., 3] = np.where(keep, px[..., 3], 0)
            Image.fromarray(px).save(OUT / f"{name}.png", optimize=True)
            print(f"{name}: {x1 - x0}x{y1 - y0}")


if __name__ == "__main__":
    main()
