"""Fetch free-licensed photos of the top players for the card fronts.

One Wikidata query maps each player's Pro Football Reference id to the image on
his Wikidata item (Wikimedia Commons, freely licensed; most NFL ones are game
shots). Each photo is cropped to the card's 4:5 window, saved under
app/static/photos/, and listed with its author and license in
app/static/photos/credits.csv, which the app reads.

    python scripts/fetch_card_photos.py [N]     # default: top 150 by 2025 PPR
"""
import csv
import io
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "app" / "static" / "photos"
ROSTER_URL = "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_2026.csv"
UA = {"User-Agent": "nfl-analytics-card-photos/1.0 (personal project)"}
SIZE = (1200, 1500)  # PHOTO_SPEC in app/utils/card_frames.py


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def top_players(n):
    wk = pd.read_csv(ROOT / "data/raw/weekly.csv", low_memory=False,
                     usecols=["player_id", "player_display_name", "season", "season_type",
                              "fantasy_points_ppr"])
    wk = wk[(wk.season == 2025) & (wk.season_type == "REG")]
    tot = wk.groupby(["player_id", "player_display_name"]).fantasy_points_ppr.sum()
    return tot.sort_values(ascending=False).head(n).reset_index()


def wikidata_images(pfr_ids):
    # Wikidata stores the id under its first-letter folder: "A/AlleJo02"
    vals = " ".join(f'"{i[0]}/{i}"' for i in pfr_ids)
    q = f"""SELECT ?pfr ?img WHERE {{ VALUES ?pfr {{ {vals} }}
      ?p wdt:P3561 ?pfr; wdt:P18 ?img. }}"""
    r = requests.get("https://query.wikidata.org/sparql", headers=UA,
                     params={"query": q, "format": "json"}, timeout=60)
    r.raise_for_status()
    out = {}
    for b in r.json()["results"]["bindings"]:
        out.setdefault(b["pfr"]["value"].split("/", 1)[-1], b["img"]["value"].rsplit("/", 1)[-1])
    return out


def credits(files):
    """Author and license for Commons files, 50 per request."""
    info = {}
    titles = [f"File:{requests.utils.unquote(f)}" for f in files]
    for i in range(0, len(titles), 50):
        r = requests.get("https://commons.wikimedia.org/w/api.php", headers=UA, timeout=60, params={
            "action": "query", "format": "json", "prop": "imageinfo",
            "iiprop": "url|extmetadata", "iiurlwidth": SIZE[0],
            "titles": "|".join(titles[i:i + 50])})
        for p in r.json()["query"]["pages"].values():
            ii = (p.get("imageinfo") or [{}])[0]
            md = ii.get("extmetadata", {})
            strip = lambda k: re.sub("<[^>]+>", "", md.get(k, {}).get("value", "")).strip()
            info[p["title"]] = dict(thumb=ii.get("thumburl", ""), page=ii.get("descriptionurl", ""),
                                    author=strip("Artist"), license=strip("LicenseShortName"))
    return info


def main(n=150):
    top = top_players(n)
    ros = pd.read_csv(ROSTER_URL, usecols=["gsis_id", "pfr_id"]).dropna().drop_duplicates("gsis_id")
    top = top.merge(ros, left_on="player_id", right_on="gsis_id", how="left")
    imgs = wikidata_images(top.pfr_id.dropna().unique())
    top["file"] = top.pfr_id.map(imgs)
    meta = credits(top.file.dropna().unique())

    OUT.mkdir(parents=True, exist_ok=True)
    # A photo already here that this script did not fetch (one supplied by hand)
    # is kept and wins
    old = OUT / "credits.csv"
    ours = set(pd.read_csv(old).rel) if old.exists() else set()
    # Photos looked at and turned down (not a game shot, or an old team)
    rej = OUT / "rejected.csv"
    rejected = set(pd.read_csv(rej).source) if rej.exists() else set()
    rows = pd.read_csv(old).to_dict("records") if old.exists() else []
    have = {r["player"] for r in rows}
    for _, r in top.dropna(subset=["file"]).iterrows():
        m = meta.get(f"File:{requests.utils.unquote(r.file)}", {})
        if not m.get("thumb") or m["page"] in rejected or r.player_display_name in have:
            continue
        try:
            im = Image.open(io.BytesIO(requests.get(m["thumb"], headers=UA, timeout=60).content)).convert("RGB")
        except Exception:
            continue
        # Fill the 4:5 window, keeping the top of the frame (heads sit high)
        im = ImageOps.fit(im, SIZE, Image.LANCZOS, centering=(0.5, 0.25))
        rel = f"photos/{slug(r.player_display_name)}.jpg"
        if (ROOT / "app/static" / rel).exists() and rel not in ours:
            continue
        im.save(ROOT / "app/static" / rel, quality=85)
        rows.append(dict(player=r.player_display_name, rel=rel, source=m["page"],
                         author=m["author"], license=m["license"]))
        time.sleep(0.2)

    with open(OUT / "credits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["player", "rel", "source", "author", "license"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} of {len(top)} players have a photo")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
