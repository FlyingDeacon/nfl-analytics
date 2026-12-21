"""Copy NFL.com's historical QB stats into data/raw/nflcom_history/.

For MINT Classic (seasons before nflverse's 1999 play-by-play). Two passes:

1. Season passing leaderboards, e.g.
   https://www.nfl.com/stats/player-stats/category/passing/1985/reg/all/passingyards/desc
   to find who threw passes each year. NFL.com's paging stops after 50 rows
   (the next-page cursor repeats page 2), so this is each season's top 50 by
   yards: every starter and main backup, but not the odd trick-play passer.
2. The career page of each season's top 10 passers by yards (--top), e.g.
   https://www.nfl.com/players/dan-marino/stats/career
   which lists every season with team, games, passing (sacks included) and
   rushing. These rows are what MINT Classic uses.

Polite by design, for a non-commercial project: one request at a time, a pause
between requests, every page cached on disk so a re-run never fetches it twice,
and a stop on any error rather than retrying hard.

    .venv/bin/python scripts/collect_nflcom_history.py 1940 1998
"""
from __future__ import annotations

import argparse
import hashlib
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "nflcom_history"
CACHE = OUT / "_pages"
PAUSE = 3.0            # seconds between requests
UA = "Mozilla/5.0 (personal non-commercial NFL analytics project)"
BASE = "https://www.nfl.com/stats/player-stats/category/{cat}/{year}/reg/all/{sort}/desc"
SORT = {"passing": "passingyards", "rushing": "rushingyards"}

_last = 0.0


def _get(url: str) -> str:
    key = hashlib.sha1(url.encode()).hexdigest()[:16]
    path = CACHE / f"{key}.html"
    if path.exists():
        return path.read_text()
    global _last
    wait = PAUSE - (time.time() - _last)
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read().decode("utf-8", "replace")
    _last = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return body


def _cell(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", s)).strip()


def parse(page: str) -> tuple[list[str], list[list[str]], list[str], str | None]:
    """(headers, rows, player slugs, next-page cursor) from one table page."""
    t = re.search(r"<table.*?</table>", page, re.S)
    if not t:
        return [], [], [], None
    t = t.group(0)
    heads = [_cell(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", t, re.S)]
    rows, slugs = [], []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", re.search(r"<tbody.*?</tbody>", t, re.S).group(0)
                         if "<tbody" in t else "", re.S):
        cells = [re.sub(r"\s+", " ", _cell(c)) for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if cells:
            rows.append(cells)
            m = re.search(r'href="/players/([^/"]+)/', tr)
            slugs.append(m.group(1) if m else "")
    nxt = re.search(r'class="nfl-o-table-pagination__next"[^>]*href="([^"]+)"', page) \
        or re.search(r'href="([^"]+)"[^>]*class="nfl-o-table-pagination__next"', page)
    return heads, rows, slugs, (html.unescape(nxt.group(1)) if nxt else None)


def season(cat: str, year: int) -> pd.DataFrame:
    url = BASE.format(cat=cat, year=year, sort=SORT[cat])
    frames, seen = [], set()
    while url and url not in seen:
        seen.add(url)
        heads, rows, slugs, nxt = parse(_get(url))
        if rows:
            df = pd.DataFrame(rows, columns=heads[:len(rows[0])])
            df.insert(1, "slug", slugs)
            frames.append(df)
        url = ("https://www.nfl.com" + nxt) if nxt and nxt.startswith("/") else nxt
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    df.insert(0, "season", year)
    return df


CAREER = "https://www.nfl.com/players/{slug}/stats/career"
TOP = 10   # career pages only for each season's top N passers by yards


def wanted_slugs(leaders: pd.DataFrame, top: int = TOP) -> list[str]:
    """Players who ranked in a season's top `top` by passing yards, any season.

    The leaderboards are already sorted by yards, so rank is row order. Lesser
    passers are left out; their season lines (top 50) stay in the leaders file,
    which is enough to set a replacement level.
    """
    rank = leaders.groupby("season").cumcount() + 1
    return sorted(s for s in leaders.loc[rank <= top, "slug"].dropna().unique() if s)


def career(slug: str) -> dict[str, pd.DataFrame]:
    """{"passing": ..., "rushing": ...} season rows from one player's career page."""
    page = _get(CAREER.format(slug=slug))
    out = {}
    for t in re.findall(r"<table.*?</table>", page, re.S):
        heads = [_cell(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", t, re.S)]
        kind = ("passing" if "COMP" in heads else
                "rushing" if heads[3:5] == ["ATT", "YDS"] and "FUM" in heads else None)
        if not kind or kind in out:
            continue
        rows = [[re.sub(r"\s+", " ", _cell(c)) for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
                for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S)]
        rows = [r for r in rows if r and re.fullmatch(r"\d{4}", r[0])]
        if rows:
            n = min(len(heads), min(len(r) for r in rows))
            df = pd.DataFrame([r[:n] for r in rows], columns=heads[:n])
            df.insert(0, "slug", slug)
            out[kind] = df
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--top", type=int, default=TOP)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        # Pass 1: who passed each season.
        seasons = []
        for year in range(a.first, a.last + 1):
            df = season("passing", year)
            print(f"season {year}: {len(df)} passers", flush=True)
            seasons.append(df)
        leaders = pd.concat(seasons, ignore_index=True)
        leaders.to_csv(OUT / "season_passing_leaders.csv", index=False)
        # Pass 2: each passer's career page.
        slugs = wanted_slugs(leaders, a.top)
        got = {"passing": [], "rushing": []}
        for i, slug in enumerate(slugs, 1):
            for k, df in career(slug).items():
                got[k].append(df)
            if i % 25 == 0 or i == len(slugs):
                print(f"careers: {i}/{len(slugs)}", flush=True)
    except Exception as exc:      # stop, don't hammer a site that is pushing back
        print(f"stopped on {exc!r}; re-run to resume from the page cache", file=sys.stderr)
        sys.exit(1)
    for k, frames in got.items():
        pd.concat(frames, ignore_index=True).to_csv(OUT / f"qb_career_{k}.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
