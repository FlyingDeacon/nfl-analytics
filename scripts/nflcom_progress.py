"""Live progress panel for scripts/collect_nflcom_history.py.

    .venv/bin/python scripts/nflcom_progress.py 1932 1998

Reads only the collector's page cache and output files, so it adds no load on
NFL.com. Ctrl-C to close.
"""
import hashlib
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_nflcom_history as c  # noqa: E402

first, last = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (1932, 1998)
years = list(range(first, last + 1))


# ── Palette: the app's vintage print colours, as 24-bit ANSI ──────────────────
def rgb(r, g, b, bg=False):
    return f"\033[{48 if bg else 38};2;{r};{g};{b}m"


RST, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
RED, MUST, CREAM, INK = rgb(200, 50, 43), rgb(232, 180, 58), rgb(248, 240, 220), rgb(138, 128, 112)
GREEN = rgb(78, 160, 92)


def key(url: str) -> Path:
    return c.CACHE / f"{hashlib.sha1(url.encode()).hexdigest()[:16]}.html"


def bar(frac: float, width: int) -> str:
    """Smooth bar: eighth-block resolution, red→mustard gradient."""
    cells = frac * width
    full, part = int(cells), int((cells - int(cells)) * 8)
    out = []
    for i in range(width):
        t = i / max(width - 1, 1)
        col = rgb(int(200 + 32 * t), int(50 + 130 * t), int(43 + 15 * t))
        if i < full:
            out.append(col + "█")
        elif i == full and part:
            out.append(col + " ▏▎▍▌▋▊▉"[part])
        else:
            out.append(INK + "·")
    return "".join(out) + RST


def spark(counts: list[int], top: int) -> str:
    blocks = " ▁▂▃▄▅▆▇█"
    return "".join(MUST + blocks[min(8, round(8 * n / top))] if n else INK + "·" for n in counts) + RST


def mmss(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}h {sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m {sec % 60:02d}s"


start, first_seen = time.time(), None
print("\033[?25l", end="")                     # hide cursor
try:
    while True:
        W = min(shutil.get_terminal_size((100, 30)).columns, 110)
        bw = max(20, W - 34)
        seasons_done = sum(key(c.BASE.format(cat="passing", year=y, sort=c.SORT["passing"])).exists()
                           for y in years)
        leaders_path = c.OUT / "season_passing_leaders.csv"
        slugs, done_slugs = [], []
        decade = {}
        if leaders_path.exists():
            lead = pd.read_csv(leaders_path)
            slugs = c.wanted_slugs(lead)
            first_year = lead[lead["slug"].isin(slugs)].groupby("slug")["season"].min()
            done_slugs = [s for s in slugs if key(c.CAREER.format(slug=s)).exists()]
            for s in slugs:
                d = int(first_year[s]) // 10 * 10
                tot, got = decade.get(d, (0, 0))
                decade[d] = (tot + 1, got + (s in done_slugs))
        n, k = len(slugs), len(done_slugs)
        finished = (c.OUT / "qb_career_passing.csv").exists()

        # Rate and ETA from pass 2's own pace.
        if k and first_seen is None:
            first_seen = (time.time(), k)
        rate = ((k - first_seen[1]) / (time.time() - first_seen[0])
                if first_seen and time.time() > first_seen[0] + 5 and k > first_seen[1] else 1 / c.PAUSE)
        eta = (n - k) / rate if n and rate else 0
        newest = max(c.CACHE.glob("*.html"), key=lambda p: p.stat().st_mtime, default=None)
        last_name = ""
        if newest and slugs:
            by_key = {key(c.CAREER.format(slug=s)).name: s for s in done_slugs[-60:] or done_slugs}
            last_name = by_key.get(newest.name, "").replace("-", " ").title()

        p1 = seasons_done / len(years)
        p2 = 1.0 if finished else (k / n if n else 0.0)
        overall = 1.0 if finished else 0.15 * p1 + 0.85 * p2

        L = []
        title = f" NFL.COM HISTORY · TOP-{c.TOP} QBS EACH SEASON "
        L.append(f"{rgb(200, 50, 43, True)}{CREAM}{BOLD}{title}{RST}{MUST}▶{RST}  "
                 f"{DIM}{first}–{last} · one page every {c.PAUSE:.0f}s · personal, non-commercial{RST}")
        L.append("")
        L.append(f"  {BOLD}{CREAM}{overall * 100:5.1f}%{RST}  {bar(overall, bw)}")
        L.append("")
        mark1 = f"{GREEN}✔{RST}" if p1 >= 1 else f"{MUST}●{RST}"
        L.append(f"  {mark1} {CREAM}Pass 1{RST} {DIM}season tables{RST}   "
                 f"{bar(p1, bw - 16)}  {seasons_done:>4}/{len(years)}")
        mark2 = f"{GREEN}✔{RST}" if finished else (f"{MUST}●{RST}" if n else f"{INK}○{RST}")
        L.append(f"  {mark2} {CREAM}Pass 2{RST} {DIM}career pages {RST}   "
                 f"{bar(p2, bw - 16)}  {k:>4}/{n or '…'}")
        L.append("")
        if decade:
            ds = sorted(decade)
            cells = "  ".join(f"{INK}{str(d)[2:]}s{RST} "
                              f"{(GREEN if g == t else MUST)}{g:>3}{RST}{INK}/{t}{RST}"
                              for d, (t, g) in ((d, decade[d]) for d in ds))
            L.append(f"  {DIM}QBs by debut decade{RST}  {cells}")
            L.append(f"  {DIM}progress by decade {RST}  "
                     + spark([round(8 * decade[d][1] / decade[d][0]) for d in ds], 8))
            L.append("")
        stats = (f"{GREEN}{BOLD}Done{RST}{DIM} · files saved in data/raw/nflcom_history/{RST}" if finished else
                 f"{DIM}elapsed{RST} {CREAM}{mmss(time.time() - start)}{RST}   "
                 f"{DIM}rate{RST} {CREAM}{rate * 60:.0f}/min{RST}   "
                 f"{DIM}left{RST} {CREAM}{mmss(eta) if n else '…'}{RST}"
                 + (f"   {DIM}latest{RST} {MUST}{last_name}{RST}" if last_name else ""))
        L.append(f"  {stats}")

        sys.stdout.write("\033[H\033[J" + "\n".join(L) + "\n")
        sys.stdout.flush()
        if finished:
            break
        time.sleep(1)
finally:
    print("\033[?25h", end="", flush=True)     # show cursor again
