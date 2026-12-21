"""Save the Pro Football Hall of Fame's offensive players, with career years.

Read from Wikipedia's list of inductees; the site marks them with a gold jacket
on the historical player tables. Rerun after each February's class is named.

    .venv/bin/python scripts/collect_hof.py
"""
import io
import re
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "hof_players.csv"
# Positions that show up in the passing, rushing and receiving tables
# Listed by Wikipedia under one name and by NFL.com under another
ALIASES = {"Alphonse Leemans": "Tuffy Leemans"}
OFFENSE = r"^(Quarterback|Running back|Halfback|Fullback|Tailback|Wide receiver|Tight end|End\b)"

r = requests.get("https://en.wikipedia.org/w/api.php", timeout=60,
                 headers={"User-Agent": "nfl-analytics/1.0 (personal project)"},
                 params=dict(action="parse", page="List of Pro Football Hall of Fame inductees",
                             prop="text", format="json", formatversion=2, redirects=1))
r.raise_for_status()
tables = [t for t in pd.read_html(io.StringIO(r.json()["parse"]["text"]))
          if {"Inductee", "Position", "Years"} <= set(map(str, t.columns))]
t = pd.concat(tables, ignore_index=True)
t = t[t["Position"].astype(str).str.match(OFFENSE)]

rows = []
for name, years in zip(t["Inductee"], t["Years"].astype(str)):
    name = re.sub(r"[*^†‡§]|\[.*?\]", "", str(name)).strip()
    yrs = [int(y) for y in re.findall(r"(?:19|20)\d\d", years)]
    nick = re.search(r'^(\S+) "([^"]+)" (.+)$', name)
    # 'Harold "Red" Grange' is filed under both names
    names = [f"{nick[1]} {nick[3]}", f"{nick[2]} {nick[3]}"] if nick else [name]
    names += [ALIASES[n] for n in names if n in ALIASES]
    rows += [dict(player=n, first=min(yrs), last=max(yrs)) for n in names if yrs]
out = (pd.DataFrame(rows).groupby("player", as_index=False)
       .agg(first=("first", "min"), last=("last", "max")))
out.to_csv(OUT, index=False)
print(len(out), "names saved to", OUT)
