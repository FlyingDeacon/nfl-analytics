"""MINT: Marginal Impact Net of Teammates. Points (and wins) above replacement.

One number for how much a QB, RB, WR or TE was worth over a freely available
player, in points. It is the football cousin of the NBA's VORP:

    MINT = sum over channels of  opportunities x (net rate - replacement rate)

Channels are passing (per dropback), receiving (per target) and rushing (per
carry). The pieces, in order:

1. Signal. Each play total is a blend of EPA and "box EPA", the EPA its plain
   box score line usually earns. EPA knows the situation; the box score is less
   exposed to one-play swings. The weights are whatever best predicted the same
   player's EPA the following season.
2. Credit. A weighted mixed model splits each rate into player + passer (or, for
   runs, team blocking) + opponent + noise. Passing EPA and receiving EPA are
   the same plays, so the passer is then scored net of what his receivers added.
3. Shrinkage. The same model pulls a rate toward what is typical for the
   player's position and workload, by exactly as much as his sample deserves.
   The variances are estimated from the data (EM-REML), not chosen by hand.
4. Replacement. The average net rate of players ranked below the league's
   starting jobs, pooled over seasons. Receivers (WR and TE) share one baseline.
5. Wins. Points / points-per-win, the latter from actual results.

Not covered: defenders, linemen, kickers, blocking, returns, and pass-catcher
value away from the target (there is no route data).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

POS = ["QB", "RB", "WR", "TE"]
# League-wide starting jobs; anyone ranked below these by volume is replacement.
JOBS = {"QB": 32, "RB": 64, "WR": 96, "TE": 32}
# Receivers share one baseline: a missing tight end's targets go to whoever is
# open, not to the backup tight end, who sees a few easy looks a week.
POOL = {"WR": "WR/TE", "TE": "WR/TE"}
EM_ITERS = 60

CHANNELS = {
    "pass": dict(epa="passing_epa", pos=["QB"], box=[
        "attempts", "completions", "passing_yards", "passing_tds", "interceptions",
        "sacks", "sack_yards", "sack_fumbles_lost"]),
    "rec": dict(epa="receiving_epa", pos=["RB", "WR", "TE"], box=[
        "targets", "receptions", "receiving_yards", "receiving_tds",
        "receiving_first_downs", "receiving_fumbles_lost"]),
    "rush": dict(epa="rushing_epa", pos=POS, box=[
        "carries", "rushing_yards", "rushing_tds", "rushing_first_downs",
        "rushing_fumbles_lost"]),
}


def _prep(weekly: pd.DataFrame) -> pd.DataFrame:
    # A game with no team on it (one in 1999) has no passer or opponent to
    # credit, and a single missing code turns the whole channel's fit to NaN.
    w = weekly[(weekly["season_type"] == "REG")
               & weekly["recent_team"].notna() & weekly["opponent_team"].notna()].copy()
    w["position"] = w["position"].replace({"FB": "RB", "HB": "RB"})
    w = w[w["position"].isin(POS)]
    num = {c for ch in CHANNELS.values() for c in ch["box"] + [ch["epa"]]}
    w[list(num)] = w[list(num)].fillna(0.0)
    w["n_pass"] = w["attempts"] + w["sacks"]
    w["n_rec"], w["n_rush"] = w["targets"], w["carries"]
    qb = (w[w["position"] == "QB"].sort_values("n_pass", ascending=False)
          .drop_duplicates(["season", "week", "recent_team"]))
    return w.merge(qb[["season", "week", "recent_team", "player_id"]]
                   .rename(columns={"player_id": "passer"}),
                   on=["season", "week", "recent_team"], how="left")


def _box_epa(d: pd.DataFrame, ch: str) -> np.ndarray:
    """EPA predicted from the box line alone (least squares, no intercept)."""
    X = d[CHANNELS[ch]["box"]].to_numpy(float)
    if ch == "rush":                       # scrambles and handoffs differ
        X = np.hstack([X, X * (d["position"] == "QB").to_numpy()[:, None]])
    b = np.linalg.lstsq(X, d[CHANNELS[ch]["epa"]].to_numpy(float), rcond=None)[0]
    return X @ b


def _blend_weight(d: pd.DataFrame, n: str, epa: str) -> float:
    """Share of the signal given to EPA: whatever best predicts next year's EPA."""
    s = (d.groupby(["player_id", "position", "season"])[[n, epa, "box"]].sum().reset_index())
    for c in (epa, "box"):
        s[c] = s[c] / s[n]
        mu = (s[c] * s[n]).groupby([s["position"], s["season"]]).transform("sum") \
            / s[n].groupby([s["position"], s["season"]]).transform("sum")
        s[c] -= mu
    nx = s[["player_id", "season", n, epa]].assign(season=s["season"] - 1)
    m = s.merge(nx, on=["player_id", "season"], suffixes=("", "_next"))
    wt = np.sqrt(2 / (1 / m[n] + 1 / m[n + "_next"]))
    best, best_w = np.inf, 0.5
    for a in np.linspace(0, 1, 21):
        x = a * m[epa] + (1 - a) * m["box"]
        # Reliability depends on volume, so shrink before scoring.
        xs = x * m[n] / (m[n] + m[n].median())
        b = (wt**2 * xs * m[epa + "_next"]).sum() / (wt**2 * xs**2).sum()
        sse = (wt**2 * (m[epa + "_next"] - b * xs) ** 2).sum()
        if sse < best:
            best, best_w = sse, a
    return float(best_w)


class _Season:
    """Cross-products for one season's mixed model: y = Xb + Zu + e, e ~ s2/n."""

    def __init__(self, d, n, factors, pos):
        self.d, self.w = d, d[n].to_numpy(float)
        self.y = (d["y"] / d[n]).to_numpy(float)
        # Role prior: position intercept and slope on log workload per game.
        load = np.log(d.groupby("player_id")[n].transform("sum")
                      / d.groupby("player_id")["week"].transform("nunique"))
        cols = []
        for p in pos:
            k = (d["position"] == p).to_numpy(float)
            if k.sum():
                c = np.average(load, weights=self.w * k)
                cols += [k, k * (load - c).to_numpy()]
        self.X = np.column_stack(cols)
        self.codes, self.levels, Z = [], [], []
        for f in factors:
            c, lv = pd.factorize(d[f])
            z = np.zeros((len(d), len(lv)))
            z[np.arange(len(d)), c] = 1
            self.codes.append(c); self.levels.append(lv); Z.append(z)
        self.W = np.hstack([self.X] + Z)
        self.C = self.W.T @ (self.W * self.w[:, None])
        self.r = self.W.T @ (self.w * self.y)
        self.p = self.X.shape[1]

    def solve(self, s2, taus):
        C = self.C.copy()
        i = self.p
        idx = []
        for t, lv in zip(taus, self.levels):
            j = np.arange(i, i + len(lv)); C[j, j] += s2 / t
            idx.append(j); i += len(lv)
        inv = np.linalg.pinv(C, hermitian=True)
        return inv @ self.r, inv, idx


def _fit(seasons: list[_Season]) -> tuple[float, list[float]]:
    """EM-REML for the noise and factor variances, shared by all seasons."""
    y2 = np.average(np.concatenate([s.y for s in seasons]) ** 2)
    k = len(seasons[0].levels)
    s2, taus = float(y2), [float(y2) / 50] * k
    for _ in range(EM_ITERS):
        num, den, sse, dof = np.zeros(k), np.zeros(k), 0.0, 0.0
        for s in seasons:
            b, inv, idx = s.solve(s2, taus)
            for i, j in enumerate(idx):
                num[i] += b[j] @ b[j] + s2 * np.trace(inv[np.ix_(j, j)])
                den[i] += len(j)
            sse += (s.w * s.y**2).sum() - b @ s.r
            dof += len(s.y) - s.p
        s2, taus = float(sse / dof), [max(float(v), 1e-8) for v in num / den]
    return s2, taus


def points_per_win(schedules: pd.DataFrame) -> float:
    g = schedules[(schedules["game_type"] == "REG") & schedules["result"].notna()]
    long = pd.concat([
        pd.DataFrame(dict(s=g["season"], t=g["home_team"], m=g["result"])),
        pd.DataFrame(dict(s=g["season"], t=g["away_team"], m=-g["result"]))])
    long["w"] = (long["m"] > 0) + 0.5 * (long["m"] == 0)
    t = long.groupby(["s", "t"]).agg(m=("m", "sum"), w=("w", "sum"), n=("m", "size"))
    x, y = t["m"], t["w"] - t["n"] / 2
    return float((x * x).sum() / (x * y).sum())


def build_mint(weekly: pd.DataFrame, schedules: pd.DataFrame,
               blend: dict[str, float] | None = None,
               credit: bool = True) -> tuple[pd.DataFrame, dict]:
    """Player-season MINT table and the fitted constants.

    `blend` overrides the EPA weight per channel and `credit=False` drops the
    teammate/opponent split; both exist so the validation script can ablate.
    """
    w = _prep(weekly)
    info: dict = {"points_per_win": points_per_win(schedules)}
    rates, rec_credit = [], None
    for ch in ("rec", "pass", "rush"):              # receivers first: passers net them out
        spec, n = CHANNELS[ch], f"n_{ch}"
        d = w[w["position"].isin(spec["pos"]) & (w[n] > 0)].copy().reset_index(drop=True)
        d["box"] = _box_epa(d, ch)
        a = (blend or {}).get(ch)
        a = _blend_weight(d, n, spec["epa"]) if a is None else a
        d["y"] = a * d[spec["epa"]] + (1 - a) * d["box"]
        if ch == "pass" and credit:
            d = d.merge(rec_credit, on=["season", "week", "recent_team"], how="left")
            team = d.groupby(["season", "week", "recent_team"])[n].transform("sum")
            d["y"] -= d["rec_credit"].fillna(0) * d[n] / team
        factors = ["player_id"]
        if credit:
            factors += {"rec": ["passer"], "pass": [], "rush": ["recent_team"]}[ch]
            factors += ["opponent_team"]
        d["passer"] = d["passer"].fillna("none")
        ss = [_Season(g.reset_index(drop=True), n, factors, spec["pos"])
              for _, g in d.groupby("season")]
        s2, taus = _fit(ss)
        info[ch] = dict(epa_weight=a, noise_sd=s2**0.5,
                        **{f"sd_{f}": t**0.5 for f, t in zip(factors, taus)})
        credits = []
        for s in ss:
            b, inv, idx = s.solve(s2, taus)
            j = idx[0][s.codes[0]]
            prior = s.X @ b[:s.p]
            s.d["rate"] = prior + b[j]
            s.d["var"] = s2 * np.diag(inv)[j]
            # What the receivers added over an average target, by team game.
            mean = np.average(prior, weights=s.w)
            s.d["rec_credit"] = (s.d["rate"] - mean) * s.w
            credits.append(s.d)
        d = pd.concat(credits)
        if ch == "rec":
            rec_credit = (d.groupby(["season", "week", "recent_team"])["rec_credit"]
                          .sum().reset_index())
        r = d.groupby(["season", "player_id", "position"]).agg(
            n=(n, "sum"), rate=("rate", "first"), var=("var", "first"),
            raw=(spec["epa"], "sum")).reset_index()
        # Era: express rates against that season's own league average.
        r["pool"] = r["position"].replace(POOL) if ch == "rec" else r["position"]
        key = [r["season"], r["pool"]]
        r["rate"] -= (r["rate"] * r["n"]).groupby(key).transform("sum") \
            / r["n"].groupby(key).transform("sum")
        r["rank"] = r.groupby(["season", "position"])["n"].rank(ascending=False, method="first")
        bench = r[r["rank"] > r["position"].map(JOBS)]
        repl = bench.groupby("pool").apply(lambda g: np.average(g["rate"], weights=g["n"]))
        info[ch]["replacement"] = repl.to_dict()
        r["value"] = r["n"] * (r["rate"] - r["pool"].map(repl))
        r["vvar"] = r["n"] ** 2 * r["var"]
        rates.append(r.assign(channel=ch))
    r = pd.concat(rates)
    piv = r.pivot_table(index=["season", "player_id"], columns="channel",
                        values=["value", "n", "raw", "rate"], aggfunc="sum")
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv["se"] = np.sqrt(r.groupby(["season", "player_id"])["vvar"].sum())
    who = (w.sort_values("week").groupby(["season", "player_id"])
           .agg(player=("player_display_name", "last"), position=("position", "last"),
                team=("recent_team", "last"), ppr=("fantasy_points_ppr", "sum")))
    used = w[(w["n_pass"] + w["n_rec"] + w["n_rush"]) > 0]
    who["games"] = used.groupby(["season", "player_id"])["week"].nunique()
    out = who.join(piv, how="inner").reset_index()
    vals = [f"value_{c}" for c in CHANNELS]
    out[vals] = out[vals].fillna(0.0)
    out["mint"] = out[vals].sum(axis=1)
    out["mint_pg"] = out["mint"] / out["games"]
    out["mint_wins"] = out["mint"] / info["points_per_win"]
    return out.sort_values(["season", "mint"], ascending=[False, False]), info


# ── Saved results ────────────────────────────────────────────────────────────
# Fitting takes 30+ seconds (minutes on a small server), so the result is saved
# beside the data and reused for as long as the player logs are byte-for-byte
# the same. The key is a hash of the files, not their mtimes: a git checkout
# rewrites every mtime but not the content.
def _fingerprint(*paths, extra: str = "") -> str:
    import hashlib
    h = hashlib.sha1()
    for p in paths:
        h.update(Path(p).read_bytes())
    h.update(extra.encode())
    return h.hexdigest()


def _model_source() -> str:
    """The code and settings that decide MINT's numbers, as one string.

    Part of the saved file's key, so changing the method refits. Only the fit
    itself counts: adding a helper elsewhere in this file (like explain())
    leaves the key alone, so it doesn't cost visitors a minutes-long refit.
    """
    import inspect
    parts = [inspect.getsource(o) for o in
             (_prep, _box_epa, _blend_weight, _Season, _fit, points_per_win, build_mint, mint_input)]
    parts.append(repr((POS, JOBS, POOL, EM_ITERS, CHANNELS)))
    return "\n".join(parts)


def history_path(raw_dir) -> Path:
    """Completed seasons, 1999 on, from nflverse's current player-stats release.

    weekly.csv's 2016-2025 rows came from an older release whose EPA model runs
    about 16% wider. Ranks agree (r = 0.997) but mixing the two would shrink
    every pre-2016 season, so MINT reads all completed seasons from this one
    file and takes only the in-progress season from weekly.csv (whose current
    rows already come from the new release). Rebuild with
    scripts/update_2026_data.py's update_mint_history().
    """
    return Path(raw_dir) / "mint_history.parquet"


def mint_input(raw_dir, weekly: pd.DataFrame) -> pd.DataFrame:
    """Frozen history plus whatever weekly.csv has after it."""
    hp = history_path(raw_dir)
    if not hp.exists():
        return weekly
    hist = pd.read_parquet(hp)
    later = weekly[weekly["season"] > hist["season"].max()]
    return pd.concat([hist, later[[c for c in hist.columns if c in later.columns]]],
                     ignore_index=True)


def load_or_build(raw_dir, derived_dir, weekly=None, schedules=None):
    """(table, info) from data/derived/mint.parquet, rebuilt if the data changed.

    `weekly` and `schedules` are only read when a rebuild is needed; pass them
    if the caller already has them, or leave them None to read the CSVs.
    """
    import json
    raw, der = Path(raw_dir), Path(derived_dir)
    # Keyed on the player logs only. The weekly score pull rewrites
    # schedules.csv, which feeds nothing but points-per-win; refitting for that
    # would cost every deployed visitor minutes for a rounding change.
    srcs = [raw / "weekly.csv"] + ([history_path(raw)] if history_path(raw).exists() else [])
    # The fitting code is part of the key too, so a change to the method refits.
    key = _fingerprint(*srcs, extra=_model_source())
    table, meta = der / "mint.parquet", der / "mint.json"
    if table.exists() and meta.exists():
        m = json.loads(meta.read_text())
        if m.get("key") == key:
            out, info = pd.read_parquet(table), m["info"]
            _ensure_extras(raw, der, srcs, info, weekly)
            return out, info
    weekly = _read_weekly(raw) if weekly is None else weekly
    if schedules is None:
        schedules = pd.read_csv(raw / "schedules.csv", low_memory=False)
    out, info = build_mint(mint_input(raw, weekly), schedules)
    der.mkdir(parents=True, exist_ok=True)
    out.to_parquet(table, index=False)
    meta.write_text(json.dumps({"key": key, "info": info}, indent=1, default=float))
    _ensure_extras(raw, der, srcs, info, weekly)
    return out, info


def _read_weekly(raw: Path) -> pd.DataFrame:
    w = pd.read_csv(raw / "weekly.csv", low_memory=False)
    w.columns = [c.lower().strip() for c in w.columns]
    return w


# ── Explaining one season ────────────────────────────────────────────────────
def explain(raw_dir, weekly: pd.DataFrame, info: dict, name: str, season: int) -> dict:
    """Split one QB season's pass and rush rates into the model's adjustments.

    Re-solves that season with the saved variance settings (no refit, about a
    second) and walks from the raw EPA edge to the final rate:
      pass: raw → receivers' share → opponents → sample size/workload
      rush: raw → stat-line blend → blockers → opponents → sample size/workload
    Every number is per play and measured against that season's average QB.
    """
    w = _prep(mint_input(raw_dir, weekly))

    def channel(ch):
        spec, n = CHANNELS[ch], f"n_{ch}"
        d = w[w["position"].isin(spec["pos"]) & (w[n] > 0)].copy().reset_index(drop=True)
        d["box"] = _box_epa(d, ch)
        a = info[ch]["epa_weight"]
        d["y"] = a * d[spec["epa"]] + (1 - a) * d["box"]
        d = d[d["season"] == season].reset_index(drop=True)
        d["passer"] = d["passer"].fillna("none")
        return d, n

    def solve(d, n, ch, factors, pos):
        i = info[ch]
        s = _Season(d, n, factors, pos)
        b, _, idx = s.solve(i["noise_sd"] ** 2, [i[f"sd_{f}"] ** 2 for f in factors])
        prior = s.X @ b[:s.p]
        s.d["rate"] = prior + b[idx[0][s.codes[0]]]
        for k, f in enumerate(factors[1:], start=1):
            s.d[f"u_{f}"] = b[idx[k][s.codes[k]]]
        return s.d, prior, s.w

    # Receivers: what each target-catcher added over an average target.
    d, n = channel("rec")
    rd, prior, wt = solve(d, n, "rec", ["player_id", "passer", "opponent_team"], CHANNELS["rec"]["pos"])
    avg_target = np.average(prior, weights=wt)
    rd["rec_credit"] = (rd["rate"] - avg_target) * wt
    rd["prior"] = prior
    rc = rd.groupby(["season", "week", "recent_team"])["rec_credit"].sum().reset_index()
    lg_signal = rd["y"].sum() / rd[n].sum()

    # Passing.
    d, n = channel("pass")
    d["raw_y"] = d["y"]
    d = d.merge(rc, on=["season", "week", "recent_team"], how="left")
    team = d.groupby(["season", "week", "recent_team"])[n].transform("sum")
    d["share"] = d["rec_credit"].fillna(0) * d[n] / team
    d["y"] -= d["share"]
    pd_, _, _ = solve(d, n, "pass", ["player_id", "opponent_team"], ["QB"])
    pd_["opp"] = pd_["u_opponent_team"] * pd_[n]
    g = pd_.groupby("player_id").agg(n=(n, "sum"), rate=("rate", "first"), raw=("raw_y", "sum"),
                                     adj=("y", "sum"), opp=("opp", "sum"),
                                     name=("player_display_name", "last"), team=("recent_team", "last"))
    N = g["n"].sum()
    me = g[g["name"] == name].iloc[0]
    raw = me.raw / me.n - g.raw.sum() / N
    rec = (me.adj / me.n - g.adj.sum() / N) - raw
    opp = -(me.opp / me.n - g.opp.sum() / N)
    final = me.rate - np.average(g.rate, weights=g.n)
    receivers = (rd[rd["recent_team"] == me.team].groupby("player_display_name")["rec_credit"].sum()
                 .sort_values(ascending=False))
    # The team's top receiver, worked through as an example.
    tr = rd[(rd["recent_team"] == me.team) & (rd["player_display_name"] == receivers.index[0])]
    t = tr["n_rec"].sum()
    top = dict(name=receivers.index[0], targets=t, catches=tr["receptions"].sum(),
               yards=tr["receiving_yards"].sum(), tds=tr["receiving_tds"].sum(),
               epa=tr["receiving_epa"].sum(), epa_weight=info["rec"]["epa_weight"],
               signal=tr["y"].sum() / t, league_signal=lg_signal, rate=tr["rate"].iloc[0],
               role=tr["prior"].iloc[0], avg_target=avg_target,
               credit=float(((tr["rate"] - avg_target) * tr["n_rec"]).sum()))
    out = {"pass": dict(raw=raw, receivers=rec, opponents=opp,
                        sample=final - (raw + rec + opp), final=final),
           "receivers": receivers.to_dict(), "team": me.team, "top_receiver": top}

    # Rushing (QB carries only).
    d, n = channel("rush")
    d["raw_y"] = d["rushing_epa"]
    rr, _, _ = solve(d, n, "rush", ["player_id", "recent_team", "opponent_team"], POS)
    q = rr[rr["position"] == "QB"].copy()
    q["tm"], q["op"] = q["u_recent_team"] * q[n], q["u_opponent_team"] * q[n]
    g = q.groupby("player_id").agg(n=(n, "sum"), rate=("rate", "first"), raw=("raw_y", "sum"),
                                   y=("y", "sum"), tm=("tm", "sum"), op=("op", "sum"),
                                   name=("player_display_name", "last"))
    N = g["n"].sum()
    me = g[g["name"] == name].iloc[0]
    raw = me.raw / me.n - g.raw.sum() / N
    blend = (me.y / me.n - g.y.sum() / N) - raw
    blockers = -(me.tm / me.n - g.tm.sum() / N)
    opp = -(me.op / me.n - g.op.sum() / N)
    final = me.rate - np.average(g.rate, weights=g.n)
    out["rush"] = dict(raw=raw, blend=blend, blockers=blockers, opponents=opp,
                       sample=final - (raw + blend + blockers + opp), final=final)
    return out


# ── Saved extras for the MINT pages ──────────────────────────────────────────
# Small files written beside mint.parquet so the pages never load 28 seasons of
# player logs (about 120 MB) just to find a few leaders or explain one season.
# Streamlit Cloud gives the whole app about 1 GB; the pages used to spend a
# third of it on this.
EXAMPLE = ("Cam Newton", 2015)
BOX = ["attempts", "completions", "passing_yards", "passing_tds", "interceptions", "sacks",
       "sack_yards", "sack_fumbles_lost", "passing_epa", "carries", "rushing_yards",
       "rushing_tds", "rushing_first_downs", "rushing_fumbles_lost", "rushing_epa"]


def _extras_key(srcs) -> str:
    import inspect
    code = _model_source() + inspect.getsource(explain) + inspect.getsource(build_extras)
    return _fingerprint(*srcs, extra=code + repr((EXAMPLE, BOX)))


def _ensure_extras(raw: Path, der: Path, srcs, info: dict, weekly=None) -> None:
    import json
    meta = der / "mint_extras.json"
    key = _extras_key(srcs)
    if meta.exists() and json.loads(meta.read_text()).get("key") == key \
            and (der / "mint_leaders.parquet").exists() and (der / "mint_faces.parquet").exists():
        return
    build_extras(raw, der, _read_weekly(raw) if weekly is None else weekly, info, key)


def build_extras(raw_dir, derived_dir, weekly: pd.DataFrame, info: dict, key: str = "") -> None:
    """Passing leaders, headshots, the current week and the worked example."""
    import json
    der = Path(derived_dir)
    mi = mint_input(raw_dir, weekly)
    reg = mi[mi["season_type"] == "REG"]
    # Each season's leaders in passing yards and TDs (ties share it).
    t = reg.groupby(["season", "player_id"])[["passing_yards", "passing_tds"]].sum().reset_index()
    for c, flag in (("passing_yards", "yds_lead"), ("passing_tds", "td_lead")):
        t[flag] = t[c] == t.groupby("season")[c].transform("max")
    t[t["yds_lead"] | t["td_lead"]][["season", "player_id", "yds_lead", "td_lead"]] \
        .to_parquet(der / "mint_leaders.parquet", index=False)
    # Latest headshot per player, as nfl.com's face-cropped thumbnail.
    f = (mi.dropna(subset=["headshot_url"]).sort_values(["season", "week"])
         .groupby("player_id")["headshot_url"].last())
    f = f.str.replace("/f_auto,q_auto/", "/f_png,q_auto,c_thumb,g_face,w_96,h_96/", regex=False)
    f.rename("face").reset_index().to_parquet(der / "mint_faces.parquet", index=False)
    cur = int(weekly["season"].max())
    cur_week = int(weekly.loc[weekly["season"] == cur, "week"].max())
    # The worked example: one QB season's stat line, league averages, adjustments.
    name, season = EXAMPLE
    s = reg[reg["season"] == season]
    me, qbs = s[s["player_display_name"] == name], s[s["position"] == "QB"]
    face = me["headshot_url"].dropna()
    ex = explain(raw_dir, weekly, info, name, season)
    example = dict(
        name=name, season=season, box={c: float(me[c].sum()) for c in BOX},
        league_pass=float(qbs["passing_epa"].sum() / (qbs["attempts"] + qbs["sacks"]).sum()),
        league_rush=float(qbs["rushing_epa"].sum() / qbs["carries"].sum()),
        face=(face.iloc[-1].replace("/f_auto,q_auto/", "/f_png,q_auto,c_thumb,g_face,w_160,h_160/")
              if len(face) else ""),
        explain=ex)
    (der / "mint_extras.json").write_text(json.dumps(
        {"key": key, "cur_week": cur_week, "example": example}, indent=1, default=float))


def load_extras(derived_dir) -> tuple[pd.DataFrame, dict, dict]:
    """(leaders, {player_id: face url}, {"cur_week", "example"}) from the saved files."""
    import json
    der = Path(derived_dir)
    faces = pd.read_parquet(der / "mint_faces.parquet")
    return (pd.read_parquet(der / "mint_leaders.parquet"),
            dict(zip(faces["player_id"], faces["face"])),
            json.loads((der / "mint_extras.json").read_text()))
