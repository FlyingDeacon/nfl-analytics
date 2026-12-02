"""Grade the frozen 2026 big board against what 2026 actually produced.

Three sources are joined here and nothing is recomputed:

  1. data/snapshots/big_board_2026_preseason_<scoring>.csv — the PREDICTION.
     Read from the frozen snapshot rather than rebuilt, because the live board
     is no longer the board that was published: a dozen commits have repriced
     players since (Jacobs, Gibbs, the SEA/TB backfields), and once 2026 games
     are in weekly.csv a rebuild is answering a different question anyway. See
     scripts/freeze_big_board.py. Grading a projection against a copy of itself
     that has been quietly edited with hindsight is the one failure mode this
     whole file exists to avoid.

  2. data/raw/weekly.csv, season 2026 — the OUTCOME.

  3. data/raw/player_notes_2026.csv — the human CONTEXT, hand-maintained.
     Why a player missed or beat his projection is not in the box score. An
     injury, a suspension and a committee that collapsed into one back all look
     identical here — a low points total — and only the first two are excuses.
     The model cannot learn from the gap without knowing which it was, so the
     reason is typed by a person and kept in git where it can be reviewed.

WHY TWO VERDICTS PER PLAYER

Total points is what a season actually cost a roster, so it cannot be dropped.
But it scores availability, not forecasting: Justin Jefferson projected 43rd
and finished 326th on one game played, which says nothing at all about whether
the projection was good. Points per game is the fair read on the projection,
and is noise on a two-game sample. So both are reported, always, next to games
played — the three together are what make an injury legible as an injury
instead of as a modelling error.

K AND DEF ARE NOT GRADED

weekly.csv carries no kicking columns at all, so every kicker sums to exactly
0.0 fantasy points over a full season of games. That is a gap in the source,
not a kicker who never scored, and reporting it as a 218-place miss would be
simply false. Team defenses are not in weekly.csv in any form. Both positions
are dropped, and the page says so rather than showing a silent 0.
"""
from __future__ import annotations

import pandas as pd

from utils.nfl_data_core import get_base_dir, normalize_name

SEASON = 2026

# Snapshot filenames use underscores where the scoring label has spaces.
SCORING_FILE = {
    "PPR": "big_board_2026_preseason_PPR.csv",
    "Half PPR": "big_board_2026_preseason_Half_PPR.csv",
    "Standard": "big_board_2026_preseason_Standard.csv",
}

# Which weekly.csv column each scoring format grades against. Half PPR has no
# column of its own and is derived; see _actual_points.
SCORING_COL = {
    "PPR": "fantasy_points_ppr",
    "Half PPR": None,
    "Standard": "fantasy_points",
}

# Positions the source data cannot grade — see module docstring.
UNGRADED_POS = ("K", "DEF")

NOTES_FILE = "player_notes_2026.csv"

# Free text, but these are the ones the page gives a colour and groups by. A
# status outside this set still displays; it just renders neutral.
STATUSES = ("injured", "suspended", "benched", "usage", "role", "rookie", "other")


def notes_path():
    return get_base_dir() / "data" / "raw" / NOTES_FILE


def snapshot_path(scoring: str = "PPR"):
    return (get_base_dir() / "data" / "snapshots"
            / SCORING_FILE.get(scoring, SCORING_FILE["PPR"]))


def load_notes() -> pd.DataFrame:
    """The hand-written context file, or an empty frame shaped like it.

    A missing file is normal — it means nobody has written a note yet — so this
    returns the empty frame rather than raising, and the page renders without
    the Note column populated.
    """
    cols = ["player", "status", "note"]
    path = notes_path()
    if not path.exists():
        return pd.DataFrame(columns=cols + ["_key"])
    df = pd.read_csv(path)
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[cols].fillna("")
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df["note"] = df["note"].astype(str).str.strip()
    # Match on the normalized name so "Marvin Harrison Jr." in the notes file
    # reaches "Marvin Harrison" on the board without the author having to know
    # which spelling the snapshot happened to freeze.
    df["_key"] = df["player"].map(normalize_name)
    return df.drop_duplicates("_key", keep="last")


def _actual_points(weekly: pd.DataFrame, scoring: str) -> pd.Series:
    """Per-week fantasy points in the requested scoring format.

    Half PPR is the exact midpoint of Standard and PPR — half-PPR awards 0.5
    per reception, which is the mean of 0 and 1 — so it is computed rather than
    looked up, matching how the projection page derives the same column.
    """
    col = SCORING_COL.get(scoring)
    if col is not None:
        return pd.to_numeric(weekly[col], errors="coerce").fillna(0.0)
    std = pd.to_numeric(weekly["fantasy_points"], errors="coerce").fillna(0.0)
    ppr = pd.to_numeric(weekly["fantasy_points_ppr"], errors="coerce").fillna(0.0)
    return (std + ppr) / 2.0


def actual_season(weekly: pd.DataFrame, scoring: str = "PPR") -> pd.DataFrame:
    """Per-player 2026 regular-season totals: points, games, PPG."""
    df = weekly[(weekly["season"] == SEASON)].copy()
    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"]

    name_col = next((c for c in ("player_display_name", "player_name", "name")
                     if c in df.columns), None)
    if name_col is None or df.empty:
        return pd.DataFrame(columns=["_key", "actual_pts", "games", "actual_ppg"])

    df["_pts"] = _actual_points(df, scoring)
    df["_key"] = df[name_col].map(normalize_name)

    out = (df.groupby("_key", as_index=False)
             .agg(actual_pts=("_pts", "sum"), games=("week", "nunique")))
    out["actual_ppg"] = (out["actual_pts"] / out["games"].where(out["games"] > 0)).round(2)
    out["actual_pts"] = out["actual_pts"].round(1)
    return out


def team_games_map(schedule: pd.DataFrame) -> pd.Series:
    """Games each team has actually finished in 2026, indexed by team code.

    Per-team and not a league-wide maximum, because byes do not land in the
    same week for everybody. In Week 12 of 2026 twelve teams have played 10
    games and the rest 11, so grading attendance against the league max
    invents a missed game for every healthy player on a team that has had its
    bye. That reads as an injury on this page, and it silently inflates the
    availability share of every miss the page reports.
    """
    g = schedule[(schedule["season"] == SEASON)]
    if "game_type" in g.columns:
        g = g[g["game_type"] == "REG"]
    done = g[pd.to_numeric(g["home_score"], errors="coerce").notna()]
    if done.empty:
        return pd.Series(dtype="int64")
    return pd.concat([done["home_team"], done["away_team"]]).value_counts()


def team_games_played(schedule: pd.DataFrame) -> int:
    """Most games any team has finished in 2026 — for "through N games" prose only.

    Use team_games_map for anything per-player; see the note there.
    """
    counts = team_games_map(schedule)
    return 0 if counts.empty else int(counts.max())


def report_card(weekly: pd.DataFrame, schedule: pd.DataFrame | None = None,
                scoring: str = "PPR") -> pd.DataFrame:
    """Frozen board joined to actual 2026 production and the notes file.

    Ranks are computed WITHIN the frozen board's own universe, not across every
    player who took a snap in 2026. That keeps the two rank columns comparable:
    projected rank 1-433 against actual rank 1-433 over the same 433 names. An
    actual rank drawn from the whole league would be measuring a different
    population and the delta would not mean anything.

    Returns one row per graded board player, with:
        proj_rank/actual_rank, rank_delta  (negative = outperformed the board)
        ppg_rank, ppg_rank_delta           same, with availability held out
        predicted_pts                      full-season projection, as published
        actual_pts                          banked so far, NOT full season
        pace_pts, pts_delta                actual rate projected to full season
        pred_ppg/actual_ppg, ppg_delta
        games, played (False for a board player with no 2026 snaps)
        team_games, missed                  attendance against HIS OWN team
        status, note                        from the notes file
    """
    path = snapshot_path(scoring)
    if not path.exists():
        return pd.DataFrame()

    board = pd.read_csv(path)
    board = board[~board["pos"].isin(UNGRADED_POS)].copy()
    board["_key"] = board["player"].map(normalize_name)
    # injury_risk is frozen with display padding ("      Yes      ").
    board["injury_risk"] = board["injury_risk"].fillna("").astype(str).str.strip()

    out = board.merge(actual_season(weekly, scoring), on="_key", how="left")

    # A board player with no 2026 rows did not score zero — he did not play.
    # Distinguishing the two matters: zero is a result, absence is not, and
    # only one of them belongs in a points-per-game average.
    out["played"] = out["games"].notna() & (out["games"] > 0)
    out["games"] = out["games"].fillna(0).astype(int)
    out["actual_pts"] = out["actual_pts"].fillna(0.0)
    out.loc[~out["played"], "actual_ppg"] = pd.NA

    out["proj_rank"] = out["predicted_pts"].rank(ascending=False, method="min").astype(int)
    out["actual_rank"] = out["actual_pts"].rank(ascending=False, method="min").astype(int)
    # Negative = finished higher than projected. Signed this way so the column
    # reads like a golf score, which is how the eye wants to scan it.
    out["rank_delta"] = out["actual_rank"] - out["proj_rank"]

    # A second ordering with availability held out. actual_rank is banked
    # points, so it ranks a hurt star below a healthy backup — true, and the
    # thing a roster felt, but it is not the board's ordering being tested.
    out["ppg_rank"] = (pd.to_numeric(out["actual_ppg"], errors="coerce")
                       .rank(ascending=False, method="min"))
    out["ppg_rank_delta"] = out["ppg_rank"] - out["proj_rank"]

    # predicted_pts is a FULL-SEASON projection; actual_pts is only the games
    # played so far. Subtracting them would hand every player on earth a large
    # negative miss a third of the way through a season and call it model
    # error. So the points comparison is made on a full-season PACE instead —
    # what this rate of scoring projects to over the games the board expected
    # him to play — and the banked total is kept beside it, unmodified, because
    # that is the number that actually won or lost a matchup.
    out["pace_pts"] = (pd.to_numeric(out["actual_ppg"], errors="coerce")
                       * pd.to_numeric(out["proj_games"], errors="coerce")).round(1)
    out["pts_delta"] = (out["pace_pts"] - out["predicted_pts"]).round(1)
    out["ppg_delta"] = (pd.to_numeric(out["actual_ppg"], errors="coerce")
                        - pd.to_numeric(out["pred_ppg"], errors="coerce")).round(2)

    # Attendance, against the games HIS team has played rather than the league
    # maximum. Without this a healthy player on a team that has had its bye
    # looks like he missed one.
    if schedule is not None:
        tg = team_games_map(schedule)
        out["team_games"] = pd.to_numeric(out["team"].map(tg), errors="coerce")
    else:
        out["team_games"] = pd.NA
    out["missed"] = (out["team_games"] - out["games"]).clip(lower=0)

    notes = load_notes()
    out = out.merge(notes[["_key", "status", "note"]], on="_key", how="left")
    out["status"] = out["status"].fillna("")
    out["note"] = out["note"].fillna("")

    return out.sort_values("proj_rank").reset_index(drop=True)


# A board player is "notable" for note-writing purposes if he was projected
# inside this many picks. Variance at pick 350 is noise and nobody drafted him;
# scoping the worklist is what keeps it a worklist rather than 177 rows.
NOTABLE_RANK = 100
NOTABLE_DELTA = 25


def needs_note(card: pd.DataFrame) -> pd.DataFrame:
    """Draftable players whose result moved a lot and nobody has explained yet.

    This is the page's to-do list: every row here is a gap between the board
    and reality that the model cannot learn from until someone says why.
    """
    if card.empty:
        return card
    return card[(card["proj_rank"] <= NOTABLE_RANK)
                & (card["rank_delta"].abs() >= NOTABLE_DELTA)
                & (card["note"] == "")].sort_values("proj_rank")


# Below this many games a points-per-game figure is one bad afternoon wide,
# so every rate-based view on this page is gated on it.
MIN_RATE_GAMES = 4


def rate_outliers(card: pd.DataFrame, direction: str = "miss",
                  min_games: int = MIN_RATE_GAMES,
                  max_rank: int | None = None) -> pd.DataFrame:
    """Players the board priced most wrongly ON RATE — one direction at a time.

    Deliberately NOT sorted by rank delta. Rank delta at the bottom of the
    board is an artifact rather than a miss: a player projected 300th who
    plays at all leaps a hundred places, so the median rank delta in the
    250-400 tier is about -65. Sorting by it fills the view with backups who
    did nothing surprising and buries the real errors. Rate is what the model
    actually predicted, so the PPG delta is the thing to rank by.

    The sign is the view, and sorting by magnitude alone destroys it. Being
    10 points per game too LOW on a player and 10 too HIGH are both model
    error, but only one of them cost anybody a pick, and they argue for
    opposite corrections to the engine. Mixed into one list the finds crowd
    out the misses at the top and the view stops answering either question.

        direction="miss"  board too optimistic — actual rate below projection
        direction="find"  board too pessimistic — actual rate above projection

    max_rank scopes to the part of the board that was draftable, which is the
    right frame for misses ("what did we get wrong about players we rated")
    and the wrong one for finds, since a find is usually someone the board
    buried. The caller chooses.
    """
    if card.empty:
        return card
    frame = card[card["games"] >= min_games]
    if max_rank is not None:
        frame = frame[frame["proj_rank"] <= max_rank]
    frame = frame.copy()

    delta = pd.to_numeric(frame["ppg_delta"], errors="coerce")
    if direction == "find":
        frame = frame[delta > 0]
        order = delta[delta > 0].sort_values(ascending=False, na_position="last")
    else:
        frame = frame[delta < 0]
        order = delta[delta < 0].sort_values(ascending=True, na_position="last")
    return frame.reindex(order.index)


def _position_ranks(card: pd.DataFrame, min_games: int = MIN_RATE_GAMES):
    """Within-position ranks for ESPN, our board, and the actual PPG finish.

    Shared by consensus_ranks and consensus_scorecard so the per-player column
    and the page's overall verdict can never end up computed on two different
    bases. Returns (mask, espn_rank, proj_rank, actual_rank); the three rank
    Series are indexed by the rows the mask selects.
    """
    espn = pd.to_numeric(card["espn_overall"], errors="coerce")
    ppg = pd.to_numeric(card["actual_ppg"], errors="coerce")
    proj = pd.to_numeric(card["proj_rank"], errors="coerce")
    ok = espn.notna() & ppg.notna() & (card["games"] >= min_games)
    pos = card.loc[ok, "pos"]
    return (
        ok,
        espn[ok].groupby(pos).rank(method="min"),
        proj[ok].groupby(pos).rank(method="min"),
        # Descending: more points per game is a better finish, i.e. a lower rank.
        ppg[ok].groupby(pos).rank(ascending=False, method="min"),
    )


def consensus_scorecard(card: pd.DataFrame, min_games: int = MIN_RATE_GAMES) -> dict:
    """The board against ESPN's, over every player both of them ranked.

    consensus_ranks answers "was this particular call right". This answers the
    question the engine actually turns on: across the board as a whole, was
    disagreeing with consensus worth anything? Mean absolute rank error for
    each side, the head-to-head record, and the same cut by position — because
    an overall tie is often a real edge at one position cancelling a real
    deficit at another, and those are different things to fix.

    Within position throughout, for the reason spelled out in consensus_ranks.
    The record is reported alongside the means because they can disagree: one
    enormous hit flatters a mean that a player-by-player count would not.
    """
    if card.empty or "espn_overall" not in card.columns:
        return {}
    ok, espn_rk, proj_rk, act_rk = _position_ranks(card, min_games)
    if not ok.any():
        return {}

    ours = (proj_rk - act_rk).abs()
    theirs = (espn_rk - act_rk).abs()
    edge = theirs - ours          # positive = our board landed closer

    pos = card.loc[ok, "pos"]
    by_pos = [{"pos": p, "n": int((pos == p).sum()),
               "ours": round(float(ours[pos == p].mean()), 2),
               "espn": round(float(theirs[pos == p].mean()), 2)}
              for p in POS_ORDER if (pos == p).any()]

    # The single best and worst disagreement, carried out with the
    # WITHIN-POSITION ranks they were scored on. The page used to pair this
    # edge with the two overall ranks, which reads as though a 46-place gap
    # on the published boards produced a 17-place edge — two different scales
    # in one sentence, and exactly the misreading the ESPN column warns about.
    def _call(i) -> dict:
        return {"player": card.at[i, "player"], "pos": card.at[i, "pos"],
                "espn_pos": int(espn_rk[i]), "our_pos": int(proj_rk[i]),
                "act_pos": int(act_rk[i]), "edge": int(edge[i])}

    return {
        "n": int(ok.sum()),
        "ours_mae": round(float(ours.mean()), 2),
        "espn_mae": round(float(theirs.mean()), 2),
        "mean_edge": round(float(edge.mean()), 2),
        "wins": int((edge > 0).sum()),
        "ties": int((edge == 0).sum()),
        "losses": int((edge < 0).sum()),
        "by_pos": by_pos,
        "best": _call(edge.idxmax()),
        "worst": _call(edge.idxmin()),
    }


def consensus_ranks(card: pd.DataFrame, min_games: int = MIN_RATE_GAMES) -> pd.DataFrame:
    """The edge on each player, PLUS the three ranks it was computed from.

    Columns: espn_pos, our_pos, act_pos, espn_edge — all within position.

    The three ranks are returned alongside the edge rather than left private
    because a page that prints the edge on its own cannot be checked, and when
    it is printed beside the OVERALL columns it is actively misread. RJ Harvey
    is the case that forced this: his row showed ESPN 129, our 102 and an
    actual finish of 161, from which any reader concludes ESPN was closer —
    and then a +10 claiming we were. Both are "true". The actual 161 is banked
    points over six games played, while the edge is per-game within RB, where
    ESPN had him RB37, we had RB27 and he is finishing RB24. Four numbers, four
    different bases, printed in one row. Showing the edge next to its own
    inputs makes the subtraction visible: |37-24| - |27-24| = 10.

    Positive edge = our board landed closer to where he actually finished than
    consensus did, so the disagreement paid. Negative = ESPN was closer and we
    were the ones who got him wrong.

    Within position, always, and never across the whole board. espn_overall is
    a draft-value ordering that prices in positional scarcity, while proj_rank
    is raw projected points — different kinds of number. Compared head-to-head
    across positions that gap alone hands every QB an enormous apparent edge,
    in whichever direction the season happened to break, because consensus
    parks quarterbacks dozens of places below where their raw points put them.
    That is two conventions disagreeing, not a read on a player. Ranking both
    sides inside a position cancels it out. (Measured across positions instead,
    this metric claims the board's ten best calls of 2026 were nine quarterbacks
    and a tight end, which is how you can tell it is an artifact.)

    The same convention gap is why a wide overall split can be a narrow real
    one: ESPN had A.J. Brown 25th and we had him 53rd, which looks like a
    28-place disagreement and is in fact WR12 against WR14. Two boards that
    agreed he was a back-end WR1.

    Graded on points per game rather than banked points, matching the rest of
    the page: a torn ACL is not evidence that either ranking misread anybody.

    NA for players ESPN never ranked or who have not played enough — there is
    no edge to measure against a consensus that never listed them.
    """
    cols = ["espn_pos", "our_pos", "act_pos", "espn_edge"]
    out = pd.DataFrame(pd.NA, index=card.index, columns=cols, dtype="object")
    if card.empty or "espn_overall" not in card.columns:
        return out

    ok, espn_rk, proj_rk, act_rk = _position_ranks(card, min_games)
    if not ok.any():
        return out

    out.loc[ok, "espn_pos"] = espn_rk
    out.loc[ok, "our_pos"] = proj_rk
    out.loc[ok, "act_pos"] = act_rk
    out.loc[ok, "espn_edge"] = ((espn_rk - act_rk).abs() - (proj_rk - act_rk).abs())
    return out


def edge_outliers(card: pd.DataFrame, direction: str = "win",
                  max_rank: int | None = None) -> pd.DataFrame:
    """The calls where disagreeing with ESPN paid, or cost — one side at a time.

    rate_outliers measures the board against ITS OWN projection. That is a
    calibration check and it says nothing about whether anybody else saw the
    player coming, which is why it must never be read as a list of finds:
    being too low on a back ESPN had thirty places higher is our error and
    their find. This ranks the board against ESPN's instead, so every row is
    a player we genuinely called better — or worse — than consensus did.

        direction="win"   our board landed closer to his finish than ESPN's
        direction="loss"  ESPN landed closer, and disagreeing cost us

    Reads the espn_edge column the caller attached from consensus_ranks rather
    than recomputing it. The edge is a within-position rank and has to be
    measured on the whole board; recomputing it on an already-filtered frame
    would re-rank a single-position view against itself and quietly change
    every number on screen.

    Players ESPN never ranked fall out on both sides, since there is no
    disagreement to score against a board that never listed him. Those are
    the only players the board can claim to have found alone, and they are
    called out separately on the page.
    """
    if card.empty or "espn_edge" not in card.columns:
        return card.iloc[0:0]
    frame = card if max_rank is None else card[card["proj_rank"] <= max_rank]
    edge = pd.to_numeric(frame["espn_edge"], errors="coerce")
    keep = edge > 0 if direction == "win" else edge < 0
    order = edge[keep].sort_values(ascending=(direction != "win"))
    return frame[keep].reindex(order.index)


def miss_sources(card: pd.DataFrame, top_n: int = NOTABLE_RANK) -> dict:
    """Split the board's shortfall into the part it could have known and the part it couldn't.

    An exact decomposition, not an approximation. For each player, points the
    board expected by now are pred_ppg x his team's games played, and

        expected - actual = pred_ppg x games_missed        <- availability
                          + (pred_ppg - actual_ppg) x games  <- rate

    which is an identity. The first term is a player being unavailable, which
    a projection engine has almost no claim to forecast. The second is the
    engine being wrong about a player who was there to be measured, and is the
    only term that should drive changes to the model.

    Positive values mean points LOST. The rate term can come out negative,
    which means the surviving players collectively outscored their projections.
    """
    if card.empty:
        return {}
    f = card[card["proj_rank"] <= top_n].copy()
    f = f[f["team_games"].notna()]
    if f.empty:
        return {}

    pred = pd.to_numeric(f["pred_ppg"], errors="coerce")
    act = pd.to_numeric(f["actual_ppg"], errors="coerce")
    games = pd.to_numeric(f["games"], errors="coerce")

    # games is 0 for a player who never suited up, so the rate term correctly
    # contributes nothing for him and availability absorbs his whole shortfall.
    avail = float((pred * pd.to_numeric(f["missed"], errors="coerce")).sum())
    rate = float(((pred - act).fillna(0) * games).sum())
    short = avail + rate

    return {
        "n": int(len(f)),
        "top_n": top_n,
        "avail_pts": round(avail, 0),
        "rate_pts": round(rate, 0),
        "shortfall": round(short, 0),
        "avail_share": round(avail / short, 3) if short > 0 else None,
        "full_attendance": int((f["missed"] == 0).sum()),
        "missed_any": int((f["missed"] > 0).sum()),
        "missed_3plus": int((f["missed"] >= 3).sum()),
    }


# Projected-rank bands, roughly "which round did the board say this was".
BIAS_TIERS = ((1, 24, "Rd 1-2"), (25, 48, "Rd 3-4"), (49, 72, "Rd 5-6"),
              (73, 100, "Rd 7-9"), (101, 150, "Rd 10-13"), (151, 10 ** 6, "Rd 14+"))

POS_ORDER = ("QB", "RB", "WR", "TE")

# A median over one or two players is not a bias, it is that player. Cells
# thinner than this are reported as empty rather than as a number, because a
# grid like this invites exactly the kind of reading where a lone +3.7 looks
# like a finding.
MIN_CELL = 3


def bias_grid(card: pd.DataFrame, min_games: int = MIN_RATE_GAMES) -> pd.DataFrame:
    """Median PPG error by position and projected round, tidy form.

    One global bias number is close to useless here because the error is not
    one number: QB rate projection comes out near-unbiased while RB runs
    systematically optimistic, and the worst band is not the top of the board
    but the middle rounds. Those are different fixes to different parts of the
    engine, and they only become visible when the error is cut both ways at
    once.

    Negative median = the board was OPTIMISTIC for that cell (players scored
    less per game than projected).
    """
    if card.empty:
        return pd.DataFrame(columns=["tier", "pos", "n", "median_ppg_delta"])

    f = card[(card["games"] >= min_games) & (card["pos"].isin(POS_ORDER))].copy()
    f["ppg_delta"] = pd.to_numeric(f["ppg_delta"], errors="coerce")

    rows = []
    for lo, hi, label in BIAS_TIERS:
        band = f[(f["proj_rank"] >= lo) & (f["proj_rank"] <= hi)]
        for pos in POS_ORDER:
            cell = band[band["pos"] == pos]
            rows.append({
                "tier": label, "pos": pos, "n": int(len(cell)),
                "median_ppg_delta": (round(float(cell["ppg_delta"].median()), 2)
                                     if len(cell) >= MIN_CELL else None),
            })
    return pd.DataFrame(rows)


TIER_ORDER = tuple(t[2] for t in BIAS_TIERS)


def bias_findings(grid: pd.DataFrame) -> dict:
    """What the bias grid actually says, derived rather than narrated.

    The caption under the grid used to be a hand-written reading of it, and a
    hand-written reading goes stale silently while the numbers under it move.
    By week 13 of 2026 it was still asserting that QB rate was near-unbiased
    when QB had become the most biased row on the board by some distance — and
    it hung a recommendation about which projections to flatten off that. So
    every claim the page makes about this grid is computed here instead.

    Returns, over cells that cleared MIN_CELL:
        most_biased     position with the largest mean |median error|
        pos_bias        {position: mean |median error|}
        optimistic      positions negative in EVERY populated cell, i.e.
                        systematically over-projected rather than just noisy
        worst_tier      round band with the largest mean |median error|
        best_tier       the smallest
    """
    if grid.empty:
        return {}
    g = grid.dropna(subset=["median_ppg_delta"]).copy()
    if g.empty:
        return {}
    g["median_ppg_delta"] = pd.to_numeric(g["median_ppg_delta"], errors="coerce")
    g["abs"] = g["median_ppg_delta"].abs()

    pos_bias = g.groupby("pos")["abs"].mean().round(2)
    tier_bias = g.groupby("tier")["abs"].mean().round(2)
    # Every populated cell negative. A position with one positive cell is
    # noisy, not systematically optimistic, and the distinction is the whole
    # difference between "flatten this curve" and "leave it alone".
    optimistic = [p for p, sub in g.groupby("pos")
                  if len(sub) >= 2 and (sub["median_ppg_delta"] < 0).all()]

    return {
        "most_biased": str(pos_bias.idxmax()),
        "pos_bias": {str(k): float(v) for k, v in pos_bias.items()},
        "optimistic": [p for p in POS_ORDER if p in optimistic],
        "worst_tier": str(tier_bias.idxmax()),
        "best_tier": str(tier_bias.idxmin()),
    }


def accuracy_summary(card: pd.DataFrame, min_games: int = MIN_RATE_GAMES) -> dict:
    """Headline accuracy of the frozen board, in-season to date.

    Reported on two populations on purpose:

      * rank/points figures over every graded player, which includes the men
        who got hurt — that is the board's real-world result.
      * the PPG correlation over players with at least `min_games`, which is
        the board's forecasting result with availability held out.

    A board graded a third of the way through a season is not yet a verdict,
    and a projection of a 17-game total is not comparable to 11 games of
    production, so the points-level figures here are deliberately limited to
    correlations and hit rates rather than MAE against a full-season total.
    """
    if card.empty:
        return {}

    played = card[card["games"] >= min_games]
    top24 = card.nsmallest(24, "proj_rank")

    def _rho(frame: pd.DataFrame, a: str, b: str) -> float | None:
        if len(frame) < 3:
            return None
        x = pd.to_numeric(frame[a], errors="coerce")
        y = pd.to_numeric(frame[b], errors="coerce")
        ok = x.notna() & y.notna()
        if ok.sum() < 3:
            return None
        return round(float(x[ok].rank().corr(y[ok].rank(), method="pearson")), 3)

    return {
        "n": int(len(card)),
        "n_played": int(len(played)),
        "min_games": min_games,
        # Ordering of the board as published, against the finish it produced.
        "rho_total": _rho(card, "predicted_pts", "actual_pts"),
        # Ordering with availability held out — the forecasting question.
        "rho_ppg": _rho(played, "pred_ppg", "actual_ppg"),
        # Of the 24 players the board put in its first two rounds, how many are
        # actually returning top-24 production.
        "top24_hit": round(float((top24["actual_rank"] <= 24).mean()), 3),
        "missing": int((~card["played"]).sum()),
        "noted": int((card["note"] != "").sum()),
        "unexplained": int(len(needs_note(card))),
    }
