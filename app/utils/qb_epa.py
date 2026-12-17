"""EPA per game for the Player Stats charts: QBs (against their defense) and RBs.

For QBs, both sides come out of weekly.csv, so they share one unit — expected points:

  * QB side: the starter's passing_epa + rushing_epa in the games he started.
  * Defense side: passing_epa + rushing_epa produced by every opposing player
    against his team in those same games (receiving_epa is left out, because it
    re-counts the same pass plays already in passing_epa).

Net = QB EPA − EPA allowed. It answers "did this QB out-produce what his
defense handed back?", per game, so a QB who missed weeks isn't charged or
credited for games he didn't play.

A "start" is the team-game in which a QB had the most dropbacks (attempts +
sacks) on his team. That keeps a backup's mop-up series from being billed the
whole game's defense, and drops the starter's few relief snaps in exchange.
"""
from __future__ import annotations

import pandas as pd


def _play_epa(df: pd.DataFrame) -> pd.Series:
    return df["passing_epa"].fillna(0) + df["rushing_epa"].fillna(0)


def qb_epa_vs_defense(weekly: pd.DataFrame, season: int,
                      season_type: str = "REG") -> pd.DataFrame:
    """One row per (QB, team) with per-game QB EPA, defense EPA allowed and net."""
    w = weekly[(weekly["season"] == season) & (weekly["season_type"] == season_type)].copy()
    if w.empty:
        return pd.DataFrame()
    w["epa"] = _play_epa(w)

    # EPA each defense allowed, per game: everything the opponent's players produced.
    allowed = (w.groupby(["week", "opponent_team"], as_index=False)["epa"].sum()
                 .rename(columns={"opponent_team": "team", "epa": "def_epa_allowed"}))

    # Season-long defensive rank (1 = fewest EPA allowed per game), over all games.
    def_season = allowed.groupby("team")["def_epa_allowed"].mean()
    def_rank = def_season.rank(method="min").astype(int).rename("def_rank")

    # Starters: the QB with the most dropbacks for his team that week.
    qb = w[w["position"] == "QB"].copy()
    qb["dropbacks"] = qb["attempts"].fillna(0) + qb["sacks"].fillna(0)
    qb = qb[qb["dropbacks"] > 0]
    qb = (qb.sort_values("dropbacks", ascending=False)
            .drop_duplicates(["week", "recent_team"])
            .rename(columns={"recent_team": "team"}))
    qb = qb.merge(allowed, on=["week", "team"], how="left")

    out = (qb.groupby(["player_id", "player_display_name", "team"], as_index=False)
             .agg(starts=("week", "count"),
                  dropbacks=("dropbacks", "sum"),
                  qb_epa=("epa", "sum"),
                  def_epa_allowed=("def_epa_allowed", "sum")))
    out["qb_epa_pg"] = out["qb_epa"] / out["starts"]
    out["qb_epa_per_db"] = out["qb_epa"] / out["dropbacks"]
    out["def_epa_pg"] = out["def_epa_allowed"] / out["starts"]
    out["net_pg"] = out["qb_epa_pg"] - out["def_epa_pg"]
    out = out.merge(def_rank, left_on="team", right_index=True, how="left")
    return out


def rb_epa(weekly: pd.DataFrame, season: int, season_type: str = "REG") -> pd.DataFrame:
    """One row per (RB, team) with rushing, receiving and total EPA per game.

    A game counts if the back had at least one carry or target in it, so a
    healthy scratch or a special-teams-only week doesn't dilute his per-game
    number. Rushing EPA is usually negative league-wide (an average run loses
    expected points); receiving is where most backs make it back, which is why
    the two are kept apart.
    """
    w = weekly[(weekly["season"] == season) & (weekly["season_type"] == season_type)
               & (weekly["position"] == "RB")].copy()
    if w.empty:
        return pd.DataFrame()
    w["carries"] = w["carries"].fillna(0)
    w["targets"] = w["targets"].fillna(0)
    w = w[(w["carries"] + w["targets"]) > 0]
    w["rush_epa"] = w["rushing_epa"].fillna(0)
    w["rec_epa"] = w["receiving_epa"].fillna(0)

    out = (w.rename(columns={"recent_team": "team"})
             .groupby(["player_id", "player_display_name", "team"], as_index=False)
             .agg(games=("week", "count"), carries=("carries", "sum"),
                  targets=("targets", "sum"), rush_epa=("rush_epa", "sum"),
                  rec_epa=("rec_epa", "sum")))
    out["epa"] = out["rush_epa"] + out["rec_epa"]
    out["rush_epa_pg"] = out["rush_epa"] / out["games"]
    out["rec_epa_pg"] = out["rec_epa"] / out["games"]
    out["epa_pg"] = out["epa"] / out["games"]
    out["epa_per_touch"] = out["epa"] / (out["carries"] + out["targets"])
    return out
