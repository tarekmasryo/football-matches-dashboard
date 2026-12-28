"""Analytics utilities for the Football Matches dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "competition_name",
    "matchday",
    "date_utc",
    "home_team",
    "away_team",
    "fulltime_home",
    "fulltime_away",
    "home_points",
    "away_points",
    "match_outcome",
)

TEAM_PERSPECTIVE_COLUMNS: tuple[str, ...] = (
    "competition_name",
    "matchday",
    "date_utc",
    "home_team",
    "away_team",
    "fulltime_home",
    "fulltime_away",
    "match_outcome",
    "home_points",
    "away_points",
)


KNOCKOUT_STAGES: tuple[str, ...] = (
    "PLAYOFFS",
    "LAST_16",
    "QUARTER_FINALS",
    "SEMI_FINALS",
    "FINAL",
)


def missing_required_columns(df: pd.DataFrame) -> list[str]:
    """Return required football match schema columns missing from a DataFrame."""
    return [column for column in REQUIRED_COLUMNS if column not in df.columns]


def add_team_perspective(df: pd.DataFrame) -> pd.DataFrame:
    """Convert match-level rows into one row per team per match."""
    missing = [column for column in TEAM_PERSPECTIVE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for team perspective: {', '.join(missing)}")

    home = df[list(TEAM_PERSPECTIVE_COLUMNS)].copy()
    home.rename(
        columns={
            "home_team": "team",
            "away_team": "opponent",
            "fulltime_home": "gf",
            "fulltime_away": "ga",
            "home_points": "points",
        },
        inplace=True,
    )
    home["venue"] = "Home"
    for column in ["gf", "ga", "points"]:
        home[column] = pd.to_numeric(home[column], errors="coerce").fillna(0)
    home["result"] = np.where(
        home["gf"] > home["ga"], "W", np.where(home["gf"] < home["ga"], "L", "D")
    )

    away = home.copy()
    away[["team", "opponent", "gf", "ga", "points"]] = df[
        ["away_team", "home_team", "fulltime_away", "fulltime_home", "away_points"]
    ].to_numpy()
    for column in ["gf", "ga", "points"]:
        away[column] = pd.to_numeric(away[column], errors="coerce").fillna(0)
    away["venue"] = "Away"
    away["result"] = np.where(
        away["gf"] > away["ga"], "W", np.where(away["gf"] < away["ga"], "L", "D")
    )

    long_df = pd.concat([home, away], ignore_index=True)
    long_df["gd"] = long_df["gf"] - long_df["ga"]
    return long_df


def compute_standings(df: pd.DataFrame) -> pd.DataFrame:
    """Compute league standings ranked by points, goal difference, then goals for.

    Knockout rounds do not award table points, so they are left out.
    """
    if "stage" in df.columns:
        df = df[~df["stage"].isin(KNOCKOUT_STAGES)]
    long_df = add_team_perspective(df)
    standings = long_df.groupby(["competition_name", "team"], as_index=False).agg(
        MP=("team", "count"),
        W=("result", lambda values: (values == "W").sum()),
        D=("result", lambda values: (values == "D").sum()),
        L=("result", lambda values: (values == "L").sum()),
        GF=("gf", "sum"),
        GA=("ga", "sum"),
        GD=("gd", "sum"),
        PTS=("points", "sum"),
    )
    for column in ["MP", "W", "D", "L", "GF", "GA", "GD", "PTS"]:
        standings[column] = pd.to_numeric(standings[column], errors="coerce").fillna(0)
    standings = standings.sort_values(
        ["competition_name", "PTS", "GD", "GF"], ascending=[True, False, False, False]
    )
    standings["Rank"] = standings.groupby("competition_name").cumcount() + 1
    return standings[
        ["competition_name", "Rank", "team", "MP", "W", "D", "L", "GF", "GA", "GD", "PTS"]
    ]


def team_form(df: pd.DataFrame, team: str, n: int = 5) -> pd.DataFrame:
    """Return the latest n matches from one team's perspective."""
    long_df = add_team_perspective(df)
    team_rows = long_df[long_df["team"] == team].sort_values("date_utc")
    return team_rows.tail(n)[["date_utc", "opponent", "venue", "gf", "ga", "result", "points"]]


def head_to_head_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build a matrix of team wins against opponents."""
    long_df = add_team_perspective(df)
    wins = long_df.copy()
    wins["win"] = (wins["result"] == "W").astype(int)
    return wins.pivot_table(
        index="team", columns="opponent", values="win", aggfunc="sum", fill_value=0
    )


def filter_head_to_head_matches(df: pd.DataFrame, team_a: str, team_b: str) -> pd.DataFrame:
    """Return direct matches between two teams."""
    return df[
        ((df["home_team"] == team_a) & (df["away_team"] == team_b))
        | ((df["home_team"] == team_b) & (df["away_team"] == team_a))
    ].copy()


def count_head_to_head_results(df: pd.DataFrame, team_a: str, team_b: str) -> dict[str, Any]:
    """Count wins, draws, and goals for a direct team comparison."""
    h2h = filter_head_to_head_matches(df, team_a, team_b)
    if h2h.empty:
        return {
            "team_a_wins": 0,
            "draws": 0,
            "team_b_wins": 0,
            "team_a_goals": 0,
            "team_b_goals": 0,
        }

    a_home = h2h["home_team"] == team_a
    a_away = h2h["away_team"] == team_a

    team_a_wins = int(
        ((a_home) & (h2h["fulltime_home"] > h2h["fulltime_away"])).sum()
        + ((a_away) & (h2h["fulltime_away"] > h2h["fulltime_home"])).sum()
    )
    team_b_wins = int(
        ((a_home) & (h2h["fulltime_home"] < h2h["fulltime_away"])).sum()
        + ((a_away) & (h2h["fulltime_away"] < h2h["fulltime_home"])).sum()
    )
    draws = int((h2h["fulltime_home"] == h2h["fulltime_away"]).sum())
    team_a_goals = int(((a_home) * h2h["fulltime_home"] + (a_away) * h2h["fulltime_away"]).sum())
    team_b_goals = int(((a_home) * h2h["fulltime_away"] + (a_away) * h2h["fulltime_home"]).sum())

    return {
        "team_a_wins": team_a_wins,
        "draws": draws,
        "team_b_wins": team_b_wins,
        "team_a_goals": team_a_goals,
        "team_b_goals": team_b_goals,
    }
