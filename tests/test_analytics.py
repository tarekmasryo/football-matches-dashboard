import pandas as pd
import pytest

from football_dashboard.analytics import (
    add_team_perspective,
    compute_standings,
    count_head_to_head_results,
    head_to_head_matrix,
    missing_required_columns,
    team_form,
)


def sample_matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "competition_name": "League A",
                "matchday": 1,
                "date_utc": pd.Timestamp("2024-08-01", tz="UTC"),
                "home_team": "Team A",
                "away_team": "Team B",
                "fulltime_home": 2,
                "fulltime_away": 1,
                "home_points": 3,
                "away_points": 0,
                "match_outcome": "HOME_WIN",
            },
            {
                "competition_name": "League A",
                "matchday": 2,
                "date_utc": pd.Timestamp("2024-08-08", tz="UTC"),
                "home_team": "Team B",
                "away_team": "Team A",
                "fulltime_home": 1,
                "fulltime_away": 1,
                "home_points": 1,
                "away_points": 1,
                "match_outcome": "DRAW",
            },
            {
                "competition_name": "League B",
                "matchday": 1,
                "date_utc": pd.Timestamp("2024-08-03", tz="UTC"),
                "home_team": "Team C",
                "away_team": "Team D",
                "fulltime_home": 0,
                "fulltime_away": 3,
                "home_points": 0,
                "away_points": 3,
                "match_outcome": "AWAY_WIN",
            },
        ]
    )


def test_missing_required_columns_reports_actual_schema_gap() -> None:
    df = sample_matches().drop(columns=["home_points"])

    assert missing_required_columns(df) == ["home_points"]


def test_add_team_perspective_doubles_rows_and_assigns_results() -> None:
    df = sample_matches()
    out = add_team_perspective(df)

    assert len(out) == 6
    assert {"team", "opponent", "gf", "ga", "points", "result", "venue"}.issubset(out.columns)
    assert (
        out.loc[(out["team"] == "Team A") & (out["opponent"] == "Team B"), "result"].iloc[0] == "W"
    )


def test_add_team_perspective_fails_fast_for_missing_columns() -> None:
    df = sample_matches().drop(columns=["away_points"])

    with pytest.raises(ValueError, match="away_points"):
        add_team_perspective(df)


def test_compute_standings_points_goal_difference_and_rank() -> None:
    table = compute_standings(sample_matches())

    team_a = table[(table["competition_name"] == "League A") & (table["team"] == "Team A")].iloc[0]
    team_b = table[(table["competition_name"] == "League A") & (table["team"] == "Team B")].iloc[0]

    assert team_a["PTS"] == 4
    assert team_a["GD"] == 1
    assert team_a["Rank"] == 1
    assert team_b["PTS"] == 1
    assert team_b["Rank"] == 2


def test_compute_standings_leaves_out_knockout_rounds() -> None:
    df = sample_matches()
    df["stage"] = ["LEAGUE_STAGE", "LAST_16", "LEAGUE_STAGE"]

    table = compute_standings(df)

    team_a = table[(table["competition_name"] == "League A") & (table["team"] == "Team A")].iloc[0]
    assert team_a["MP"] == 1
    assert team_a["PTS"] == 3
    assert compute_standings(df[df["stage"] == "LAST_16"]).empty


def test_team_form_returns_latest_matches_only() -> None:
    form = team_form(sample_matches(), "Team A", n=1)

    assert len(form) == 1
    assert form.iloc[0]["opponent"] == "Team B"
    assert form.iloc[0]["result"] == "D"


def test_count_head_to_head_results() -> None:
    result = count_head_to_head_results(sample_matches(), "Team A", "Team B")

    assert result == {
        "team_a_wins": 1,
        "draws": 1,
        "team_b_wins": 0,
        "team_a_goals": 3,
        "team_b_goals": 2,
    }


def test_head_to_head_matrix_counts_direct_wins() -> None:
    matrix = head_to_head_matrix(sample_matches())

    assert matrix.loc["Team A", "Team B"] == 1
    assert matrix.loc["Team D", "Team C"] == 1
