# Case Study — Football Matches 2024/2025 Dashboard

## Problem

Football result datasets are useful, but static tables make it hard to answer practical questions quickly. Analysts and fans often need to switch between leagues, teams, time windows, standings, and head-to-head records.

This dashboard turns the 2024/2025 match dataset into an interactive tool for fast football exploration.

## Goals

- Provide a clean overview of matches, goals, and competition-level trends.
- Calculate standings consistently from match results.
- Let users inspect team form, attacking rate, and defensive rate.
- Support direct head-to-head comparisons between clubs.
- Make match-level browsing and CSV export simple.

## Approach

- **Streamlit** for a fast, deployable dashboard interface.
- **Plotly** for interactive charts and exploration.
- **Ag-Grid** for a richer table experience, with a Streamlit fallback.
- **Local-first data loading** so the app works reliably without depending on a remote CSV request.
- **Schema guardrails** to stop early when uploaded or remote data does not match the expected football matches schema.
- **Reusable analytics layer** for tested standings, form, and head-to-head calculations.

## Key Product Decisions

### 1. Local-first dataset

The repository includes the canonical lightweight CSV under:

```text
data/raw/football_matches_2024_2025.csv
```

This avoids fragile deployments caused by broken or renamed remote raw URLs.

### 2. Optional overrides

Users can still override the source using:

```text
DATA_PATH
DATA_URL
```

This keeps the dashboard reusable without making the default experience fragile.

### 3. Standings logic

Standings are computed from match-level rows and ranked by:

```text
Points → Goal Difference → Goals For
```

This keeps the table transparent and easy to inspect.

### 4. Defensive UX

The app handles wrong uploads, failed data sources, missing Ag-Grid support, and empty filter states with clear user-facing messages.

## Results

The dashboard supports:

- League, stage, status, team, and date filtering
- KPI summary for matches, goals, and average goals
- Competition-level goal charts
- Auto-generated standings
- Team recent-form review
- Attack and defense rate comparisons
- Head-to-head match summaries
- Interactive match browsing and CSV export

## Production Notes

This is not a full production sports analytics platform. It is a polished portfolio-grade dashboard showing how a static dataset can become a decision-friendly interactive product.

A production version would add automated data refresh, stronger validation, monitoring, hosted storage, and user access controls.

## Next Steps

- Add rolling team form metrics over the last N matches.
- Add downloadable chart snapshots.
- Add validation summaries for missing values, duplicates, and schema drift.
- Add rolling team form metrics over configurable match windows.
