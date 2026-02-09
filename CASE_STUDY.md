# Case Study — Football Matches 2024/2025 Dashboard

## Problem
Exploring match results across multiple competitions gets messy fast: different leagues, matchdays, stages, and a lot of rows. The goal was a single interactive dashboard that answers practical questions quickly:
- What are the goal trends this season?
- How do teams rank (PTS / GD / GF) under consistent rules?
- How do two clubs compare head-to-head?
- Can I filter to a league, stage, or time window and still keep the experience fast?

## Approach
- **Streamlit UI** for fast iteration and a clean browsing experience.
- **Plotly** for interactive charts (hover, zoom, selection).
- **Ag-Grid** for a responsive, filterable matches table.
- **Caching** for dataset reads to keep the app snappy on repeated interactions.

## Key Decisions
- **Portable data loading**: default remote CSV with optional overrides via `DATA_URL` or `DATA_PATH`.
- **Schema guardrails**: a small required-column check to fail fast on wrong uploads.
- **Resilience**: dataset fetch uses retries and timeouts; Ag-Grid has a graceful fallback if unavailable.
- **Standings logic**: computed consistently using Points → Goal Difference → Goals For.

## Results
- A decision-friendly dashboard that supports:
  - League/team/stage/date filtering
  - Auto standings
  - Team explorer (recent form + basic rankings)
  - Head-to-head comparisons
  - Match browsing at scale via an interactive table

## Next Steps
- Add per-team form widgets (rolling xG proxy via goals, last N matches).
- Add export buttons for filtered views (CSV snapshots) into `artifacts/`.
- Add lightweight data validation summary (missingness + duplicate checks).
