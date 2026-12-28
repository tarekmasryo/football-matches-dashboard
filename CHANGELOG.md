# Changelog

## 2026-12-28

- Retook the overview, team explorer, and walkthrough images with the corrected Champions League scores.
- Pointed dataset links to the current repository name and removed a link that was not publicly available.
- Updated pytest to 9.0.3 to pick up a security fix.

## 2026-05-04

- Extracted core football analytics into a reusable `football_dashboard.analytics` package.
- Added schema validation for all columns required by standings and team-level calculations.
- Added pytest coverage for standings, team perspective, form, schema gaps, and head-to-head logic.
- Updated CI to run compile checks and unit tests across Python 3.11 and 3.12.
- Switched the README preview to the static overview image and compressed the animated walkthrough asset.

## 2026-04-29

- Switched the dashboard to local-first data loading using the bundled canonical CSV.
- Kept `DATA_PATH` and `DATA_URL` overrides for local and cloud deployments.
- Added the dataset CSV under `data/raw/` to avoid fragile remote-loading failures.
- Updated README with clearer setup, features, layout, deployment notes, and screenshots.
- Updated case study to reflect the current dashboard design and data-loading decision.
- Allowed the canonical CSV through `.gitignore` while keeping extra local data ignored.
- Replaced deprecated pandas Styler usage with the current `.map()` API.
