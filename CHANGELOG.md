# Changelog

## 2026-04-29

- Switched the dashboard to local-first data loading using the bundled canonical CSV.
- Kept `DATA_PATH` and `DATA_URL` overrides for local and cloud deployments.
- Added the dataset CSV under `data/raw/` to avoid fragile remote-loading failures.
- Updated README with clearer setup, features, layout, deployment notes, and screenshots.
- Updated case study to reflect the current dashboard design and data-loading decision.
- Allowed the canonical CSV through `.gitignore` while keeping extra local data ignored.
- Replaced deprecated pandas Styler usage with the current `.map()` API.
