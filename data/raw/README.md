# Local dataset

This folder contains the canonical lightweight CSV used by the dashboard:

- `football_matches_2024_2025.csv`

The app loads this local file first so the dashboard works reliably on GitHub/Streamlit Cloud without depending on a remote CSV request.

You can still override the data source with Streamlit secrets or environment variables:

- `DATA_PATH` for a local CSV path
- `DATA_URL` for a remote CSV URL
