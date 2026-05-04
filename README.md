# ⚽ Football Matches 2024/2025 — Interactive Dashboard

[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.11--3.12-blue)](#)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC)](#quality-checks)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

A clean Streamlit dashboard for exploring **2024/2025 football match results** across major European competitions.

The dashboard turns a static football results dataset into an interactive analysis tool for match trends, standings, team form, head-to-head comparisons, and filtered match exploration.

---

## 📊 Preview

![Dashboard overview](assets/overview.png)

A compressed animated walkthrough is included at `assets/football_dashboard.gif`.

---

## 📌 What this dashboard answers

- 🏟️ Which competitions and teams are driving the most goals?
- ⚽ How do scoring patterns change by league, matchday, and date?
- 🏆 What do standings look like using consistent points logic?
- 🧭 How has a selected team performed in recent matches?
- 🤝 How do two clubs compare head-to-head?
- 📋 Can match-level records be filtered, inspected, and exported quickly?

---

## ✅ Key Features

- 📥 **Local-first data loading** with optional `DATA_PATH` / `DATA_URL` overrides
- 🛡️ **Schema validation** for required football match columns before rendering
- 🔎 **Global filters** for league, stage, status, team, and date range
- 📊 **KPI overview** for matches, goals, and average goals per match
- 🏆 **Auto-generated standings** ranked by Points → Goal Difference → Goals For
- 🧭 **Team Explorer** with recent form, attacking rate, and defensive rate
- 🤝 **Head-to-Head comparison** for any two teams in the filtered data
- 📋 **Interactive matches table** with Ag-Grid and Streamlit fallback
- ⬇️ **CSV export** for standings and filtered match views
- ✅ **Core analytics tests** for standings, team perspective, form, schema, and head-to-head logic

---

## 🧱 Repository Structure

```text
football-matches-dashboard/
├── app.py
├── football_dashboard/
│   ├── __init__.py
│   └── analytics.py
├── tests/
│   └── test_analytics.py
├── data/
│   └── raw/
│       ├── README.md
│       └── football_matches_2024_2025.csv
├── assets/
│   ├── overview.png
│   ├── standings.png
│   ├── team_explorer.png
│   ├── head_to_head.png
│   ├── matches.png
│   └── football_dashboard.gif
├── artifacts/
│   └── README.md
├── .github/
│   └── workflows/
│       └── safe-ci.yml
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── README.md
├── CASE_STUDY.md
├── CHANGELOG.md
├── LICENSE
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

---

## 📊 Dashboard Sections

### Overview
![Overview](assets/overview.png)

### Standings
![Standings](assets/standings.png)

### Team Explorer
![Team Explorer](assets/team_explorer.png)

### Head-to-Head
![Head-to-Head](assets/head_to_head.png)

### Matches Table
![Matches](assets/matches.png)

---

## ⚙️ Data Configuration

The dashboard loads the bundled CSV first:

```text
data/raw/football_matches_2024_2025.csv
```

You can override the data source through Streamlit secrets or environment variables:

```toml
# .streamlit/secrets.toml
DATA_PATH = "data/raw/football_matches_2024_2025.csv"

# Optional remote override
# DATA_URL = "https://raw.githubusercontent.com/tarekmasryo/football-matches-dataset/main/data/football_matches_2024_2025.csv"
```

You can also upload a compatible CSV directly from the sidebar.

### Required CSV columns

```text
competition_name, matchday, date_utc, home_team, away_team,
fulltime_home, fulltime_away, home_points, away_points, match_outcome
```

Optional columns such as `stage`, `status`, and `total_goals` enable additional filters and charts when present.

---

## 🚀 Run Locally

Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/tarekmasryo/football-matches-dashboard.git
cd football-matches-dashboard

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## ✅ Quality Checks

Run the same checks used by CI:

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff format . --check
ruff check .
python -m compileall app.py football_dashboard tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

The tests cover the reusable analytics layer instead of launching the Streamlit UI.

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repository to GitHub.
2. Create a new Streamlit Cloud app from the repo.
3. Set the entry point to:

```text
app.py
```

No secret is required for the default bundled dataset. Use `DATA_PATH` or `DATA_URL` only if you want to override the bundled CSV.

---

## 🧾 Case Study

Read the project write-up in [`CASE_STUDY.md`](CASE_STUDY.md).

---

## 🔗 Related Repositories

- 📂 [Football Matches Dataset](https://github.com/tarekmasryo/football-matches-dataset)
- 🔍 [Football Matches EDA](https://github.com/tarekmasryo/football-matches-eda)

---

## 📄 License

Code: Apache-2.0. See [`LICENSE`](LICENSE).

Data: see the companion dataset repository for source details and dataset licensing notes.
