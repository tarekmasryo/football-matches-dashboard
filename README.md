# ⚽ Football Matches 2024/2025 — Interactive Dashboard

[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](#)
[![Dashboard](https://img.shields.io/badge/Project-Decision%20Dashboard-success)](#)
[![Made by Tarek Masryo](https://img.shields.io/badge/Made%20by-Tarek%20Masryo-blue)](https://github.com/tarekmasryo)

A clean Streamlit dashboard for exploring **2024/2025 football match results** across major European competitions.

The goal is simple: turn a static football results dataset into an interactive analysis tool for match trends, standings, team form, head-to-head comparisons, and filtered match exploration.

---

## 🎥 Live Preview

![Dashboard GIF](assets/football_dashboard.gif)

---

## 📌 What this dashboard answers

- 🏟️ Which competitions and teams are driving the most goals?
- ⚽ How do scoring patterns change by league, matchday, and date?
- 🏆 What do the standings look like using consistent points logic?
- 🧭 How does a selected team perform in recent matches?
- 🤝 How do two clubs compare head-to-head?
- 📋 Can we quickly filter, inspect, and export match-level records?

---

## ✅ Key Features

- 📥 **Reliable local-first data loading** with optional `DATA_PATH` / `DATA_URL` overrides
- 🔎 **Global filters** for league, stage, status, team, and date range
- 📊 **KPI overview** for matches, goals, and average goals per match
- 🏆 **Auto-generated standings** ranked by Points → Goal Difference → Goals For
- 🧭 **Team Explorer** with recent form, attacking rate, and defensive rate
- 🤝 **Head-to-Head comparison** for any two teams in the filtered data
- 📋 **Interactive matches table** with Ag-Grid and Streamlit fallback
- ⬇️ **CSV export** for standings and filtered match views
- 🛡️ **Schema guardrails** to fail fast on wrong uploads or malformed data

---

## 📊 Dashboard Preview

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

## 📁 Repository Layout

```text
.
├── app.py
├── README.md
├── CASE_STUDY.md
├── CHANGELOG.md
├── LICENSE
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .github/
│   └── workflows/
│       └── safe-ci.yml
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── data/
│   └── raw/
│       ├── README.md
│       └── football_matches_2024_2025.csv
├── artifacts/
│   └── README.md
└── assets/
    ├── football_dashboard.gif
    ├── overview.png
    ├── standings.png
    ├── team_explorer.png
    ├── head_to_head.png
    └── matches.png
```

---

## ⚙️ Data Configuration

The dashboard loads the bundled CSV first:

```text
data/raw/football_matches_2024_2025.csv
```

You can override the source through Streamlit secrets or environment variables:

```toml
# .streamlit/secrets.toml
DATA_PATH = "data/raw/football_matches_2024_2025.csv"

# Optional remote override
# DATA_URL = "https://raw.githubusercontent.com/tarekmasryo/football-matches-dataset/main/data/football_matches_2024_2025.csv"
```

You can also upload a compatible CSV directly from the sidebar.

---

## 🚀 Run Locally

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

These checks do not run the Streamlit app. They validate formatting, linting, and syntax.

```bash
pip install -r requirements-dev.txt
ruff format . --check
ruff check .
python -m compileall app.py
```

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repository to GitHub.
2. Create a new Streamlit Cloud app from the repo.
3. Set the entry point to:

```text
app.py
```

No secret is required for the default local dataset. Use `DATA_PATH` or `DATA_URL` only if you want to override the bundled CSV.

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

Data: see the dataset source/repository for dataset licensing details.
