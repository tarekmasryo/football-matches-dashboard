# ⚽ Football Matches 2024/2025 — Streamlit Dashboard

[![Streamlit](https://img.shields.io/badge/Powered%20by-Streamlit-FF4B4B)](https://streamlit.io/)
[![Made by Tarek Masryo](https://img.shields.io/badge/Made%20by-Tarek%20Masryo-blue)](https://github.com/tarekmasryo)

Interactive dashboard built with **Streamlit, Plotly, and Ag-Grid** to explore football match results across major leagues and UCL.

---

## 🎥 Live Preview

![Dashboard GIF](assets/football_dashboard.gif)

---

## 📌 Overview

Dataset source:
- [Football Matches 2024/2025 CSV (raw)](https://raw.githubusercontent.com/tarekmasryo/Football-Matches-Results-2024-2025-season/main/data/football_matches_2024_2025.csv)

What you can do:
- 🏟️ 1,900+ matches from Premier League, La Liga, Serie A, Bundesliga, Ligue 1, and UEFA Champions League
- ⚽ KPIs: matches, goals, average goals per match
- 📊 Standings auto-calculated (PTS → GD → GF)
- 🔎 Filters by league, team, stage, match status, and date range
- 🤝 Head-to-Head explorer for any two clubs

---

## 📊 Dashboard Preview

### Overview (KPIs + Charts)
![Overview](assets/overview.png)

### Standings Table
![Standings](assets/standings.png)

### Team Explorer
![Teams](assets/team_explorer.png)

### Head-to-Head
![Head-to-Head](assets/head_to_head.png)

### Matches Table (Ag-Grid)
![Matches](assets/matches.png)

---

## 🔑 Features

- **Filters**: league, stage, match status, team, date range
- **KPIs**: matches, total goals, avg goals per match
- **Visuals**: bar charts, pie charts, timelines, histograms
- **Standings**: auto-ranked by Points, GD, GF
- **Team Explorer**: last 5 matches, attack & defense rankings
- **Head-to-Head**: compare two clubs (results, goals, timeline)
- **Ag-Grid Table**: sortable, filterable, downloadable (fallback if Ag-Grid is unavailable)

---

## 📁 Repo layout

```text
.
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── data/
│   └── raw/
│       └── README.md
├── artifacts/
│   └── README.md
└── assets/
    └── ...
```

---

## ⚙️ Data configuration

By default, the dashboard loads the remote CSV.

You can override the data source using one of:
- `DATA_URL` (remote CSV)
- `DATA_PATH` (local CSV path)

Create a local secrets file (do **not** commit it):

```toml
# .streamlit/secrets.toml
DATA_URL = "https://raw.githubusercontent.com/tarekmasryo/Football-Matches-Results-2024-2025-season/main/data/football_matches_2024_2025.csv"
# DATA_PATH = "data/raw/football_matches_2024_2025.csv"
```

---

## 🚀 Run locally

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

## ✅ Optional quality checks

These checks do **not** run the app:

```bash
pip install -r requirements-dev.txt
ruff check .
```

---

## ☁️ Deploy on Streamlit Cloud

- Push the repo to GitHub
- In Streamlit Cloud, set `DATA_URL` / `DATA_PATH` in **Secrets**
- Deploy

---

## 🧾 Case Study

See **CASE_STUDY.md** for the project story, decisions, and takeaways.

---

## Related repositories

- 📂 [Football Matches Dataset](https://github.com/tarekmasryo/football-matches-dataset)
- 🔍 [Football Matches EDA](https://github.com/tarekmasryo/football-matches-eda)

---

## 📄 License

Code: Apache-2.0 (see `LICENSE`).  
Data: see the dataset source for license details.
