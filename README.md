# March Madness Predictor

![Python](https://img.shields.io/badge/Python-3.12.5-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Machine%20Learning-FF6600?style=for-the-badge&logo=xgboost&logoColor=white)

A CLI-driven March Madness bracket simulator and predictor using XGBoost, built around ~20 years of NCAA Men's Basketball tournament data.

For a full explanation of how the pipeline works internally, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Pipelines

There are two end-to-end pipelines. Both use the same input format and CLI commands — only the `--version` and `--pipeline` flags differ.

| Pipeline | Feature set                                                       | Data source            |
| -------- | ----------------------------------------------------------------- | ---------------------- |
| `basic`  | Seed + KenPom ordinal rank                                        | Kaggle Massey Ordinals |
| `kenpom` | Pre-tournament AdjO, AdjD, AdjEM, Tempo, Experience, Coach tenure | KenPom advanced stats  |

The `kenpom` pipeline is more predictive and recommended for actual bracket use.

---

## Setup

Data files and trained models are **not included** in the repository. You'll need to download the data and train models locally before running the pipeline.

### 1. Download the data

Create the following directories and populate them with CSV files from Kaggle:

```
data/
├── kaggle_data/    ← from Kaggle March Machine Learning Mania (see Data Requirements below)
└── kenpom_data/    ← from Historic KenPom Data (see Data Requirements below)
```

### 2. Create the models directory

```bash
mkdir models
```

### 3. Train a model

```bash
python cli.py train --pipeline kenpom --output models/xgb_kenpom.pkl
```

This trains an XGBoost model on the historical data you downloaded and saves it to `models/`.

---

## Quickstart (KenPom pipeline)

```bash
# 1. Build the tournament field from team names
python cli.py build-field my_field.csv --season 2026 --version kenpom --output tournament_field.csv

# 2. Train the model
python cli.py train --pipeline kenpom --output models/xgb_kenpom.pkl

# 3. Simulate the bracket
python cli.py simulate tournament_field.csv \
  --model models/xgb_kenpom.pkl \
  --version kenpom \
  --output bracket_prediction.csv

# 4. View the bracket in the terminal
python cli.py view-bracket bracket_prediction.csv tournament_field.csv

# 5. Score after the tournament
python cli.py score bracket_prediction.csv --season 2025
```

---

## Input CSV (`build-field`)

Create a CSV with one row per team. The format is the same for both pipelines:

```
team_name,seed,region
Duke,1,W
Alabama,2,W
Kentucky,3,W
...
```

**`team_name`** — any common name or spelling for the team. The builder resolves it against a spellings table and will suggest alternatives if not found.

**`seed`** — integer 1–16.

**`region`** — must be `W`, `X`, `Y`, or `Z`. Map the real region names (East, West, South, Midwest) to these labels based on the actual bracket draw each year. **W and X must be the two regions that meet in the same Final Four semifinal**, and likewise Y and Z.

---

## Region Assignment

The NCAA bracket always has the same structure:

- **W vs X** → one Final Four semifinal
- **Y vs Z** → the other Final Four semifinal

Each year, look up which real regions are paired in each semifinal and assign accordingly. For example, if East plays West in one semifinal: assign East → W, West → X (or either order within the pair — it doesn't matter which is W vs X, only that they are paired together).

---

## CLI Reference

### `build-field`

Resolves team names and attaches stats for the given season.

```bash
python cli.py build-field <input.csv> --season YEAR --version [basic|kenpom] --output <out.csv>
```

| Argument    | Default                | Description                      |
| ----------- | ---------------------- | -------------------------------- |
| `input.csv` | required               | Your team_name/seed/region CSV   |
| `--season`  | required               | Tournament year (e.g. `2026`)    |
| `--version` | `basic`                | `basic` or `kenpom`              |
| `--output`  | `tournament_field.csv` | Where to save the resolved field |

---

### `train`

Trains an XGBoost model on historical tournament data.

```bash
python cli.py train --pipeline [basic|kenpom] --output <model.pkl> [--exclude-season YEAR]
```

| Argument           | Default                | Description                                 |
| ------------------ | ---------------------- | ------------------------------------------- |
| `--pipeline`       | `basic`                | `basic` or `kenpom`                         |
| `--output`         | `models/xgb_basic.pkl` | Where to save the trained model             |
| `--exclude-season` | none                   | Hold out a season for testing (e.g. `2025`) |

---

### `simulate`

Simulates a full bracket using a trained model and outputs predicted matchups.

```bash
python cli.py simulate <field.csv> \
  --model <model.pkl> \
  --version [basic|kenpom] \
  --scoring espn \
  --output <bracket.csv>
```

`--version` must match the pipeline used to build the field and train the model.

---

### `evaluate`

Evaluates a trained model on a held-out season. Prints accuracy, log loss, and AUC overall and per round.

```bash
python cli.py evaluate --season YEAR --pipeline [basic|kenpom] --model <model.pkl>
```

---

### `view-bracket`

Prints a predicted bracket to the terminal.

```bash
python cli.py view-bracket <bracket.csv> <field.csv>
```

---

### `score`

Scores a predicted bracket against actual results pulled from Kaggle data.

```bash
python cli.py score <predicted.csv> --season YEAR --scoring espn
```

---

## Output Files

### Resolved field CSV (output of `build-field`)

**Basic:**

```
team_id,team_name,seed,region,kenpom_rank
1181,Duke,1,W,8
```

**KenPom:**

```
team_id,team_name,seed,region,adj_o,adj_d,adj_em,tempo,experience,coach_years
1181,Duke,1,W,121.3,89.4,31.9,68.2,1.43,4
```

### Bracket prediction CSV (output of `simulate`)

```
round,region,team_a_id,team_b_id,winner_id,ev_a,ev_b
1,W,1181,1458,1181,9.21,1.03
```

`ev_a` and `ev_b` are the expected points for each team across all remaining rounds — the simulator picks the team with the higher EV.

---

## Data Requirements

### Kaggle data — place in `data/kaggle_data/`

Download from [Kaggle March Machine Learning Mania](https://www.kaggle.com/competitions/march-machine-learning-mania-2025).

Required files:

- `MNCAATourneyCompactResults.csv`
- `MNCAATourneySeeds.csv`
- `MMasseyOrdinals.csv`
- `MTeams.csv`
- `MTeamSpellings.csv`
- `MTeamCoaches.csv`

### KenPom data — place in `data/kenpom_data/`

Download from [Historic KenPom Data](https://www.kaggle.com/datasets/jonathanpilafas/2024-march-madness-statistical-analysis).
Required for the `kenpom` pipeline:

- `DEV _ March Madness.csv` — pre-tournament adjusted stats per team per season
