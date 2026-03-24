# Architecture

This document explains how the March Madness Predictor pipeline works internally.

For usage instructions, see [README.md](README.md).

---

## Overview

The system is built around three stages: **data**, **model**, and **simulation**.

```
build-field  →  tournament_field.csv
     ↓
   train    →  model.pkl
     ↓
  simulate  →  bracket_prediction.csv
```

Each stage is composed of versioned, swappable components wired together through the CLI. The simulator never knows which pipeline built the field — it just calls the feature builder and lets it extract what it needs.

---

## Components

### Data Pipeline (`data/pipeline.py`)

Loads historical tournament data and joins it into training-ready DataFrames. Each game produces **two symmetric rows** — winner perspective (label=1) and loser perspective (label=0) — so the model sees both sides of every matchup equally.

Two functions are available:

**`build_training_data`** — basic pipeline
- Sources: Kaggle tournament results, seeds, and Massey Ordinals (KenPom ordinal rank)
- Coverage: 2003–2025 (KenPom ordinal data starts 2003; 2020 excluded)
- Output columns: `season, round, team_a_id, team_b_id, seed_a, seed_b, kenpom_a, kenpom_b, label`

**`build_kenpom_training_data`** — KenPom pipeline
- Sources: same Kaggle results + seeds, joined with `load_kenpom_advanced`
- Coverage: 2002–2025 (2020 excluded)
- Output columns: `season, round, team_a_id, team_b_id, seed_a, seed_b, adj_o_a/b, adj_d_a/b, adj_em_a/b, tempo_a/b, experience_a/b, coach_years_a/b, label`

**`load_kenpom_advanced`** — loads `DEV _ March Madness.csv`
- Maps ESPN team names → Kaggle team IDs via `MTeamSpellings.csv`
- Raises a consolidated error listing all unmapped names (add to `ESPN_NAME_OVERRIDES` to resolve)
- Imputes missing `experience` values (pre-~2007) with the global mean so no training rows are dropped. Effect: both teams get the same imputed value → `experience_diff = 0` for those matchups — neutral rather than wrong
- Parses `Active Coaching Length` ("3 years" → 3) into `coach_years`
- Returns: `season, team_id, adj_o, adj_d, adj_em, tempo, experience, coach_years`

---

### Team Lookup (`data/team_lookup.py`)

Shared utility used by both field builders and the KenPom pipeline loader.

- **`load_team_spellings(kaggle_data_dir)`** — loads `MTeamSpellings.csv`, lowercases all spellings
- **`lookup_team_id(name, spellings)`** — exact match after lowercasing; on miss, raises a `ValueError` with partial-match suggestions

Extracted here so neither `field_builder.py` nor `pipeline.py` duplicates the logic.

---

### Field Builder (`data/field_builder.py`)

Takes a user-supplied CSV (`team_name, seed, region`) and resolves it into a fully populated field CSV ready for the simulator. Collects all resolution errors and raises them together so every problem is visible in one pass.

**`BasicFieldBuilder`**
- Looks up `team_id` from `MTeamSpellings.csv`
- Attaches `kenpom_rank` from Massey Ordinals for the given season
- Output: `team_id, team_name, seed, region, kenpom_rank`

**`KenpomFieldBuilder`**
- Same team name → team_id lookup
- Loads `load_kenpom_advanced`, filters to the given season, joins advanced stats
- Output: `team_id, team_name, seed, region, adj_o, adj_d, adj_em, tempo, experience, coach_years`

`KENPOM_STAT_COLS` is defined once in the module and shared between the builder and the field loader to keep column names in sync.

---

### Feature Engineering (`features/features.py`)

Transforms training rows or live matchup data into a numeric feature vector. All features are expressed as `team_a − team_b` diffs so the model sees the gap between teams rather than absolute values.

**`BasicFeatureBuilder`**
| Feature | Formula |
|---|---|
| `round` | tournament round 1–6 |
| `seed_diff` | seed_a − seed_b |
| `kenpom_diff` | kenpom_a − kenpom_b |

**`KenpomFeatureBuilder`**
| Feature | Formula | Notes |
|---|---|---|
| `round` | tournament round 1–6 | Context for the model |
| `adj_o_diff` | AdjOE_a − AdjOE_b | Positive = team_a more efficient offensively |
| `adj_d_diff` | AdjDE_a − AdjDE_b | Positive = team_a allows more points (worse defense) |
| `adj_em_diff` | AdjEM_a − AdjEM_b | Net efficiency gap |
| `tempo_diff` | tempo_a − tempo_b | Style mismatch; affects variance |
| `experience_diff` | experience_a − experience_b | Validated tournament predictor |

`build_matchup` only accesses the columns it names from the field DataFrame — extra columns (team_name, seed, region, etc.) are ignored. This keeps the simulator version-agnostic.

---

### Predictor (`predictor/predictor.py`)

**`XGBoostPredictor`** — binary classifier. Given a feature vector, outputs P(team_a wins).

Default params are deliberately conservative to avoid overfitting on the small training set (~600–1400 games):

```python
max_depth=3, min_child_weight=5, reg_lambda=2, n_estimators=200, learning_rate=0.05
```

The `evaluate` method returns accuracy, log loss, and AUC on any labeled dataset. Log loss is the primary metric to watch — it measures probability calibration, which is what the EV simulator depends on.

Pluggable via `BasePredictor` — swap in any model without touching the simulator.

---

### Field Loader (`simulator/field.py`)

Reads and validates the resolved tournament field CSV before simulation.

Both loaders validate:
- Exactly 64 teams
- Exactly 4 regions (W, X, Y, Z)
- Seeds 1–16 present once per region

**`BasicFieldLoader`** — requires `kenpom_rank`

**`KenpomFieldLoader`** — requires `adj_o, adj_d, adj_em, tempo, experience, coach_years`. Casts stat columns to float; `coach_years` uses `pd.to_numeric(errors="coerce")` to allow null values for teams with missing tenure data.

---

### Tournament Simulator (`simulator/simulator.py`)

Loads the field, builds a bracket tree, and simulates all 63 games.

**Bracket structure:** Fixed NCAA seed order within each region:
```
[1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
```
Adjacent pairs play each round; the list halves until one team remains per region. Regions combine for the Final Four (W vs X, Y vs Z) and Championship.

**EV decision layer:** Every game is decided by expected points across all remaining rounds — not just the current matchup win probability.

```
EV(team, starting at round r) =
    Σ_r  P(survive to round r)  ×  E_opp[P(beat opp at round r)]  ×  V(r)

where:
    E_opp[P(beat opp)] = Σ_j  P(opp_j reaches round r)  ×  P(team beats opp_j)
```

**`_advance_probs(candidates, field, round_)`** computes the full probability distribution over who wins a sub-bracket. It works recursively: split the candidate pool in half, recurse on each half, then cross the two winner distributions for the final game between sub-bracket winners. The result is an exact distribution `{team_id: P(winning the sub-bracket)}`.

Both teams in a matchup share the same future opponent pool, so `_advance_probs` is computed once per group and reused for both EV calculations. This captures **path value** — a team with a favorable draw is worth more EV than an equally skilled team facing a gauntlet.

---

### Scoring System (`scoring/scoring.py`)

Provides point values used by the EV calculator and for post-tournament bracket scoring.

Each scoring system implements `get_points(round_, winner_seed, loser_seed)` which returns the points earned for a correct pick in a given matchup. Round-only systems (ESPN) ignore the seed arguments; upset-bonus systems can use the seed diff to award extra points.

| Round | ESPN |
|---|---|
| Round 1 | 1 |
| Round 2 | 2 |
| Sweet 16 | 4 |
| Elite 8 | 8 |
| Final Four | 16 |
| Championship | 32 |

Pluggable via `BaseScoringSystem`.

---

## Adding a New Pipeline Version

1. Add a loader function in `pipeline.py` (follow `build_kenpom_training_data` as a template)
2. Add a `FeatureBuilder` subclass in `features/features.py`
3. Add a `FieldBuilder` subclass in `data/field_builder.py`
4. Add a `FieldLoader` subclass in `simulator/field.py`
5. Register all three in `cli.py` under a new key in `FIELD_BUILDERS`, `FIELD_LOADERS`, `FEATURE_BUILDERS`, and `TRAINING_PIPELINES`

The simulator requires no changes.

---

## Data Notes

### Experience imputation
KenPom did not publish experience data before ~2007. Rather than dropping those seasons, `load_kenpom_advanced` imputes missing values with the global mean from seasons that do have data. Pre-2007 matchups will have `experience_diff = 0` — the feature contributes nothing for those games, which is preferable to losing years of training data.

### ESPN name overrides
Some ESPN team names in `DEV _ March Madness.csv` don't match any entry in `MTeamSpellings.csv`. These are resolved via `ESPN_NAME_OVERRIDES` in `load_kenpom_advanced`. When the function raises an unmapped name error, add the name and its correct spelling to that dict.

### Symmetric training rows
Every game produces two rows. This doubles the training set size and ensures the model learns that P(A beats B) + P(B beats A) = 1 by construction. The model never sees absolute team identities — only feature diffs — so it is symmetric by design.
