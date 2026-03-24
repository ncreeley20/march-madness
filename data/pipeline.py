"""
Data pipeline for March Madness Predictor.

Loads and joins historical tournament data into a training-ready DataFrame.
Each game produces two symmetric rows (team A vs B, then B vs A) so the model
sees both perspectives.

Output columns:
    season, round, team_a_id, team_b_id, seed_a, seed_b, kenpom_a, kenpom_b, label
    label = 1 if team_a won, 0 if team_b won
"""

import os
import warnings
import pandas as pd

from data.team_lookup import load_team_spellings, lookup_team_id

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "kaggle_data")
KENPOM_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "kenpom_data")

# DayNum → round number (1–6). Round 0 = First Four (excluded from training).
# 2021 had a compressed/bubble schedule with shifted day numbers for rounds 3–4.
_DAY_TO_ROUND_DEFAULT = {
    134: 0, 135: 0,          # First Four
    136: 1, 137: 1,          # Round 1
    138: 2, 139: 2,          # Round 2
    143: 3, 144: 3,          # Sweet 16
    145: 4, 146: 4,          # Elite 8
    152: 5,                  # Final Four
    154: 6,                  # Championship
}

_DAY_TO_ROUND_2021 = {
    136: 0,                  # First Four
    137: 1, 138: 1,          # Round 1
    139: 2, 140: 2,          # Round 2
    145: 3, 146: 3,          # Sweet 16
    147: 4, 148: 4,          # Elite 8
    152: 5,                  # Final Four
    154: 6,                  # Championship
}


def _day_to_round(day_num: int, season: int) -> int:
    mapping = _DAY_TO_ROUND_2021 if season == 2021 else _DAY_TO_ROUND_DEFAULT
    return mapping.get(day_num, -1)


def _parse_seed(seed_str: str) -> int:
    """
    Parse seed string to integer (1–16).
    Examples: 'W01' → 1, 'X16' → 16, 'W16a' → 16, 'Z11b' → 11
    """
    numeric = "".join(c for c in seed_str[1:] if c.isdigit())
    return int(numeric)


def load_results(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """
    Load tournament game results.
    Drops First Four games (round 0) and the cancelled 2020 season.
    Returns columns: season, round, w_team_id, l_team_id
    """
    path = os.path.join(data_dir, "MNCAATourneyCompactResults.csv")
    df = pd.read_csv(path, usecols=["Season", "DayNum", "WTeamID", "LTeamID"])
    df.columns = ["season", "day_num", "w_team_id", "l_team_id"]

    df["round"] = df.apply(lambda r: _day_to_round(r["day_num"], r["season"]), axis=1)

    # Drop First Four, unrecognized days, and cancelled 2020 season
    df = df[(df["round"] > 0) & (df["season"] != 2020)]

    return df[["season", "round", "w_team_id", "l_team_id"]].reset_index(drop=True)


def load_seeds(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """
    Load team seeds, parsed to integers.
    Returns columns: season, team_id, seed
    """
    path = os.path.join(data_dir, "MNCAATourneySeeds.csv")
    df = pd.read_csv(path)
    df.columns = ["season", "seed_str", "team_id"]
    df["seed"] = df["seed_str"].apply(_parse_seed)
    return df[["season", "team_id", "seed"]]


def load_kenpom(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """
    Load KenPom (POM) ordinal rankings.
    Uses the latest snapshot strictly before tournament play (DayNum < 134)
    for each team in each season.
    Returns columns: season, team_id, kenpom_rank
    """
    path = os.path.join(data_dir, "MMasseyOrdinals.csv")
    df = pd.read_csv(
        path,
        usecols=["Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank"],
    )
    df.columns = ["season", "day_num", "system", "team_id", "rank"]

    df = df[(df["system"] == "POM") & (df["day_num"] < 134)]

    # Keep only the latest snapshot per team per season
    df = df.sort_values("day_num")
    df = df.groupby(["season", "team_id"], as_index=False).last()

    return df[["season", "team_id", "rank"]].rename(columns={"rank": "kenpom_rank"})


def build_training_data(
    data_dir: str = DATA_DIR,
    exclude_seasons: int | list[int] | None = None,
) -> pd.DataFrame:
    """
    Join results, seeds, and KenPom rankings into a training-ready DataFrame.

    Each game produces two symmetric rows:
        row 1: team_a = winner, team_b = loser, label = 1
        row 2: team_a = loser,  team_b = winner, label = 0

    Drops games where KenPom data is unavailable for either team
    (primarily affects seasons before 2003).

    Args:
        exclude_seasons: A single season year or list of years to exclude.
                         Useful for holding out a season for testing.
                         e.g. exclude_seasons=2025 or exclude_seasons=[2024, 2025]

    Returns columns:
        season, round, team_a_id, team_b_id, seed_a, seed_b,
        kenpom_a, kenpom_b, label
    """
    results = load_results(data_dir)

    if exclude_seasons is not None:
        excluded = {exclude_seasons} if isinstance(exclude_seasons, int) else set(exclude_seasons)
        results = results[~results["season"].isin(excluded)]

    seeds = load_seeds(data_dir)
    kenpom = load_kenpom(data_dir)

    def _join_team_data(df, team_col, suffix):
        df = df.merge(
            seeds.rename(columns={"team_id": team_col, "seed": f"seed_{suffix}"}),
            on=["season", team_col],
            how="left",
        )
        df = df.merge(
            kenpom.rename(columns={"team_id": team_col, "kenpom_rank": f"kenpom_{suffix}"}),
            on=["season", team_col],
            how="left",
        )
        return df

    # Winner perspective (label = 1)
    win_rows = results.copy()
    win_rows = win_rows.rename(columns={"w_team_id": "team_a_id", "l_team_id": "team_b_id"})
    win_rows = _join_team_data(win_rows, "team_a_id", "a")
    win_rows = _join_team_data(win_rows, "team_b_id", "b")
    win_rows["label"] = 1

    # Loser perspective (label = 0)
    loss_rows = results.copy()
    loss_rows = loss_rows.rename(columns={"l_team_id": "team_a_id", "w_team_id": "team_b_id"})
    loss_rows = _join_team_data(loss_rows, "team_a_id", "a")
    loss_rows = _join_team_data(loss_rows, "team_b_id", "b")
    loss_rows["label"] = 0

    combined = pd.concat([win_rows, loss_rows], ignore_index=True)

    # Drop rows missing KenPom data (pre-2003 seasons)
    combined = combined.dropna(subset=["kenpom_a", "kenpom_b"])
    combined["kenpom_a"] = combined["kenpom_a"].astype(int)
    combined["kenpom_b"] = combined["kenpom_b"].astype(int)

    cols = ["season", "round", "team_a_id", "team_b_id", "seed_a", "seed_b", "kenpom_a", "kenpom_b", "label"]
    return combined[cols].sort_values(["season", "round"]).reset_index(drop=True)


def load_kenpom_advanced(kenpom_data_dir: str = KENPOM_DATA_DIR) -> pd.DataFrame:
    """
    Load advanced KenPom stats from DEV _ March Madness.csv.

    Maps each team's ESPN name to a Kaggle team_id via MTeamSpellings.
    Raises ValueError listing all unmapped team names if any are not found.

    Returns columns:
        season, team_id, adj_o, adj_d, adj_em, tempo,
        experience, coach_years
    """
    path = os.path.join(kenpom_data_dir, "DEV _ March Madness.csv")
    df = pd.read_csv(path, usecols=[
        "Season",
        "Mapped ESPN Team Name",
        "Pre-Tournament.AdjOE",
        "Pre-Tournament.AdjDE",
        "Pre-Tournament.AdjEM",
        "Pre-Tournament.AdjTempo",
        "AdjOE",
        "AdjDE",
        "AdjEM",
        "AdjTempo",
        "Experience",
    ])

    # Pre-Tournament columns are only backfilled for completed seasons.
    # For the current season, fall back to the live columns.
    for col in ("AdjOE", "AdjDE", "AdjEM", "AdjTempo"):
        pre_col = f"Pre-Tournament.{col}"
        df[pre_col] = df[pre_col].fillna(df[col])
    df = df.drop(columns=["AdjOE", "AdjDE", "AdjEM", "AdjTempo"])

    df = df.rename(columns={
        "Season":                    "season",
        "Mapped ESPN Team Name":     "espn_name",
        "Pre-Tournament.AdjOE":      "adj_o",
        "Pre-Tournament.AdjDE":      "adj_d",
        "Pre-Tournament.AdjEM":      "adj_em",
        "Pre-Tournament.AdjTempo":   "tempo",
        "Experience":                "experience",
    })

    # Map ESPN team names → Kaggle team_id.
    # Some ESPN names don't match any spelling in MTeamSpellings and require a
    # manual override. Add entries here whenever load_kenpom_advanced raises an
    # unmapped name error. Keys are lowercase ESPN names, values are the spelling
    # that exists in MTeamSpellings.
    ESPN_NAME_OVERRIDES = {
        "miami":             "miami (fl)",       # bare "Miami" = Hurricanes; "Miami (OH)" already matches
        "queens university": "queens (nc)",       # ESPN uses full name; same school as Queens (NC) in Kaggle
    }

    spellings = load_team_spellings()
    misses = []
    team_ids = []
    for name in df["espn_name"]:
        resolved = ESPN_NAME_OVERRIDES.get(name.lower().strip(), name)
        try:
            team_ids.append(lookup_team_id(resolved, spellings))
        except ValueError:
            misses.append(name)
            team_ids.append(None)

    if misses:
        unique_misses = sorted(set(misses))
        raise ValueError(
            f"{len(unique_misses)} ESPN team name(s) could not be mapped to a Kaggle team_id:\n"
            + "\n".join(f"  - {m}" for m in unique_misses)
        )

    df["team_id"] = team_ids
    df = df.drop(columns=["espn_name"])

    # KenPom did not publish experience data before ~2007, so pre-2007 seasons
    # will have null experience for every team. Dropping those rows would cost
    # several years of tournament data, so we impute with the global mean computed
    # from all seasons that do have data. The practical effect: for any matchup
    # where both teams are imputed, experience_diff = 0 and the feature contributes
    # nothing — neutral rather than wrong. Post-2007 matchups retain real values.
    experience_mean = df["experience"].mean()
    df["experience"] = df["experience"].fillna(experience_mean)

    cols = ["season", "team_id", "adj_o", "adj_d", "adj_em", "tempo",
            "experience"]
    return df[cols].reset_index(drop=True)


def build_kenpom_training_data(
    data_dir: str = DATA_DIR,
    kenpom_data_dir: str = KENPOM_DATA_DIR,
    exclude_seasons: int | list[int] | None = None,
) -> pd.DataFrame:
    """
    Join results, seeds, and advanced KenPom stats into a training-ready DataFrame.

    Each game produces two symmetric rows:
        row 1: team_a = winner, team_b = loser, label = 1
        row 2: team_a = loser,  team_b = winner, label = 0

    Drops games where advanced KenPom data is unavailable for either team
    (seasons not covered by DEV _ March Madness.csv).

    Args:
        exclude_seasons: A single season year or list of years to exclude.
                         Useful for holding out a season for testing.
                         e.g. exclude_seasons=2025 or exclude_seasons=[2024, 2025]

    Returns columns:
        season, round, team_a_id, team_b_id,
        seed_a, seed_b,
        adj_o_a, adj_o_b,
        adj_d_a, adj_d_b,
        adj_em_a, adj_em_b,
        tempo_a, tempo_b,
        experience_a, experience_b,
        label
    """
    results = load_results(data_dir)

    if exclude_seasons is not None:
        excluded = {exclude_seasons} if isinstance(exclude_seasons, int) else set(exclude_seasons)
        results = results[~results["season"].isin(excluded)]

    seeds = load_seeds(data_dir)
    kenpom = load_kenpom_advanced(kenpom_data_dir)

    # Columns from kenpom_advanced that get suffixed per team
    kenpom_cols = ["adj_o", "adj_d", "adj_em", "tempo", "experience"]

    def _join_team_data(df, team_col, suffix):
        df = df.merge(
            seeds.rename(columns={"team_id": team_col, "seed": f"seed_{suffix}"}),
            on=["season", team_col],
            how="left",
        )
        df = df.merge(
            kenpom.rename(columns={
                "team_id": team_col,
                **{col: f"{col}_{suffix}" for col in kenpom_cols},
            }),
            on=["season", team_col],
            how="left",
        )
        return df

    # Winner perspective (label = 1)
    win_rows = results.copy()
    win_rows = win_rows.rename(columns={"w_team_id": "team_a_id", "l_team_id": "team_b_id"})
    win_rows = _join_team_data(win_rows, "team_a_id", "a")
    win_rows = _join_team_data(win_rows, "team_b_id", "b")
    win_rows["label"] = 1

    # Loser perspective (label = 0)
    loss_rows = results.copy()
    loss_rows = loss_rows.rename(columns={"l_team_id": "team_a_id", "w_team_id": "team_b_id"})
    loss_rows = _join_team_data(loss_rows, "team_a_id", "a")
    loss_rows = _join_team_data(loss_rows, "team_b_id", "b")
    loss_rows["label"] = 0

    combined = pd.concat([win_rows, loss_rows], ignore_index=True)

    # Drop games where advanced KenPom data is missing for either team.
    # This covers seasons not in DEV _ March Madness.csv.
    # Warn with the affected team IDs and seasons so missing entries can be resolved.
    kenpom_suffixed = [f"{col}_a" for col in kenpom_cols] + [f"{col}_b" for col in kenpom_cols]
    missing_mask = combined[kenpom_suffixed].isna().any(axis=1)
    if missing_mask.any():
        # Only warn about gaps within seasons the KenPom dataset actually covers.
        # Seasons with no KenPom data at all (pre-2002) are expected and dropped silently.
        kenpom_seasons = set(kenpom["season"].unique())
        kenpom_team_season_ids = set(zip(kenpom["season"], kenpom["team_id"]))

        dropped = combined[missing_mask]
        covered_drops = dropped[dropped["season"].isin(kenpom_seasons)]

        if not covered_drops.empty:
            missing_teams = (
                pd.concat([
                    covered_drops[["season", "team_a_id"]].rename(columns={"team_a_id": "team_id"}),
                    covered_drops[["season", "team_b_id"]].rename(columns={"team_b_id": "team_id"}),
                ])
                .drop_duplicates()
                .sort_values(["season", "team_id"])
            )
            # Filter to only the team that is actually missing — not the other team in the game
            truly_missing = missing_teams[
                ~missing_teams.apply(
                    lambda r: (r["season"], r["team_id"]) in kenpom_team_season_ids, axis=1
                )
            ]
            if not truly_missing.empty:
                n_games = len(covered_drops) // 2
                warnings.warn(
                    f"{n_games} game(s) in covered seasons dropped — no KenPom entry for:\n"
                    + "\n".join(
                        f"  season={int(r.season)}  team_id={int(r.team_id)}"
                        for _, r in truly_missing.iterrows()
                    ),
                    stacklevel=2,
                )
    combined = combined[~missing_mask]

    cols = [
        "season", "round", "team_a_id", "team_b_id",
        "seed_a", "seed_b",
        "adj_o_a", "adj_o_b",
        "adj_d_a", "adj_d_b",
        "adj_em_a", "adj_em_b",
        "tempo_a", "tempo_b",
        "experience_a", "experience_b",
        "label",
    ]
    return combined[cols].sort_values(["season", "round"]).reset_index(drop=True)
