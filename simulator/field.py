"""
Tournament field loaders.

Responsible for reading and validating the input CSV of the current tournament field.
Each loader matches a builder — BasicFieldLoader reads CSVs produced by
BasicFieldBuilder, KenpomFieldLoader reads CSVs produced by KenpomFieldBuilder.

Basic CSV format (produced by `cli.py build-field --version basic`):
    team_id     (int)  — Kaggle team ID (resolved from team_name)
    team_name   (str)  — human-readable team name
    seed        (int)  — seed 1–16
    region      (str)  — W, X, Y, or Z
    kenpom_rank (int)  — pre-tournament KenPom ordinal ranking

KenPom CSV format (produced by `cli.py build-field --version kenpom`):
    team_id     (int)   — Kaggle team ID
    team_name   (str)   — human-readable team name
    seed        (int)   — seed 1–16
    region      (str)   — W, X, Y, or Z
    adj_o       (float) — pre-tournament adjusted offensive efficiency
    adj_d       (float) — pre-tournament adjusted defensive efficiency
    adj_em      (float) — pre-tournament adjusted efficiency margin
    tempo       (float) — pre-tournament adjusted tempo
    experience  (float) — roster experience (imputed for pre-2007 seasons)
"""

import pandas as pd


class BaseTournamentFieldLoader:
    """Interface for all tournament field loaders."""

    # Subclasses declare which columns they require
    REQUIRED_COLUMNS: list[str] = []

    def load(self, csv_path: str) -> pd.DataFrame:
        """
        Load and validate the tournament field CSV.
        Returns a clean DataFrame ready for the simulator.
        """
        raise NotImplementedError

    def _validate(self, df: pd.DataFrame):
        """Raise ValueError if required columns are missing."""
        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Tournament CSV missing required columns: {missing}")


class BasicFieldLoader(BaseTournamentFieldLoader):
    """
    Loads a basic tournament field CSV (produced by BasicFieldBuilder).

    Required columns:
        team_id     — Kaggle integer team ID
        team_name   — human-readable team name
        seed        — integer seed (1–16)
        region      — bracket region: W, X, Y, or Z
        kenpom_rank — pre-tournament KenPom ordinal ranking

    Validates:
        - All required columns present
        - Exactly 64 teams
        - Seeds 1–16 present exactly 4 times each (once per region)
        - Regions are one of W, X, Y, Z
    """

    REQUIRED_COLUMNS = ["team_id", "team_name", "seed", "region", "kenpom_rank"]
    VALID_REGIONS = {"W", "X", "Y", "Z"}

    def load(self, csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        self._validate(df)

        df["team_id"] = df["team_id"].astype(int)
        df["seed"] = df["seed"].astype(int)
        df["region"] = df["region"].str.upper().str.strip()
        df["kenpom_rank"] = df["kenpom_rank"].astype(int)
        df["team_name"] = df["team_name"].astype(str)

        self._validate_field(df)
        return df.reset_index(drop=True)

    def _validate_field(self, df: pd.DataFrame):
        if len(df) != 64:
            raise ValueError(f"Expected 64 teams, got {len(df)}")

        bad_regions = set(df["region"]) - self.VALID_REGIONS
        if bad_regions:
            raise ValueError(f"Invalid region(s): {bad_regions}. Must be W, X, Y, or Z.")

        for region in self.VALID_REGIONS:
            region_df = df[df["region"] == region]
            if len(region_df) != 16:
                raise ValueError(f"Region {region} has {len(region_df)} teams, expected 16.")
            seeds = sorted(region_df["seed"].tolist())
            if seeds != list(range(1, 17)):
                raise ValueError(f"Region {region} seeds are not 1–16: {seeds}")


class KenpomFieldLoader(BaseTournamentFieldLoader):
    """
    Loads a KenPom tournament field CSV (produced by KenpomFieldBuilder).

    Required columns:
        team_id, team_name, seed, region,
        adj_o, adj_d, adj_em, tempo, experience, coach_years

    Validates the same bracket structure as V1 (64 teams, seeds 1–16 per region).
    """

    REQUIRED_COLUMNS = [
        "team_id", "team_name", "seed", "region",
        "adj_o", "adj_d", "adj_em", "tempo", "experience",
    ]
    VALID_REGIONS = {"W", "X", "Y", "Z"}

    def load(self, csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        self._validate(df)

        df["team_id"]   = df["team_id"].astype(int)
        df["seed"]      = df["seed"].astype(int)
        df["region"]    = df["region"].str.upper().str.strip()
        df["team_name"] = df["team_name"].astype(str)

        # Stat columns are floats; coach_years may be null for teams with missing tenure data
        for col in ["adj_o", "adj_d", "adj_em", "tempo", "experience"]:
            df[col] = df[col].astype(float)

        self._validate_field(df)
        return df.reset_index(drop=True)

    def _validate_field(self, df: pd.DataFrame):
        if len(df) != 64:
            raise ValueError(f"Expected 64 teams, got {len(df)}")

        bad_regions = set(df["region"]) - self.VALID_REGIONS
        if bad_regions:
            raise ValueError(f"Invalid region(s): {bad_regions}. Must be W, X, Y, or Z.")

        for region in self.VALID_REGIONS:
            region_df = df[df["region"] == region]
            if len(region_df) != 16:
                raise ValueError(f"Region {region} has {len(region_df)} teams, expected 16.")
            seeds = sorted(region_df["seed"].tolist())
            if seeds != list(range(1, 17)):
                raise ValueError(f"Region {region} seeds are not 1–16: {seeds}")
