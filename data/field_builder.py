"""
Tournament field builders.

Resolves a user-supplied CSV (team_name, seed, region) into a fully resolved
tournament field CSV ready for the simulator's field loader.

Each builder matches a loader — BasicFieldBuilder produces a CSV that
BasicFieldLoader reads, KenpomFieldBuilder produces what KenpomFieldLoader reads.

Usage:
    builder = BasicFieldBuilder()
    df = builder.build("my_field.csv", season=2026)
    df.to_csv("tournament_field.csv", index=False)
"""

import os
import pandas as pd

from data.team_lookup import load_team_spellings, lookup_team_id

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "kaggle_data")


KENPOM_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "kenpom_data")

# Advanced KenPom stat columns written to the field CSV and read by KenpomFieldLoader
KENPOM_STAT_COLS = ["adj_o", "adj_d", "adj_em", "tempo", "experience"]


def _load_kenpom(data_dir: str) -> pd.DataFrame:
    from data.pipeline import load_kenpom
    return load_kenpom(data_dir)


def _load_kenpom_advanced(kenpom_data_dir: str) -> pd.DataFrame:
    from data.pipeline import load_kenpom_advanced
    return load_kenpom_advanced(kenpom_data_dir)


class BaseTournamentFieldBuilder:
    """Interface for all tournament field builders."""

    # Input CSV columns required from the user
    INPUT_COLUMNS: list[str] = ["team_name", "seed", "region"]

    def build(self, input_csv: str, season: int) -> pd.DataFrame:
        """
        Resolve the user-supplied input CSV into a fully populated field DataFrame.
        Returns a DataFrame ready to be saved and passed to the matching field loader.
        """
        raise NotImplementedError

    def _validate_input(self, df: pd.DataFrame):
        missing = [c for c in self.INPUT_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Input CSV missing columns: {missing}")


class BasicFieldBuilder(BaseTournamentFieldBuilder):
    """
    Builds a V1 tournament field CSV.

    Input CSV columns (user-supplied):
        team_name  — any recognizable team name (matched via spellings table)
        seed       — integer seed (1–16)
        region     — W, X, Y, or Z

    Output columns (resolved):
        team_id, team_name, seed, region, kenpom_rank
    """

    def __init__(self, data_dir: str = DATA_DIR):
        self.data_dir = data_dir


    def build(self, input_csv: str, season: int) -> pd.DataFrame:
        df = pd.read_csv(input_csv)
        df.columns = df.columns.str.strip()
        self._validate_input(df)

        spellings = load_team_spellings(self.data_dir)
        kenpom = _load_kenpom(self.data_dir)
        season_kenpom = kenpom[kenpom["season"] == season].set_index("team_id")["kenpom_rank"]

        if season_kenpom.empty:
            available = sorted(kenpom["season"].unique().tolist())
            raise ValueError(f"No KenPom data found for season {season}. Available seasons: {available}")

        rows = []
        errors = []
        for _, row in df.iterrows():
            try:
                team_id = lookup_team_id(row["team_name"], spellings)
            except ValueError as e:
                errors.append(str(e))
                continue

            if team_id not in season_kenpom.index:
                errors.append(
                    f"No KenPom data for '{row['team_name']}' (id={team_id}) in season {season}."
                )
                continue

            rows.append({
                "team_id": team_id,
                "team_name": row["team_name"],
                "seed": int(row["seed"]),
                "region": str(row["region"]).upper().strip(),
                "kenpom_rank": int(season_kenpom[team_id]),
            })

        if errors:
            raise ValueError("Could not resolve all teams:\n" + "\n".join(f"  - {e}" for e in errors))

        return pd.DataFrame(rows)


class KenpomFieldBuilder(BaseTournamentFieldBuilder):
    """
    Builds a KenPom tournament field CSV.

    Input CSV columns (user-supplied — same format as V1):
        team_name  — any recognizable team name (matched via spellings table)
        seed       — integer seed (1–16)
        region     — W, X, Y, or Z

    Output columns (resolved):
        team_id, team_name, seed, region,
        adj_o, adj_d, adj_em, tempo, experience, coach_years
    """

    def __init__(self, data_dir: str = DATA_DIR, kenpom_data_dir: str = KENPOM_DATA_DIR):
        self.data_dir = data_dir
        self.kenpom_data_dir = kenpom_data_dir

    def build(self, input_csv: str, season: int) -> pd.DataFrame:
        df = pd.read_csv(input_csv)
        df.columns = df.columns.str.strip()
        self._validate_input(df)

        spellings = load_team_spellings(self.data_dir)

        # Load all advanced KenPom data and filter to the requested season
        kenpom = _load_kenpom_advanced(self.kenpom_data_dir)
        season_kenpom = kenpom[kenpom["season"] == season].set_index("team_id")

        if season_kenpom.empty:
            available = sorted(kenpom["season"].unique().tolist())
            raise ValueError(
                f"No advanced KenPom data found for season {season}. Available seasons: {available}"
            )

        rows = []
        errors = []
        for _, row in df.iterrows():
            try:
                team_id = lookup_team_id(row["team_name"], spellings)
            except ValueError as e:
                errors.append(str(e))
                continue

            if team_id not in season_kenpom.index:
                errors.append(
                    f"No advanced KenPom data for '{row['team_name']}' (id={team_id}) in season {season}."
                )
                continue

            stats = season_kenpom.loc[team_id]
            rows.append({
                "team_id":     team_id,
                "team_name":   row["team_name"],
                "seed":        int(row["seed"]),
                "region":      str(row["region"]).upper().strip(),
                **{col: stats[col] for col in KENPOM_STAT_COLS},
            })

        if errors:
            raise ValueError("Could not resolve all teams:\n" + "\n".join(f"  - {e}" for e in errors))

        return pd.DataFrame(rows)
