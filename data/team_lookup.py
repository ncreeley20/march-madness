"""
Shared team name → team_id lookup utilities.

Used by both the field builder and the data pipeline to resolve team names
(from user input or external datasets) to Kaggle team IDs via MTeamSpellings.csv.
"""

import os
import pandas as pd

KAGGLE_DATA_DIR = os.path.join(os.path.dirname(__file__), "kaggle_data")


def load_team_spellings(kaggle_data_dir: str = KAGGLE_DATA_DIR) -> pd.DataFrame:
    """
    Load the team spellings table from MTeamSpellings.csv.
    Returns a DataFrame with columns: spelling (lowercase), team_id.
    """
    path = os.path.join(kaggle_data_dir, "MTeamSpellings.csv")
    df = pd.read_csv(path)
    df.columns = ["spelling", "team_id"]
    df["spelling"] = df["spelling"].str.lower().str.strip()
    return df


def lookup_team_id(name: str, spellings: pd.DataFrame) -> int:
    """
    Look up team_id by name. Case-insensitive exact match against spellings table.
    Raises ValueError with suggestions if not found.
    """
    normalized = name.lower().strip()
    match = spellings[spellings["spelling"] == normalized]
    if not match.empty:
        return int(match.iloc[0]["team_id"])

    partial = spellings[spellings["spelling"].str.contains(normalized, regex=False)]
    suggestions = partial["spelling"].tolist()[:5]
    msg = f"Team not found: '{name}'."
    if suggestions:
        msg += f" Did you mean one of: {suggestions}"
    raise ValueError(msg)
