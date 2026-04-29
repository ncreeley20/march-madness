"""
Feature engineering for tournament matchup prediction.

Transforms a training row (or live matchup) into a numeric feature vector.
"""

import pandas as pd


class BaseFeatureBuilder:
    """Interface for all feature builders."""

    def build_from_df(self, df: pd.DataFrame):
        """
        Transform a training DataFrame (output of build_training_data) into
        a feature matrix X and label series y.
        """
        raise NotImplementedError

    def build_matchup(self, round_: int, team_a_id: int, team_b_id: int, field: pd.DataFrame) -> pd.DataFrame:
        """
        Build a single-row feature DataFrame for a live matchup prediction.

        Args:
            round_:     Tournament round (1–6).
            team_a_id:  Team A's ID.
            team_b_id:  Team B's ID.
            field:      Full tournament field DataFrame — each version extracts
                        the columns it needs, keeping the simulator version-agnostic.
        """
        raise NotImplementedError


class KenpomFeatureBuilder(BaseFeatureBuilder):
    """
    Advanced feature set using pre-tournament KenPom stats.

    All features are expressed as team_a minus team_b diffs so the model
    sees the gap between teams rather than absolute values.

    Features:
        - round:              tournament round (1–6)
        - adj_o_diff:         AdjOE_a - AdjOE_b  (positive = team_a more efficient offensively)
        - adj_d_diff:         AdjDE_a - AdjDE_b  (positive = team_a allows more points, i.e. worse defense)
        - adj_em_diff:        AdjEM_a - AdjEM_b  (positive = team_a has higher net efficiency)
        - tempo_diff:         tempo_a - tempo_b  (positive = team_a plays faster)
        - experience_diff:    experience_a - experience_b  (positive = team_a more experienced)
    The field DataFrame passed to build_matchup may contain extra columns
    (e.g. team_name, seed, region) — only the columns listed above are accessed.
    """

    FEATURES = [
        "round",
        "adj_o_diff",
        "adj_d_diff",
        "adj_em_diff",
        "tempo_diff",
        "experience_diff",
    ]

    def build_from_df(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """
        Returns:
            X: DataFrame with columns matching FEATURES
            y: Series of labels (1 = team_a wins, 0 = team_b wins)
        """
        X = pd.DataFrame({
            "round":            df["round"],
            "adj_o_diff":       df["adj_o_a"]       - df["adj_o_b"],
            "adj_d_diff":       df["adj_d_a"]       - df["adj_d_b"],
            "adj_em_diff":      df["adj_em_a"]      - df["adj_em_b"],
            "tempo_diff":       df["tempo_a"]       - df["tempo_b"],
            "experience_diff":  df["experience_a"]  - df["experience_b"],
        })
        y = df["label"]
        return X[self.FEATURES], y

    def build_matchup(
        self,
        round_: int,
        team_a_id: int,
        team_b_id: int,
        field: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build a single-row feature DataFrame for a live matchup prediction.
        Only accesses the KenPom stat columns — any extra columns in field are ignored.
        """
        idx = field.set_index("team_id")
        a = idx.loc[team_a_id]
        b = idx.loc[team_b_id]
        row = pd.DataFrame([{
            "round":            round_,
            "adj_o_diff":       a["adj_o"]       - b["adj_o"],
            "adj_d_diff":       a["adj_d"]       - b["adj_d"],
            "adj_em_diff":      a["adj_em"]      - b["adj_em"],
            "tempo_diff":       a["tempo"]       - b["tempo"],
            "experience_diff":  a["experience"]  - b["experience"],
        }])
        return row[self.FEATURES]


class BasicFeatureBuilder(BaseFeatureBuilder):
    """
    Baseline feature set using Kaggle data only.

    Features:
        - round: tournament round (1–6)
        - seed_diff: seed_a - seed_b  (negative = team_a is better seeded)
        - kenpom_diff: kenpom_a - kenpom_b  (negative = team_a is ranked higher)
    """

    FEATURES = ["round", "seed_diff", "kenpom_diff"]

    def build_from_df(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """
        Returns:
            X: DataFrame with columns [round, seed_diff, kenpom_diff]
            y: Series of labels (1 = team_a wins, 0 = team_b wins)
        """
        X = pd.DataFrame({
            "round": df["round"],
            "seed_diff": df["seed_a"] - df["seed_b"],
            "kenpom_diff": df["kenpom_a"] - df["kenpom_b"],
        })
        y = df["label"]
        return X[self.FEATURES], y

    def build_matchup(
        self,
        round_: int,
        team_a_id: int,
        team_b_id: int,
        field: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build a single-row feature DataFrame for a live matchup prediction."""
        idx = field.set_index("team_id")
        seed_a    = int(idx.loc[team_a_id, "seed"])
        kenpom_a  = int(idx.loc[team_a_id, "kenpom_rank"])
        seed_b    = int(idx.loc[team_b_id, "seed"])
        kenpom_b  = int(idx.loc[team_b_id, "kenpom_rank"])
        row = pd.DataFrame([{
            "round": round_,
            "seed_diff": seed_a - seed_b,
            "kenpom_diff": kenpom_a - kenpom_b,
        }])
        return row[self.FEATURES]
