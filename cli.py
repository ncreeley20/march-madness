

"""
CLI entry point for the March Madness Predictor.

Commands:
  build-field <input.csv>        Resolve team names → IDs and attach KenPom rankings
  train                          Train the model on historical data
  simulate <tournament.csv>      Simulate a full bracket and output predictions
  score <predicted.csv> <actual.csv>  Score a predicted bracket against actual results
"""

import argparse
import os
import pandas as pd

from data.pipeline import build_training_data, build_kenpom_training_data, load_results, load_seeds
from data.field_builder import BasicFieldBuilder, KenpomFieldBuilder
from features.features import BasicFeatureBuilder, KenpomFeatureBuilder
from predictor.predictor import XGBoostPredictor
from scoring.scoring import ESPNScoring, YahooUpsetScoring
from simulator.field import BasicFieldLoader, KenpomFieldLoader
from simulator.simulator import TournamentSimulator

FIELD_BUILDERS = {
    "basic":  BasicFieldBuilder,
    "kenpom": KenpomFieldBuilder,
}

FIELD_LOADERS = {
    "basic":  BasicFieldLoader,
    "kenpom": KenpomFieldLoader,
}

FEATURE_BUILDERS = {
    "basic":  BasicFeatureBuilder,
    "kenpom": KenpomFeatureBuilder,
}

# Maps pipeline key → (training data loader, feature builder class, predictor params)
TRAINING_PIPELINES = {
    "basic":  (build_training_data,        BasicFeatureBuilder,  XGBoostPredictor.DEFAULT_PARAMS),
    "kenpom": (build_kenpom_training_data, KenpomFeatureBuilder, XGBoostPredictor.KENPOM_PARAMS),
}

SCORING_SYSTEMS = {
    "espn": ESPNScoring,
    "yahoo": YahooUpsetScoring,
}


_DISPLAY_WIDTH = 88

_ROUND_LABELS = {
    1: "ROUND 1",
    2: "ROUND 2",
    3: "SWEET 16",
    4: "ELITE 8",
    5: "FINAL FOUR",
    6: "CHAMPIONSHIP",
}


def _fmt_team(team_id: int, seed_map: dict, name_map: dict) -> str:
    seed = seed_map.get(int(team_id), 0)
    name = name_map.get(int(team_id), str(team_id))
    return f"({seed:>2}) {name:<18}"  # 24 chars


def _print_matchup(row, seed_map: dict, name_map: dict):
    a_id    = int(row["team_a_id"])
    b_id    = int(row["team_b_id"])
    w_id    = int(row["winner_id"])
    team_a  = _fmt_team(a_id, seed_map, name_map)
    team_b  = _fmt_team(b_id, seed_map, name_map)
    winner  = name_map.get(w_id, str(w_id))
    print(f"    {team_a}  vs  {team_b}  ->  {winner:<18}  [{row['ev_a']:>6.2f} vs {row['ev_b']:>6.2f}]")


def _print_bracket(results: pd.DataFrame, field: pd.DataFrame):
    seed_map = {int(r["team_id"]): int(r["seed"])      for _, r in field.iterrows()}
    name_map = {int(r["team_id"]): str(r["team_name"]) for _, r in field.iterrows()}

    thick = "═" * _DISPLAY_WIDTH
    thin  = "─" * _DISPLAY_WIDTH

    print()
    print(thick)
    print("  PREDICTED BRACKET".center(_DISPLAY_WIDTH))
    print(thick)

    for region in ["W", "X", "Y", "Z"]:
        region_rows = results[results["region"] == region]
        if region_rows.empty:
            continue
        print(f"\n  REGION {region}")
        print(thin)
        for round_ in sorted(region_rows["round"].unique()):
            print(f"\n  {_ROUND_LABELS[round_]}")
            for _, row in region_rows[region_rows["round"] == round_].iterrows():
                _print_matchup(row, seed_map, name_map)

    print()
    print(thick)
    print("  FINAL FOUR".center(_DISPLAY_WIDTH))
    print(thick)
    for _, row in results[results["round"] == 5].iterrows():
        _print_matchup(row, seed_map, name_map)

    print()
    print(thick)
    print("  CHAMPIONSHIP".center(_DISPLAY_WIDTH))
    print(thick)
    champ_row = results[results["round"] == 6].iloc[0]
    _print_matchup(champ_row, seed_map, name_map)

    champ_name = name_map.get(int(champ_row["winner_id"]), str(champ_row["winner_id"]))
    print()
    print(f"  CHAMPION: {champ_name.upper()}")
    print(thick)
    print()


def cmd_train(args):
    print("Loading training data...")

    load_data, FeatureBuilder, predictor_params = TRAINING_PIPELINES[args.pipeline]
    df = load_data(exclude_seasons=args.exclude_season)
    print(f"  {len(df)} matchup rows across seasons {df['season'].min()}–{df['season'].max()}")

    builder = FeatureBuilder()
    X, y = builder.build_from_df(df)

    print("Training XGBoost model...")
    predictor = XGBoostPredictor(params=predictor_params)
    predictor.train(X, y)

    metrics = predictor.evaluate(X, y)
    print(f"  Training accuracy : {metrics['accuracy']:.4f}")
    print(f"  Training log loss : {metrics['log_loss']:.4f}")
    print(f"  Training AUC      : {metrics['auc']:.4f}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    predictor.save(args.output)
    print(f"Model saved to {args.output}")

def cmd_build_field(args):
    print(f"Resolving tournament field for season {args.season} (version: {args.version})...")
    builder = FIELD_BUILDERS[args.version]()
    df = builder.build(args.input_csv, season=args.season)
    print(f"  Resolved {len(df)} teams")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Field saved to {args.output}")


def cmd_simulate(args):
    predictor = XGBoostPredictor()
    predictor.load(args.model)

    simulator = TournamentSimulator(
        predictor=predictor,
        feature_builder=FEATURE_BUILDERS[args.version](),
        scoring_system=SCORING_SYSTEMS[args.scoring](),
        field_loader=FIELD_LOADERS[args.version](),
    )

    print("Simulating bracket...")
    results = simulator.simulate(args.tournament_csv)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Bracket saved to {args.output}")


def cmd_evaluate(args):
    print(f"Loading data for season {args.season}...")
    load_data, FeatureBuilder, _ = TRAINING_PIPELINES[args.pipeline]
    df = load_data()
    season_df = df[df["season"] == args.season].reset_index(drop=True)

    if season_df.empty:
        print(f"No data found for season {args.season}.")
        return

    print(f"  {len(season_df)} matchup rows")

    builder = FeatureBuilder()
    X, y = builder.build_from_df(season_df)

    predictor = XGBoostPredictor()
    predictor.load(args.model)

    # Overall metrics
    metrics = predictor.evaluate(X, y)
    print(f"\nOverall ({len(y)} matchups):")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Log loss : {metrics['log_loss']:.4f}")
    print(f"  AUC      : {metrics['auc']:.4f}")

    # Per-round breakdown
    ROUND_NAMES = {1: "Round 1", 2: "Round 2", 3: "Sweet 16", 4: "Elite 8", 5: "Final Four", 6: "Championship"}
    print(f"\nPer-round accuracy:")
    round_accuracies = {}
    for round_, name in ROUND_NAMES.items():
        mask = season_df["round"] == round_
        if not mask.any():
            continue
        round_metrics = predictor.evaluate(X[mask], y[mask])
        n = mask.sum()
        round_accuracies[round_] = round_metrics["accuracy"]
        print(f"  {name:<14}  accuracy={round_metrics['accuracy']:.4f}  ({n} matchups)")

    # Weighting suggestion: if late rounds are meaningfully weaker than early rounds,
    # sample weights might help shift the model's focus toward high-value games
    if len(round_accuracies) >= 3:
        early = round_accuracies.get(1, round_accuracies[min(round_accuracies)])
        late  = round_accuracies[max(round_accuracies)]
        spread = early - late
        if spread > 0.10:
            print(f"\n  Note: early-round accuracy is {spread:.2f} higher than late-round.")
            print(f"  Consider training with round-based sample weights to improve high-value game predictions.")

    # XGBoost internal feature importance
    print(f"\nFeature importance (XGBoost internal, sorted by gain):")
    print(f"  {'Feature':<22}  {'Gain':>8}  {'Weight':>8}  {'Cover':>8}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*8}  {'-'*8}")
    fi = predictor.feature_importance()
    for _, row in fi.iterrows():
        print(f"  {row['feature']:<22}  {row['gain']:>8.1f}  {row['weight']:>8.0f}  {row['cover']:>8.1f}")

    # Permutation importance — measures real holdout signal
    print(f"\nPermutation importance (log-loss degradation when feature is shuffled):")
    print(f"  {'Feature':<22}  {'Mean':>8}  {'Std':>8}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*8}")
    pi = predictor.permutation_importance(X, y)
    for _, row in pi.iterrows():
        flag = "  <-- low signal" if row["mean"] < 0.001 else ""
        print(f"  {row['feature']:<22}  {row['mean']:>8.4f}  {row['std']:>8.4f}{flag}")


def cmd_view_bracket(args):
    results = pd.read_csv(args.bracket_csv)
    field   = pd.read_csv(args.field_csv)
    _print_bracket(results, field)


def cmd_score(args):
    predicted = pd.read_csv(args.predicted_csv)

    results = load_results()
    actual_season = results[results["season"] == args.season]
    if actual_season.empty:
        print(f"No results found for season {args.season}.")
        return

    actual = set(zip(actual_season["round"].astype(int), actual_season["w_team_id"].astype(int)))

    # Build seed_map from tournament seeds for this season
    seeds = load_seeds()
    season_seeds = seeds[seeds["season"] == args.season]
    seed_map = dict(zip(season_seeds["team_id"].astype(int), season_seeds["seed"].astype(int)))

    # Each pick needs round, winner_id, and loser_id for seed-aware scoring
    picks = []
    for _, r in predicted.iterrows():
        winner_id = int(r["winner_id"])
        team_a_id = int(r["team_a_id"])
        team_b_id = int(r["team_b_id"])
        loser_id = team_b_id if winner_id == team_a_id else team_a_id
        picks.append({"round": int(r["round"]), "winner_id": winner_id, "loser_id": loser_id})

    scorer = SCORING_SYSTEMS[args.scoring]()
    result = scorer.score(picks, actual, seed_map)

    # Compute the perfect bracket score for this season and scoring system
    max_score = sum(
        scorer.get_points(
            int(row["round"]),
            seed_map.get(int(row["w_team_id"]), 0),
            seed_map.get(int(row["l_team_id"]), 0),
        )
        for _, row in actual_season.iterrows()
    )

    ROUND_NAMES = {1: "Round 1", 2: "Round 2", 3: "Sweet 16", 4: "Elite 8", 5: "Final Four", 6: "Championship"}
    print(f"\nBracket Score ({args.scoring.upper()}) — Season {args.season}")
    print("─" * 52)
    for r, name in ROUND_NAMES.items():
        if r not in result["by_round"]:
            continue
        bd = result["by_round"][r]
        print(f"  {name:<14}  {bd['correct']}/{bd['total']}  {bd['points']:>3} pts  (of {bd['possible']})")
    print("─" * 52)
    print(f"  {'TOTAL':<20}  {result['total']} pts  (of {max_score} perfect)")


def main():
    parser = argparse.ArgumentParser(description="March Madness Predictor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # build-field
    bf_parser = subparsers.add_parser("build-field", help="Resolve team names and build a tournament field CSV")
    bf_parser.add_argument("input_csv", help="CSV with columns: team_name, seed, region")
    bf_parser.add_argument("--season", type=int, required=True, help="Tournament season year (e.g. 2026)")
    bf_parser.add_argument("--version", default="basic", choices=list(FIELD_BUILDERS.keys()), help="Field builder version (basic or kenpom)")
    bf_parser.add_argument("--output", default="tournament_field.csv", help="Path to write the resolved field CSV")

    # train
    train_parser = subparsers.add_parser("train", help="Train the model on historical data")
    train_parser.add_argument("--output", default="models/xgb_basic.pkl", help="Path to save the trained model")
    train_parser.add_argument("--pipeline", default="basic", choices=list(TRAINING_PIPELINES.keys()), help="Training pipeline (basic or kenpom)")
    train_parser.add_argument("--exclude-season", type=int, default=None, metavar="YEAR",
                              help="Hold out a season from training (e.g. 2025 to test on last year)")

    # simulate
    sim_parser = subparsers.add_parser("simulate", help="Simulate a tournament bracket")
    sim_parser.add_argument("tournament_csv", help="Resolved tournament field CSV (from build-field)")
    sim_parser.add_argument("--model", default="models/xgb_basic.pkl", help="Path to trained model")
    sim_parser.add_argument("--version", default="basic", choices=list(FEATURE_BUILDERS.keys()), help="Pipeline version (basic or kenpom) — must match the model and field used")
    sim_parser.add_argument("--scoring", default="espn", choices=list(SCORING_SYSTEMS.keys()), help="Scoring system for EV calculation")
    sim_parser.add_argument("--output", default="bracket_prediction.csv", help="Path to write predicted bracket")

    # evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a trained model on a held-out season")
    eval_parser.add_argument("--season", type=int, required=True, metavar="YEAR", help="Season to evaluate on (e.g. 2025)")
    eval_parser.add_argument("--pipeline", default="basic", choices=list(TRAINING_PIPELINES.keys()), help="Training pipeline (basic or kenpom)")
    eval_parser.add_argument("--model", default="models/xgb_basic.pkl", help="Path to trained model")

    # view-bracket
    vb_parser = subparsers.add_parser("view-bracket", help="Display a predicted bracket in the terminal")
    vb_parser.add_argument("bracket_csv", help="Bracket prediction CSV (output of simulate)")
    vb_parser.add_argument("field_csv", help="Tournament field CSV (output of build-field)")

    # score
    score_parser = subparsers.add_parser("score", help="Score a predicted bracket against actual Kaggle results")
    score_parser.add_argument("predicted_csv", help="Bracket prediction CSV (output of simulate)")
    score_parser.add_argument("--season", type=int, required=True, metavar="YEAR", help="Tournament season to score against (e.g. 2025)")
    score_parser.add_argument("--scoring", default="espn", choices=list(SCORING_SYSTEMS.keys()), help="Scoring system to use")

    args = parser.parse_args()

    if args.command == "build-field":
        cmd_build_field(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "simulate":
        cmd_simulate(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "view-bracket":
        cmd_view_bracket(args)
    elif args.command == "score":
        cmd_score(args)


if __name__ == "__main__":
    main()
