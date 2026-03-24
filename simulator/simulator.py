"""
Tournament simulator.

The bracket is represented as an ordered list of teams per region.
Each round, adjacent pairs play and the winners advance — the list halves
every round until one team remains per region, then regions combine for
the Final Four and Championship.

Bracket seed order within any region (fixed by NCAA rules every year):
    [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]

    Round 1:  pos 0 vs 1, pos 2 vs 3, pos 4 vs 5 ...  (8 games)
    Round 2:  winners of (0,1) vs (2,3), (4,5) vs (6,7) ...  (4 games)
    Sweet 16: winners of (0-3) vs (4-7), (8-11) vs (12-15) ...  (2 games)
    Elite 8:  region final  (1 game)
    Final 4:  W winner vs X winner, Y winner vs Z winner
    Championship

EV Decision Layer
-----------------
Picks are made by maximizing expected points across all remaining rounds,
not just the current game. For each matchup, the simulator computes the full
probability distribution over every possible future opponent a team could face
(_advance_probs), then weights each round's win probability by how likely each
opponent is to actually be there (_compute_ev). This is an exact calculation —
not an approximation — of the expected points a team earns from the current
round onward given the current bracket state.

    EV(team, round r) =
        Σ_r  P(survive to round r)  ×  E_opp[P(beat opp at round r)]  ×  V(r)

    where  E_opp[P(beat opp)] = Σ_j  P(opp_j reaches round r)  ×  P(team beats opp_j)

Both teams in a matchup share the same future opponent distributions, so
_advance_probs is computed once per sub-bracket group and reused for both.
"""

import math
import pandas as pd
from predictor.predictor import BasePredictor
from features.features import BaseFeatureBuilder
from scoring.scoring import BaseScoringSystem
from simulator.field import BaseTournamentFieldLoader


# The fixed bracket order within any region — never changes year to year.
BRACKET_SEED_ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]

# Which regions face each other in the Final Four (fixed by NCAA bracket format).
FINAL_FOUR_PAIRINGS = [("W", "X"), ("Y", "Z")]


class TournamentSimulator:

    def __init__(
        self,
        predictor: BasePredictor,
        feature_builder: BaseFeatureBuilder,
        scoring_system: BaseScoringSystem,
        field_loader: BaseTournamentFieldLoader,
    ):
        self.predictor = predictor
        self.feature_builder = feature_builder
        self.scoring_system = scoring_system
        self.field_loader = field_loader

    def simulate(self, csv_path: str) -> pd.DataFrame:
        """
        Load the tournament field and simulate a full bracket.

        Returns a DataFrame of all predicted matchups:
            round, region, team_a_id, team_b_id, winner_id, win_prob, ev_a, ev_b
        """
        field = self.field_loader.load(csv_path)
        bracket = self._build_bracket(field)
        results = self._simulate_bracket(bracket, field)
        return results

    def _build_bracket(self, field: pd.DataFrame) -> dict[str, list[int]]:
        """
        Build the initial bracket from the tournament field.

        Returns a dict mapping region → ordered list of 16 team_ids.
        The order follows BRACKET_SEED_ORDER so that adjacent pairs
        play each other in Round 1 and winners advance correctly.

        Example:
            {
                "W": [team_id_seed1, team_id_seed16, team_id_seed8, ...],
                "X": [...],
                ...
            }
        """
        bracket = {}
        for region in field["region"].unique():
            region_df = field[field["region"] == region].set_index("seed")
            bracket[region] = [int(region_df.loc[seed, "team_id"]) for seed in BRACKET_SEED_ORDER]
        return bracket

    def _simulate_bracket(
        self, bracket: dict[str, list[int]], field: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Simulate the full bracket round by round.

        Rounds 1–4: within each region, adjacent pairs play, winners advance.
        Round 5 (Final Four): W vs X, Y vs Z.
        Round 6 (Championship): Final Four winners play.

        For each game, picks the team with higher EV using _pick_winner().
        Returns a DataFrame of all matchup results.
        """
        results = []

        # current tracks survivors per region — halves every round
        current = {region: list(teams) for region, teams in bracket.items()}
        all_regions = list(bracket.keys())

        # Build paired-region lookup from FINAL_FOUR_PAIRINGS
        paired_region = {}
        for r1, r2 in FINAL_FOUR_PAIRINGS:
            paired_region[r1] = r2
            paired_region[r2] = r1

        # ── Rounds 1–4: simulate within each region ──────────────────────────
        for round_ in range(1, 5):
            next_current = {}

            for region, teams in current.items():
                n = len(teams)
                winners = []

                for i in range(0, n, 2):
                    team_a, team_b = teams[i], teams[i + 1]

                    # Intra-region future candidate groups.
                    # Each iteration doubles the group size to cover
                    # the adjacent sub-bracket at each future round.
                    future_groups = []
                    group_size = 2
                    while True:
                        block_size = group_size * 2
                        block_start = (i // block_size) * block_size
                        other_start = (
                            block_start + group_size
                            if i % block_size < group_size
                            else block_start
                        )
                        if other_start + group_size <= n:
                            future_groups.append(teams[other_start: other_start + group_size])
                            group_size *= 2
                        else:
                            break

                    # R5 candidate pool: all current survivors in the paired region
                    future_groups.append(list(current[paired_region[region]]))

                    # R6 candidate pool: survivors from the other Final Four pairing
                    other_regions = [r for r in all_regions if r != region and r != paired_region[region]]
                    future_groups.append([t for r in other_regions for t in current[r]])

                    winner, ev_a, ev_b = self._pick_winner(team_a, team_b, round_, future_groups, field)
                    winners.append(winner)
                    results.append({
                        "round": round_,
                        "region": region,
                        "team_a_id": team_a,
                        "team_b_id": team_b,
                        "winner_id": winner,
                        "ev_a": round(ev_a, 4),
                        "ev_b": round(ev_b, 4),
                    })

                next_current[region] = winners
            current = next_current

        # ── Round 5: Final Four ───────────────────────────────────────────────
        # current now has 1 team per region (Elite 8 winners)
        final_four_winners = {}
        for region_a, region_b in FINAL_FOUR_PAIRINGS:
            team_a = current[region_a][0]
            team_b = current[region_b][0]

            # R6 candidates: the other pairing's two Elite 8 winners
            other_pairing = [p for p in FINAL_FOUR_PAIRINGS if p != (region_a, region_b)][0]
            r6_candidates = [current[other_pairing[0]][0], current[other_pairing[1]][0]]

            winner, ev_a, ev_b = self._pick_winner(team_a, team_b, 5, [r6_candidates], field)
            final_four_winners[(region_a, region_b)] = winner
            results.append({
                "round": 5,
                "region": f"{region_a}/{region_b}",
                "team_a_id": team_a,
                "team_b_id": team_b,
                "winner_id": winner,
                "ev_a": round(ev_a, 4),
                "ev_b": round(ev_b, 4),
            })

        # ── Round 6: Championship ─────────────────────────────────────────────
        pairing_keys = list(final_four_winners.keys())
        team_a = final_four_winners[pairing_keys[0]]
        team_b = final_four_winners[pairing_keys[1]]

        winner, ev_a, ev_b = self._pick_winner(team_a, team_b, 6, [], field)
        results.append({
            "round": 6,
            "region": "Championship",
            "team_a_id": team_a,
            "team_b_id": team_b,
            "winner_id": winner,
            "ev_a": round(ev_a, 4),
            "ev_b": round(ev_b, 4),
        })

        results_df = pd.DataFrame(results)

        # ── Second pass: R1 upset correction for upset-bonus scoring ────────
        # Under upset-bonus scoring (e.g. Yahoo), the full-path EV inflates
        # favorites who don't advance deep with phantom future-round points.
        # Recompute R1 using single-round EV so the large upset bonuses are
        # properly weighted against the favorite's flat base points.
        # Only R1 is recomputed — matchups are fixed by the bracket so no
        # cascade occurs.
        if self._has_upset_bonus():
            results_df = self._recompute_round1(results_df, field)

        return results_df

    def _has_upset_bonus(self) -> bool:
        """Check if the scoring system awards extra points for upsets."""
        return self.scoring_system.get_points(1, 12, 5) != self.scoring_system.get_points(1, 5, 12)

    def _recompute_round1(
        self, results: pd.DataFrame, field: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Recompute Round 1 picks for dead-end favorites only.

        A "dead-end favorite" is a team the model picks to win R1 but then
        eliminates in R2.  Since the bracket doesn't advance them past R2,
        their full-path EV is inflated with phantom future-round points.
        For these games only, compare single-round EV:

            EV_favorite = P(fav wins) × base_points
            EV_underdog = P(dog wins) × upset_bonus_points

        If the upset has higher single-round EV, the R1 pick is flipped.
        Games where the R1 winner advances to R3+ are left unchanged —
        the full-path EV is doing real work there.
        """
        seed_map = field.set_index("team_id")["seed"]

        # Build set of R1 winners who lose in R2
        r1_winners = set(results.loc[results["round"] == 1, "winner_id"].astype(int))
        r2_winners = set(results.loc[results["round"] == 2, "winner_id"].astype(int))
        dead_end_teams = r1_winners - r2_winners

        r1_mask = results["round"] == 1
        for idx in results[r1_mask].index:
            row = results.loc[idx]
            r1_winner = int(row["winner_id"])

            # Only re-evaluate games where the winner is a dead-end
            if r1_winner not in dead_end_teams:
                continue

            team_a = int(row["team_a_id"])
            team_b = int(row["team_b_id"])

            wp_a = self._win_prob(team_a, team_b, 1, field)
            wp_b = 1.0 - wp_a

            seed_a = int(seed_map[team_a])
            seed_b = int(seed_map[team_b])

            # Points each team earns if they win this round
            pts_a = self.scoring_system.get_points(1, seed_a, seed_b)
            pts_b = self.scoring_system.get_points(1, seed_b, seed_a)

            ev_a = wp_a * pts_a
            ev_b = wp_b * pts_b

            winner = team_a if ev_a >= ev_b else team_b
            results.at[idx, "winner_id"] = winner
            results.at[idx, "ev_a"] = round(ev_a, 4)
            results.at[idx, "ev_b"] = round(ev_b, 4)

        return results

    def _pick_winner(
        self,
        team_a_id: int,
        team_b_id: int,
        round_: int,
        future_candidate_groups: list[list[int]],
        field: pd.DataFrame,
    ) -> tuple[int, float, float]:
        """
        Pick the winner of a matchup by comparing expected value.

        Both teams are in the same bracket slot so they face the same future
        opponent pool — only their probability of beating each possible opponent
        differs. We compute the full opponent distribution once and evaluate
        EV for both teams against it.

        Args:
            team_a_id:               First team.
            team_b_id:               Second team (direct opponent this round).
            round_:                  Current round number (1–6).
            future_candidate_groups: List of candidate pools for future rounds,
                                     in order. Each pool is passed to
                                     _advance_probs to get a full probability
                                     distribution over who wins that sub-bracket.
            field:                   Full tournament field DataFrame.

        Returns:
            (winner_id, ev_a, ev_b)
        """
        # Compute the full probability distribution over who wins each future
        # sub-bracket. Each distribution is {team_id: P(that team wins)}.
        future_dists = [
            self._advance_probs(group, field, round_)
            for group in future_candidate_groups
        ]

        # Direct opponent this round is certain; future rounds are distributions.
        opponent_dists_a = [{team_b_id: 1.0}] + future_dists
        opponent_dists_b = [{team_a_id: 1.0}] + future_dists

        ev_a = self._compute_ev(team_a_id, opponent_dists_a, round_, field)
        ev_b = self._compute_ev(team_b_id, opponent_dists_b, round_, field)

        winner = team_a_id if ev_a >= ev_b else team_b_id
        return winner, ev_a, ev_b

    def _compute_ev(
        self,
        team_id: int,
        opponent_dists: list[dict[int, float]],
        starting_round: int,
        field: pd.DataFrame,
    ) -> float:
        """
        Compute total expected points for a team across all remaining rounds.

        For each round, the expected win probability is the weighted average
        over all possible opponents in that round's distribution. Points are
        computed per opponent because scoring systems may award different
        points depending on the matchup (e.g. upset bonuses).

        Args:
            team_id:         The team being evaluated.
            opponent_dists:  Ordered list of opponent distributions per round,
                             starting at starting_round. Each distribution is
                             {team_id: probability}.
            starting_round:  Round number of the first game (1–6).
            field:           Tournament field DataFrame.

        Returns:
            Sum of P(survive to round r) * E[P(win round r) * V(r, matchup)].
        """
        seed_map = field.set_index("team_id")["seed"]
        team_seed = int(seed_map[team_id])

        ev = 0.0
        survival_prob = 1.0

        for i, opp_dist in enumerate(opponent_dists):
            round_ = starting_round + i
            round_ev = 0.0
            round_win_prob = 0.0
            for opp_id, opp_prob in opp_dist.items():
                wp = self._win_prob(team_id, opp_id, round_, field)
                opp_seed = int(seed_map[opp_id])
                pts = self.scoring_system.get_points(round_, team_seed, opp_seed)
                round_ev += opp_prob * wp * pts
                round_win_prob += opp_prob * wp
            ev += survival_prob * round_ev
            survival_prob *= round_win_prob

        return ev

    def _win_prob(
        self,
        team_a_id: int,
        team_b_id: int,
        round_: int,
        field: pd.DataFrame,
    ) -> float:
        """Return P(team_a beats team_b) from the predictor."""
        features = self.feature_builder.build_matchup(round_, team_a_id, team_b_id, field)
        return self.predictor.predict_proba(features)

    def _advance_probs(
        self, candidates: list[int], field: pd.DataFrame, round_: int
    ) -> dict[int, float]:
        """
        Given a list of teams competing in a sub-bracket starting at round_,
        return the full probability distribution over who wins: {team_id: P(win)}.

        Splits the candidates into left and right halves, recurses on each,
        then computes the cross-product of probabilities for the final game
        between the two sub-bracket winners.

        The two halves play concurrently at round_, so the final game between
        their winners is at round_ + log2(len(candidates) / 2).
        """
        if len(candidates) == 1:
            return {candidates[0]: 1.0}

        half = len(candidates) // 2
        left_probs  = self._advance_probs(candidates[:half], field, round_)
        right_probs = self._advance_probs(candidates[half:], field, round_)
        final_round = round_ + int(math.log2(half))

        result: dict[int, float] = {}
        for left_team, lp in left_probs.items():
            for right_team, rp in right_probs.items():
                p = self._win_prob(left_team, right_team, final_round, field)
                result[left_team]  = result.get(left_team,  0.0) + lp * rp * p
                result[right_team] = result.get(right_team, 0.0) + lp * rp * (1.0 - p)

        return result
