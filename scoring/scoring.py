"""
Bracket scoring system.

Grades a predicted bracket against actual results.
The BaseScoringSystem interface allows swapping in different scoring rules.

Each scoring system must implement:
    get_points(round_, winner_seed, loser_seed) — returns points for a single
        correct pick. Round-only systems (ESPN) ignore the seed arguments;
        upset-bonus systems (Yahoo, future) use the seed diff.
    score(predicted, actual, seed_map) — grades a full bracket against actual
        tournament results.
"""


class BaseScoringSystem:
    """Interface for all scoring systems."""

    def get_points(self, round_: int, winner_seed: int, loser_seed: int) -> float:
        """
        Return the point value for a correct pick in the given matchup.

        Args:
            round_:      Tournament round (1–6).
            winner_seed: Seed of the winning team.
            loser_seed:  Seed of the losing team.
        """
        raise NotImplementedError

    def score(self, predicted: list[dict], actual: set, seed_map: dict[int, int]) -> dict:
        """
        Score predicted results against actual results.

        Args:
            predicted: list of dicts, each with keys:
                         round (int), winner_id (int), loser_id (int)
            actual:    set of (round, winner_id) tuples
            seed_map:  {team_id: seed} lookup for all teams
        """
        raise NotImplementedError


def _score(scoring_system: "BaseScoringSystem", predicted: list[dict], actual: set, seed_map: dict[int, int]) -> dict:
    """
    Shared scoring logic.

    Args:
        scoring_system: the scoring system to use for point calculation
        predicted: list of dicts with keys 'round', 'winner_id', 'loser_id'
        actual: set of (round, winner_id) tuples — a team appears here if it
                won any game in that round, regardless of opponent
        seed_map: {team_id: seed} for all tournament teams

    Returns:
        dict with:
            total     — total points earned
            by_round  — dict mapping round → {correct, total, points, possible}
    """
    by_round = {}
    for pick in predicted:
        r = int(pick["round"])
        winner_seed = seed_map.get(int(pick["winner_id"]), 0)
        loser_seed = seed_map.get(int(pick["loser_id"]), 0)
        pts = scoring_system.get_points(r, winner_seed, loser_seed)
        if r not in by_round:
            by_round[r] = {"correct": 0, "total": 0, "points": 0, "possible": 0}
        by_round[r]["total"] += 1
        by_round[r]["possible"] += pts
        if (r, int(pick["winner_id"])) in actual:
            by_round[r]["correct"] += 1
            by_round[r]["points"] += pts
    return {"total": sum(v["points"] for v in by_round.values()), "by_round": by_round}


class ESPNScoring(BaseScoringSystem):
    """
    ESPN standard scoring:
      Round 1: 1 pt, Round 2: 2 pts, Sweet 16: 4 pts,
      Elite 8: 8 pts, Final Four: 16 pts, Championship: 32 pts

    Points depend only on the round — seed arguments are ignored.
    """

    POINTS_BY_ROUND = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16, 6: 32}

    def get_points(self, round_: int, winner_seed: int, loser_seed: int) -> float:
        return self.POINTS_BY_ROUND[round_]

    def score(self, predicted: list[dict], actual: set, seed_map: dict[int, int]) -> dict:
        return _score(self, predicted, actual, seed_map)

class YahooUpsetScoring(BaseScoringSystem): 

    POINTS_BY_ROUND = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16, 6: 32}

    def get_points(self, round_, winner_seed, loser_seed):
        
        base = self.POINTS_BY_ROUND[round_]

        # took upset 
        if winner_seed > loser_seed: 
            if round_ in {1,2,3}: 
                # in first three rounds 2x multipler
                return base + (abs(winner_seed-loser_seed)*2) 
            else: 
                # in 4-6 1x multipler 
                return base + abs(winner_seed-loser_seed)
            
        # did not pick upset return base 
        return base  
    
    def score(self, predicted: list[dict], actual: set, seed_map: dict[int, int]) -> dict:
        return _score(self, predicted, actual, seed_map)