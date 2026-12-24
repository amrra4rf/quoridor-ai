from dataclasses import dataclass
from pathlib import Path
import sys

if __package__ in (None, ""):
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

from quoridor.board import QuoridorBoard

WIN_SCORE = 10000.0


@dataclass(frozen=True)
class EvalWeights:
    path_diff: float = 10.0
    wall_diff: float = 2.2
    mobility_diff: float = 0.6
    center_control: float = 0.25
    tempo_bonus: float = 3.5


DEFAULT_WEIGHTS = EvalWeights()


def evaluate(
    board: QuoridorBoard,
    player: int,
    weights: EvalWeights = DEFAULT_WEIGHTS,
    ply: int = 0,
) -> float:
    """Evaluate board state from `player`'s perspective. Higher is better."""
    opp = 1 - player

    if board.winner == player:
        return WIN_SCORE - ply
    if board.winner == opp:
        return -WIN_SCORE + ply

    my_dist = board.shortest_distance(player)
    opp_dist = board.shortest_distance(opp)

    if my_dist == 0:
        return WIN_SCORE - ply
    if opp_dist == 0:
        return -WIN_SCORE + ply

    # Primary feature: race lead in shortest-path steps
    score = weights.path_diff * (opp_dist - my_dist)

    # Wall reserve advantage, tapered when the player is almost at the goal
    wall_scale = 1.0 if my_dist > 2 else 0.4
    score += weights.wall_diff * wall_scale * (board.walls_left[player] - board.walls_left[opp])

    # Mobility difference rewards jump access and open corridors
    my_mob = board.count_legal_pawn_moves(player)
    opp_mob = board.count_legal_pawn_moves(opp)
    score += weights.mobility_diff * (my_mob - opp_mob)

    # Mild center-column preference so the pawn avoids getting pinned to a border
    center = board.size // 2
    my_center_offset = abs(board.pawns[player][1] - center)
    opp_center_offset = abs(board.pawns[opp][1] - center)
    score += weights.center_control * (opp_center_offset - my_center_offset)

    # Tempo bonus: moving next matters when the race is tight
    if board.current_player == player:
        score += weights.tempo_bonus
    else:
        score -= weights.tempo_bonus

    return score


if __name__ == "__main__":
    board = QuoridorBoard(size=9, walls_per_player=10)
    print("Default EvalWeights:", DEFAULT_WEIGHTS)
    print(f"Initial board P0 shortest dist: {board.shortest_distance(0)}, P1 shortest dist: {board.shortest_distance(1)}")
    print(f"Initial score (P0 perspective): {evaluate(board, 0):.2f}")
    print(f"Initial score (P1 perspective): {evaluate(board, 1):.2f}")
    print("\nTo run the full AI evaluation suite, run:")
    print("  python experiments/run_experiments.py")
