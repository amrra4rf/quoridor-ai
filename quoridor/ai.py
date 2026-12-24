import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from quoridor.board import Move, QuoridorBoard
from quoridor.evaluation import DEFAULT_WEIGHTS, WIN_SCORE, EvalWeights, evaluate
from quoridor.transposition import (
    EXACT,
    LOWERBOUND,
    UPPERBOUND,
    TranspositionTable,
    ZobristHasher,
)


class SearchTimeout(Exception):
    pass


@dataclass
class SearchStats:
    move: Move
    nodes: int = 0
    depth_reached: int = 0
    time_ms: float = 0.0
    score: float = 0.0
    tt_hits: int = 0


def _recent_positions_since_wall(board: QuoridorBoard, player: int) -> set:
    """Squares `player` already stood on since the last wall was placed."""
    visited = set()
    # Walk history backward; stop as soon as any wall changed the maze
    p = 1 - board.current_player
    for move, prev_pos, _ in reversed(board.history):
        if move.kind == "wall":
            break
        if p == player:
            visited.add(prev_pos)
        p = 1 - p
    return visited


def _candidate_moves_with_scores(
    board: QuoridorBoard, max_walls: int = 8
) -> List[Tuple[Move, int]]:
    """Generate pawn moves (scored by BFS progress) plus high-impact walls (scored by net BFS gain)."""
    p = board.current_player
    pawn_moves = board.get_legal_pawn_moves(p)
    goal_row = board.goal_rows[p]

    # Immediate win: return only the winning move
    for m in pawn_moves:
        if m.row == goal_row:
            return [(m, 100)]

    my_before = board.shortest_distance(p)
    scored_pawns: List[Tuple[Move, int]] = []
    for m in pawn_moves:
        tok = board.make_move_fast(m)
        my_after = board.shortest_distance(p)
        board.unmake_move_fast(m, tok)
        scored_pawns.append((m, my_before - my_after))

    if board.walls_left[p] <= 0 or max_walls <= 0:
        return scored_pawns

    scored_walls = board.get_relevant_wall_moves_with_gain(p, max_walls=max_walls)
    return scored_pawns + scored_walls


def _candidate_moves(board: QuoridorBoard, max_walls: int = 8) -> List[Move]:
    """Generate pawn moves plus the most relevant wall placements."""
    return [m for m, _ in _candidate_moves_with_scores(board, max_walls=max_walls)]


class BaseAI:
    name: str = "BaseAI"

    def choose_move_with_stats(self, board: QuoridorBoard) -> SearchStats:
        raise NotImplementedError

    def choose_move(self, board: QuoridorBoard) -> Move:
        return self.choose_move_with_stats(board).move


class RandomAI(BaseAI):
    """Easy level (Random): picks a uniformly random legal move."""

    name = "Easy (Random)"

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def choose_move_with_stats(self, board: QuoridorBoard) -> SearchStats:
        t0 = time.perf_counter()
        moves = board.get_legal_moves(board.current_player)
        choice = self._rng.choice(moves)
        return SearchStats(
            move=choice,
            nodes=len(moves),
            depth_reached=1,
            time_ms=(time.perf_counter() - t0) * 1000.0,
        )


class GreedyAI(BaseAI):
    """Easy level: always takes the legal pawn move that minimizes shortest path to goal."""

    name = "Easy (Greedy)"

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def choose_move_with_stats(self, board: QuoridorBoard) -> SearchStats:
        t0 = time.perf_counter()
        p = board.current_player
        pawn_moves = board.get_legal_pawn_moves(p)
        goal_row = board.goal_rows[p]

        best_dist = math.inf
        best_moves: List[Move] = []
        for m in pawn_moves:
            if m.row == goal_row:
                return SearchStats(
                    move=m,
                    nodes=len(pawn_moves),
                    depth_reached=1,
                    time_ms=(time.perf_counter() - t0) * 1000.0,
                )
            token = board.make_move_fast(m)
            d = board.shortest_distance(p)
            board.unmake_move_fast(m, token)
            if d < best_dist:
                best_dist = d
                best_moves = [m]
            elif d == best_dist:
                best_moves.append(m)

        choice = self._rng.choice(best_moves)
        return SearchStats(
            move=choice,
            nodes=len(pawn_moves),
            depth_reached=1,
            time_ms=(time.perf_counter() - t0) * 1000.0,
        )


class MediumAI(BaseAI):
    """Medium level: plain Minimax at fixed depth (default 3), without alpha-beta pruning."""

    name = "Medium (Minimax)"

    def __init__(
        self,
        depth: int = 3,
        weights: EvalWeights = DEFAULT_WEIGHTS,
        max_walls: int = 6,
        seed: Optional[int] = None,
    ) -> None:
        self.depth = max(3, depth)
        self.weights = weights
        self.max_walls = max_walls
        self._rng = random.Random(seed)
        self._nodes = 0

    def _minimax(
        self,
        board: QuoridorBoard,
        depth: int,
        maximizing: bool,
        root_player: int,
        ply: int,
    ) -> float:
        self._nodes += 1
        if depth == 0 or board.is_game_over():
            return evaluate(board, root_player, self.weights, ply)

        moves = _candidate_moves(board, max_walls=self.max_walls)
        if not moves:
            return evaluate(board, root_player, self.weights, ply)

        if maximizing:
            best = -math.inf
            for m in moves:
                token = board.make_move_fast(m)
                val = self._minimax(board, depth - 1, False, root_player, ply + 1)
                board.unmake_move_fast(m, token)
                if val > best:
                    best = val
            return best
        else:
            best = math.inf
            for m in moves:
                token = board.make_move_fast(m)
                val = self._minimax(board, depth - 1, True, root_player, ply + 1)
                board.unmake_move_fast(m, token)
                if val < best:
                    best = val
            return best

    def choose_move_with_stats(self, board: QuoridorBoard) -> SearchStats:
        t0 = time.perf_counter()
        self._nodes = 0
        root_player = board.current_player
        moves = _candidate_moves(board, max_walls=self.max_walls)

        best_moves: List[Move] = [moves[0]]
        best_val = -math.inf
        visited = _recent_positions_since_wall(board, root_player)
        for m in moves:
            token = board.make_move_fast(m)
            val = self._minimax(board, self.depth - 1, False, root_player, 1)
            dist_after = board.shortest_distance(root_player)
            board.unmake_move_fast(m, token)
            if m.kind == "move" and (m.row, m.col) in visited and len(moves) > 1:
                val -= 15.0
            if val <= -WIN_SCORE + 50:
                val -= dist_after * 0.5
            if val > best_val + 1e-6:
                best_val = val
                best_moves = [m]
            elif abs(val - best_val) <= 1e-6:
                best_moves.append(m)

        best_move = self._rng.choice(best_moves)
        return SearchStats(
            move=best_move,
            nodes=self._nodes,
            depth_reached=self.depth,
            time_ms=(time.perf_counter() - t0) * 1000.0,
            score=best_val,
        )


class HardAI(BaseAI):
    """Hard level: Alpha-Beta pruning, Iterative Deepening (2s limit), Move Ordering, and Transposition Table."""

    name = "Hard (Alpha-Beta + ID)"

    def __init__(
        self,
        time_limit: float = 2.0,
        weights: EvalWeights = DEFAULT_WEIGHTS,
        max_walls: int = 8,
        max_depth: int = 14,
        use_move_ordering: bool = True,
        use_tt: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.time_limit = time_limit
        self.weights = weights
        self.max_walls = max_walls
        self.max_depth = max_depth
        self.use_move_ordering = use_move_ordering
        self.use_tt = use_tt
        self._rng = random.Random(seed)

        self._hashers: Dict[Tuple[int, int], ZobristHasher] = {}
        self._tt = TranspositionTable()
        self._killers: Dict[int, List[Move]] = {}
        self._history: Dict[Move, int] = {}
        self._nodes = 0
        self._deadline = 0.0

    def _get_hasher(self, board: QuoridorBoard) -> ZobristHasher:
        max_w = max(20, board.walls_per_player)
        key = (board.size, max_w)
        if key not in self._hashers:
            self._hashers[key] = ZobristHasher(
                size=board.size,
                max_walls=max_w,
            )
        return self._hashers[key]

    def _order_moves(
        self,
        board: QuoridorBoard,
        scored_moves: List[Tuple[Move, int]],
        ply: int,
        tt_move: Optional[Move],
    ) -> List[Move]:
        if not self.use_move_ordering:
            return [m for m, _ in scored_moves]

        p = board.current_player
        opp = 1 - p
        goal_row = board.goal_rows[p]
        opp_r, opp_c = board.pawns[opp]
        killers = self._killers.get(ply, [])

        def priority(item: Tuple[Move, int]) -> float:
            m, gain = item
            if m == tt_move:
                return 100000.0
            if m.kind == "move":
                if m.row == goal_row:
                    return 50000.0
                # True BFS shortest-path progress first, tie-broken by row progress + history
                return gain * 100.0 + 15.0 - abs(m.row - goal_row) * 0.5 + min(30.0, self._history.get(m, 0) * 0.05)
            # Wall move priority: net BFS path gain + killer bonus + history + proximity to opponent
            score = gain * 100.0
            if m in killers:
                score += 45.0
            score += min(40.0, self._history.get(m, 0) * 0.05)
            dist_to_opp = abs(m.row - opp_r) + abs(m.col - opp_c)
            score -= dist_to_opp * 1.5
            return score

        return [m for m, _ in sorted(scored_moves, key=priority, reverse=True)]

    def _record_killer(self, ply: int, move: Move) -> None:
        slots = self._killers.setdefault(ply, [])
        if move not in slots:
            slots.insert(0, move)
            if len(slots) > 2:
                slots.pop()

    def _alphabeta(
        self,
        board: QuoridorBoard,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
        root_player: int,
        ply: int,
        hasher: Optional[ZobristHasher],
    ) -> float:
        self._nodes += 1
        # Check the clock every 16 nodes to stay strictly inside the time budget
        if (self._nodes & 15) == 0 and time.perf_counter() >= self._deadline:
            raise SearchTimeout()

        if depth == 0 or board.is_game_over():
            return evaluate(board, root_player, self.weights, ply)

        alpha_orig = alpha
        beta_orig = beta
        tt_move: Optional[Move] = None
        board_hash = 0

        if self.use_tt and hasher is not None:
            board_hash = hasher.hash_board(board)
            entry = self._tt.lookup(board_hash)
            if entry is not None:
                tt_move = entry.best_move
                # Match remaining-depth parity so tempo_bonus never causes even/odd score drift
                if entry.depth >= depth and ((entry.depth - depth) & 1) == 0:
                    if entry.flag == EXACT:
                        return entry.score
                    if entry.flag == LOWERBOUND:
                        alpha = max(alpha, entry.score)
                    elif entry.flag == UPPERBOUND:
                        beta = min(beta, entry.score)
                    if alpha >= beta:
                        return entry.score

        scored_moves = _candidate_moves_with_scores(board, max_walls=self.max_walls)
        if not scored_moves:
            return evaluate(board, root_player, self.weights, ply)
        moves = self._order_moves(board, scored_moves, ply, tt_move)

        best_move = moves[0]
        if maximizing:
            value = -math.inf
            for m in moves:
                token = board.make_move_fast(m)
                try:
                    child_val = self._alphabeta(
                        board, depth - 1, alpha, beta, False, root_player, ply + 1, hasher
                    )
                finally:
                    board.unmake_move_fast(m, token)
                if child_val > value:
                    value = child_val
                    best_move = m
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    self._history[m] = self._history.get(m, 0) + depth * depth
                    if m.kind == "wall":
                        self._record_killer(ply, m)
                    break
        else:
            value = math.inf
            for m in moves:
                token = board.make_move_fast(m)
                try:
                    child_val = self._alphabeta(
                        board, depth - 1, alpha, beta, True, root_player, ply + 1, hasher
                    )
                finally:
                    board.unmake_move_fast(m, token)
                if child_val < value:
                    value = child_val
                    best_move = m
                if value < beta:
                    beta = value
                if alpha >= beta:
                    self._history[m] = self._history.get(m, 0) + depth * depth
                    if m.kind == "wall":
                        self._record_killer(ply, m)
                    break

        if self.use_tt and hasher is not None:
            if value <= alpha_orig:
                flag = UPPERBOUND
            elif value >= beta_orig:
                flag = LOWERBOUND
            else:
                flag = EXACT
            self._tt.store(board_hash, depth, flag, value, best_move)

        return value

    def _search_root(
        self,
        board: QuoridorBoard,
        depth: int,
        scored_root_moves: List[Tuple[Move, int]],
        root_player: int,
        hasher: Optional[ZobristHasher],
        prev_best: Optional[Move] = None,
    ) -> Tuple[Move, float]:
        ordered = self._order_moves(board, scored_root_moves, 0, prev_best)
        visited = _recent_positions_since_wall(board, root_player)
        # Gentle tie-breaking anti-oscillation penalty (never throws away a tactical advantage)
        rep_penalty = 1.5
        best_move = ordered[0]
        best_score = -math.inf
        alpha = -math.inf
        beta = math.inf

        for m in ordered:
            token = board.make_move_fast(m)
            try:
                val = self._alphabeta(
                    board, depth - 1, alpha, beta, False, root_player, 1, hasher
                )
                dist_after = board.shortest_distance(root_player)
            finally:
                board.unmake_move_fast(m, token)
            if m.kind == "move" and (m.row, m.col) in visited and len(ordered) > 1:
                val -= rep_penalty
            if val <= -WIN_SCORE + 50:
                val -= dist_after * 0.5
            if val > best_score:
                best_score = val
                best_move = m
            if val > alpha:
                alpha = val
        return best_move, best_score

    def search_fixed_depth(self, board: QuoridorBoard, depth: int) -> SearchStats:
        """Run a fixed-depth alpha-beta search (used for pruning benchmarks)."""
        t0 = time.perf_counter()
        self._nodes = 0
        self._killers.clear()
        self._history.clear()
        self._tt.clear()
        self._deadline = t0 + 60.0

        root_player = board.current_player
        hasher = self._get_hasher(board) if self.use_tt else None
        scored_moves = _candidate_moves_with_scores(board, max_walls=self.max_walls)
        best_move, best_score = self._search_root(board, depth, scored_moves, root_player, hasher)

        return SearchStats(
            move=best_move,
            nodes=self._nodes,
            depth_reached=depth,
            time_ms=(time.perf_counter() - t0) * 1000.0,
            score=best_score,
            tt_hits=self._tt.hits,
        )

    def choose_move_with_stats(self, board: QuoridorBoard) -> SearchStats:
        t0 = time.perf_counter()
        # Keep a 75 ms safety margin so the move stays strictly inside time_limit even under CPU load
        margin = 0.075 if self.time_limit >= 0.25 else min(0.03, self.time_limit * 0.25)
        self._deadline = t0 + max(0.01, self.time_limit - margin)
        self._nodes = 0
        self._killers.clear()
        self._history.clear()
        self._tt.clear()

        root_player = board.current_player
        hasher = self._get_hasher(board) if self.use_tt else None
        scored_root_moves = _candidate_moves_with_scores(board, max_walls=self.max_walls)
        self._rng.shuffle(scored_root_moves)

        if len(scored_root_moves) == 1:
            return SearchStats(
                move=scored_root_moves[0][0],
                nodes=1,
                depth_reached=1,
                time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        best_move = scored_root_moves[0][0]
        best_score = -math.inf
        completed_depth = 0
        depth_cap = 8 if (board.walls_left[0] == 0 and board.walls_left[1] == 0) else self.max_depth

        for depth in range(1, depth_cap + 1):
            if time.perf_counter() >= self._deadline:
                break
            try:
                iter_best_move, iter_best_score = self._search_root(
                    board,
                    depth,
                    scored_root_moves,
                    root_player,
                    hasher,
                    prev_best=best_move if completed_depth > 0 else None,
                )
                best_move = iter_best_move
                best_score = iter_best_score
                completed_depth = depth
                if abs(best_score) >= WIN_SCORE - 50:
                    break
            except SearchTimeout:
                break

        return SearchStats(
            move=best_move,
            nodes=self._nodes,
            depth_reached=completed_depth,
            time_ms=(time.perf_counter() - t0) * 1000.0,
            score=best_score,
            tt_hits=self._tt.hits,
        )


def create_ai(level: str, time_limit: float = 2.0) -> BaseAI:
    key = level.strip().lower()
    if key in ("random", "easy (random)"):
        return RandomAI()
    if key in ("easy", "greedy", "easy (greedy)"):
        return GreedyAI()
    if key in ("medium", "medium (minimax)"):
        return MediumAI(depth=3)
    if key in ("hard", "hard (alpha-beta + id)"):
        return HardAI(time_limit=time_limit)
    raise ValueError(f"Unknown AI level: {level}")
