import random
from dataclasses import dataclass
from typing import Dict, Optional

from quoridor.board import Move, QuoridorBoard

EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2


@dataclass
class TTEntry:
    depth: int
    flag: int
    score: float
    best_move: Optional[Move]


class ZobristHasher:
    """Deterministic Zobrist hash generator for QuoridorBoard states."""

    def __init__(self, size: int = 9, max_walls: int = 20, seed: int = 472) -> None:
        self.size = size
        self.max_walls = max_walls
        rng = random.Random(seed)
        bits = 64

        self.pawn_keys = [
            [[rng.getrandbits(bits) for _ in range(size)] for _ in range(size)]
            for _ in range(2)
        ]
        w_dim = size - 1
        self.h_wall_keys = [[rng.getrandbits(bits) for _ in range(w_dim)] for _ in range(w_dim)]
        self.v_wall_keys = [[rng.getrandbits(bits) for _ in range(w_dim)] for _ in range(w_dim)]
        self.walls_left_keys = [
            [rng.getrandbits(bits) for _ in range(max_walls + 1)]
            for _ in range(2)
        ]
        self.turn_key = rng.getrandbits(bits)

    def hash_board(self, board: QuoridorBoard) -> int:
        h = 0
        for p in (0, 1):
            r, c = board.pawns[p]
            h ^= self.pawn_keys[p][r][c]
            wl = min(board.walls_left[p], self.max_walls)
            h ^= self.walls_left_keys[p][wl]

        for orient, r, c, _ in board.placed_walls:
            if orient == "H":
                h ^= self.h_wall_keys[r][c]
            else:
                h ^= self.v_wall_keys[r][c]

        if board.current_player == 1:
            h ^= self.turn_key
        return h


class TranspositionTable:
    """Bounded transposition table keyed by 64-bit Zobrist hashes."""

    def __init__(self, max_entries: int = 150000) -> None:
        self.max_entries = max_entries
        self._table: Dict[int, TTEntry] = {}
        self.hits = 0

    def clear(self) -> None:
        self._table.clear()
        self.hits = 0

    def lookup(self, key: int) -> Optional[TTEntry]:
        entry = self._table.get(key)
        if entry is not None:
            self.hits += 1
        return entry

    def store(
        self,
        key: int,
        depth: int,
        flag: int,
        score: float,
        best_move: Optional[Move],
    ) -> None:
        existing = self._table.get(key)
        if existing is not None and existing.depth > depth:
            return
        if len(self._table) >= self.max_entries and key not in self._table:
            # Drop roughly a quarter of older entries to keep memory bounded
            drop_count = self.max_entries // 4
            for old_key in list(self._table.keys())[:drop_count]:
                del self._table[old_key]
        self._table[key] = TTEntry(depth=depth, flag=flag, score=score, best_move=best_move)
