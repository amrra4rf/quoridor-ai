from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from quoridor.pathfinding import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    has_path,
    shortest_path,
    shortest_path_length,
)

# Move representation:
#   kind == "move": (row, col) destination square
#   kind == "wall": (row, col) top-left intersection, orientation in ("H", "V")
@dataclass(frozen=True)
class Move:
    kind: str
    row: int
    col: int
    orientation: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "row": self.row,
            "col": self.col,
            "orientation": self.orientation,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Move":
        return cls(
            kind=data["kind"],
            row=int(data["row"]),
            col=int(data["col"]),
            orientation=data.get("orientation"),
        )

    def label(self) -> str:
        if self.kind == "move":
            return f"Move ({self.row}, {self.col})"
        return f"Wall {self.orientation} ({self.row}, {self.col})"


class QuoridorBoard:
    """Two-player Quoridor game state with in-place make/unmake for search and full undo/redo."""

    def __init__(self, size: int = 9, walls_per_player: int = 10) -> None:
        if size < 5 or size % 2 == 0:
            raise ValueError("Board size must be an odd integer >= 5.")
        if walls_per_player < 0:
            raise ValueError("Walls per player must be non-negative.")

        self.size = size
        self.walls_per_player = walls_per_player
        self.goal_rows = (size - 1, 0)
        self.reset()

    def reset(self) -> None:
        mid = self.size // 2
        self.pawns: List[Tuple[int, int]] = [(0, mid), (self.size - 1, mid)]
        self.walls_left: List[int] = [self.walls_per_player, self.walls_per_player]
        self.current_player: int = 0
        self.winner: Optional[int] = None

        w_dim = self.size - 1
        self.h_walls: List[List[bool]] = [[False] * w_dim for _ in range(w_dim)]
        self.v_walls: List[List[bool]] = [[False] * w_dim for _ in range(w_dim)]
        self.placed_walls: List[Tuple[str, int, int, int]] = []  # (orientation, r, c, player)

        # Flat per-cell direction bitmask; outer board edges are permanently blocked.
        self.blocked: List[int] = [0] * (self.size * self.size)
        for r in range(self.size):
            for c in range(self.size):
                mask = 0
                if r == 0:
                    mask |= UP
                if r == self.size - 1:
                    mask |= DOWN
                if c == 0:
                    mask |= LEFT
                if c == self.size - 1:
                    mask |= RIGHT
                self.blocked[r * self.size + c] = mask

        # History stacks for GUI undo/redo
        self.history: List[Tuple[Move, Tuple[int, int], Optional[int]]] = []
        self.redo_stack: List[Move] = []

    def clone(self) -> "QuoridorBoard":
        copy_board = QuoridorBoard(self.size, self.walls_per_player)
        copy_board.pawns = list(self.pawns)
        copy_board.walls_left = list(self.walls_left)
        copy_board.current_player = self.current_player
        copy_board.winner = self.winner
        copy_board.h_walls = [row[:] for row in self.h_walls]
        copy_board.v_walls = [row[:] for row in self.v_walls]
        copy_board.placed_walls = list(self.placed_walls)
        copy_board.blocked = self.blocked[:]
        copy_board.history = list(self.history)
        copy_board.redo_stack = list(self.redo_stack)
        return copy_board

    def is_game_over(self) -> bool:
        return self.winner is not None

    def get_legal_pawn_moves(self, player: Optional[int] = None) -> List[Move]:
        if player is None:
            player = self.current_player

        r, c = self.pawns[player]
        opp_r, opp_c = self.pawns[1 - player]
        size = self.size
        blocked = self.blocked
        idx = r * size + c
        b = blocked[idx]

        moves: List[Move] = []
        directions = (
            (-1, 0, UP, ((-1, 0), (0, -1, LEFT), (0, 1, RIGHT))),
            (1, 0, DOWN, ((1, 0), (0, -1, LEFT), (0, 1, RIGHT))),
            (0, -1, LEFT, ((0, -1), (-1, 0, UP), (1, 0, DOWN))),
            (0, 1, RIGHT, ((0, 1), (-1, 0, UP), (1, 0, DOWN))),
        )

        for dr, dc, bit, jump_info in directions:
            if b & bit:
                continue
            nr, nc = r + dr, c + dc
            if nr == opp_r and nc == opp_c:
                opp_idx = opp_r * size + opp_c
                opp_b = blocked[opp_idx]
                if not (opp_b & bit):
                    moves.append(Move("move", opp_r + dr, opp_c + dc))
                else:
                    # Straight jump is blocked by wall or board edge; try diagonal sidesteps.
                    for sdr, sdc, sbit in jump_info[1:]:
                        if not (opp_b & sbit):
                            moves.append(Move("move", opp_r + sdr, opp_c + sdc))
            else:
                moves.append(Move("move", nr, nc))

        return moves

    def count_legal_pawn_moves(self, player: Optional[int] = None) -> int:
        """Fast mobility count without allocating Move objects (used in evaluation)."""
        if player is None:
            player = self.current_player
        r, c = self.pawns[player]
        opp_r, opp_c = self.pawns[1 - player]
        size = self.size
        blocked = self.blocked
        b = blocked[r * size + c]
        count = 0

        if not (b & UP):
            if r - 1 == opp_r and c == opp_c:
                ob = blocked[opp_r * size + opp_c]
                if not (ob & UP):
                    count += 1
                else:
                    if not (ob & LEFT):
                        count += 1
                    if not (ob & RIGHT):
                        count += 1
            else:
                count += 1
        if not (b & DOWN):
            if r + 1 == opp_r and c == opp_c:
                ob = blocked[opp_r * size + opp_c]
                if not (ob & DOWN):
                    count += 1
                else:
                    if not (ob & LEFT):
                        count += 1
                    if not (ob & RIGHT):
                        count += 1
            else:
                count += 1
        if not (b & LEFT):
            if r == opp_r and c - 1 == opp_c:
                ob = blocked[opp_r * size + opp_c]
                if not (ob & LEFT):
                    count += 1
                else:
                    if not (ob & UP):
                        count += 1
                    if not (ob & DOWN):
                        count += 1
            else:
                count += 1
        if not (b & RIGHT):
            if r == opp_r and c + 1 == opp_c:
                ob = blocked[opp_r * size + opp_c]
                if not (ob & RIGHT):
                    count += 1
                else:
                    if not (ob & UP):
                        count += 1
                    if not (ob & DOWN):
                        count += 1
            else:
                count += 1
        return count

    def _set_wall_bits(self, orientation: str, r: int, c: int, place: bool) -> None:
        size = self.size
        blocked = self.blocked
        i00 = r * size + c
        pairs = (
            ((i00, DOWN), (i00 + size, UP), (i00 + 1, DOWN), (i00 + size + 1, UP))
            if orientation == "H"
            else ((i00, RIGHT), (i00 + 1, LEFT), (i00 + size, RIGHT), (i00 + size + 1, LEFT))
        )
        for idx, bit in pairs:
            blocked[idx] = (blocked[idx] | bit) if place else (blocked[idx] & ~bit)

    def wall_geometry_valid(self, orientation: str, r: int, c: int) -> bool:
        """Check bounds, overlap, and crossing without running BFS."""
        w_dim = self.size - 1
        if r < 0 or r >= w_dim or c < 0 or c >= w_dim:
            return False

        if orientation == "H":
            if self.h_walls[r][c] or self.v_walls[r][c]:
                return False
            if c > 0 and self.h_walls[r][c - 1]:
                return False
            if c + 1 < w_dim and self.h_walls[r][c + 1]:
                return False
            return True

        if orientation == "V":
            if self.v_walls[r][c] or self.h_walls[r][c]:
                return False
            if r > 0 and self.v_walls[r - 1][c]:
                return False
            if r + 1 < w_dim and self.v_walls[r + 1][c]:
                return False
            return True

        return False

    def validate_wall(
        self, orientation: str, r: int, c: int, player: Optional[int] = None
    ) -> Tuple[bool, str]:
        """Validate wall placement and return (is_valid, reason)."""
        if player is None:
            player = self.current_player

        if self.walls_left[player] <= 0:
            return False, "No walls remaining."

        if not self.wall_geometry_valid(orientation, r, c):
            return False, "Wall overlaps or crosses an existing wall."

        # Temporarily apply bits to check the path rule for both players.
        self._set_wall_bits(orientation, r, c, True)
        p0_ok = has_path(self.size, self.blocked, self.pawns[0], self.goal_rows[0])
        p1_ok = p0_ok and has_path(self.size, self.blocked, self.pawns[1], self.goal_rows[1])
        self._set_wall_bits(orientation, r, c, False)

        if not p1_ok:
            return False, "Illegal wall: blocks a player's path to the goal."

        return True, ""

    def is_valid_wall(self, orientation: str, r: int, c: int, player: Optional[int] = None) -> bool:
        valid, _ = self.validate_wall(orientation, r, c, player)
        return valid

    def get_all_legal_walls(self, player: Optional[int] = None) -> List[Move]:
        if player is None:
            player = self.current_player
        if self.walls_left[player] <= 0:
            return []

        w_dim = self.size - 1
        walls: List[Move] = []
        for r in range(w_dim):
            for c in range(w_dim):
                if self.is_valid_wall("H", r, c, player):
                    walls.append(Move("wall", r, c, "H"))
                if self.is_valid_wall("V", r, c, player):
                    walls.append(Move("wall", r, c, "V"))
        return walls

    def get_relevant_wall_moves_with_gain(
        self, player: Optional[int] = None, max_walls: int = 8
    ) -> List[Tuple[Move, int]]:
        """Return legal high-impact wall placements paired with net BFS path gain.

        Focuses on walls that cut the opponent's shortest path (plus immediate
        tactical extensions), validates the path rule via BFS, and ranks walls by
        net shortest-path gain: (opp_dist_after - opp_dist_before) - (my_dist_after - my_dist_before).
        """
        if player is None:
            player = self.current_player
        if self.walls_left[player] <= 0 or max_walls <= 0:
            return []

        w_dim = self.size - 1
        opp = 1 - player
        my_before = self.shortest_distance(player)
        opp_path = shortest_path(self.size, self.blocked, self.pawns[opp], self.goal_rows[opp])
        if not opp_path:
            return []
        opp_before = len(opp_path) - 1

        candidates: Set[Tuple[str, int, int]] = set()

        # Exact walls that cut the first 5 steps of the opponent's shortest path (max 10 walls)
        for i in range(min(len(opp_path) - 1, 5)):
            r, c = opp_path[i]
            nr, nc = opp_path[i + 1]
            if nr - r == 1:
                candidates.add(("H", r, c))
                candidates.add(("H", r, c - 1))
            elif nr - r == -1:
                candidates.add(("H", nr, nc))
                candidates.add(("H", nr, nc - 1))
            elif nc - c == 1:
                candidates.add(("V", r, c))
                candidates.add(("V", r - 1, c))
            elif nc - c == -1:
                candidates.add(("V", nr, nc))
                candidates.add(("V", nr - 1, nc))

        opp_r, opp_c = self.pawns[opp]
        improving: List[Tuple[int, int, Move]] = []

        for orient, wr, wc in candidates:
            if not self.wall_geometry_valid(orient, wr, wc):
                continue
            self._set_wall_bits(orient, wr, wc, True)
            opp_after = shortest_path_length(
                self.size, self.blocked, self.pawns[opp], self.goal_rows[opp]
            )
            if opp_after == -1 or opp_after <= opp_before:
                self._set_wall_bits(orient, wr, wc, False)
                continue
            my_after = shortest_path_length(
                self.size, self.blocked, self.pawns[player], self.goal_rows[player]
            )
            self._set_wall_bits(orient, wr, wc, False)

            if my_after == -1:
                continue

            opp_gain = opp_after - opp_before
            my_loss = my_after - my_before
            net_gain = opp_gain - my_loss
            dist_to_opp = abs(wr - opp_r) + abs(wc - opp_c)
            improving.append((net_gain, -dist_to_opp, Move("wall", wr, wc, orient)))

        if improving:
            improving.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return [(mv, net) for net, _, mv in improving[:max_walls]]

        return []

    def get_relevant_wall_moves(self, player: Optional[int] = None, max_walls: int = 24) -> List[Move]:
        """Return legal high-impact wall placements ordered by net shortest-path gain."""
        return [mv for mv, _ in self.get_relevant_wall_moves_with_gain(player, max_walls=max_walls)]

    def get_legal_moves(self, player: Optional[int] = None) -> List[Move]:
        if player is None:
            player = self.current_player
        if self.winner is not None:
            return []
        return self.get_legal_pawn_moves(player) + self.get_all_legal_walls(player)

    def shortest_distance(self, player: int) -> int:
        return shortest_path_length(
            self.size, self.blocked, self.pawns[player], self.goal_rows[player]
        )

    def make_move_fast(self, move: Move) -> Tuple[Tuple[int, int], Optional[int]]:
        """Apply a known-legal move in place for tree search. Returns undo token."""
        p = self.current_player
        prev_pos = self.pawns[p]
        prev_winner = self.winner

        if move.kind == "move":
            self.pawns[p] = (move.row, move.col)
            if move.row == self.goal_rows[p]:
                self.winner = p
        else:
            orient = move.orientation
            r, c = move.row, move.col
            if orient == "H":
                self.h_walls[r][c] = True
            else:
                self.v_walls[r][c] = True
            self._set_wall_bits(orient, r, c, True)
            self.walls_left[p] -= 1
            self.placed_walls.append((orient, r, c, p))

        self.current_player = 1 - p
        return prev_pos, prev_winner

    def unmake_move_fast(
        self, move: Move, undo_token: Tuple[Tuple[int, int], Optional[int]]
    ) -> None:
        """Revert a move applied with make_move_fast."""
        prev_pos, prev_winner = undo_token
        p = 1 - self.current_player
        self.current_player = p
        self.winner = prev_winner

        if move.kind == "move":
            self.pawns[p] = prev_pos
        else:
            orient = move.orientation
            r, c = move.row, move.col
            if orient == "H":
                self.h_walls[r][c] = False
            else:
                self.v_walls[r][c] = False
            self._set_wall_bits(orient, r, c, False)
            self.walls_left[p] += 1
            self.placed_walls.pop()

    def apply_move(self, move: Move) -> Tuple[bool, str]:
        """Validate and apply a move, recording it in the undo history."""
        if self.winner is not None:
            return False, "Game is already over."

        if move.kind == "move":
            legal_pawns = self.get_legal_pawn_moves(self.current_player)
            if move not in legal_pawns:
                return False, "Illegal pawn move."
        elif move.kind == "wall":
            if move.orientation not in ("H", "V"):
                return False, "Wall orientation must be H or V."
            ok, reason = self.validate_wall(move.orientation, move.row, move.col, self.current_player)
            if not ok:
                return False, reason
        else:
            return False, "Unknown move type."

        prev_pos, prev_winner = self.make_move_fast(move)
        self.history.append((move, prev_pos, prev_winner))
        self.redo_stack.clear()
        return True, ""

    def undo(self) -> bool:
        if not self.history:
            return False
        move, prev_pos, prev_winner = self.history.pop()
        self.unmake_move_fast(move, (prev_pos, prev_winner))
        self.redo_stack.append(move)
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        move = self.redo_stack.pop()
        prev_pos, prev_winner = self.make_move_fast(move)
        self.history.append((move, prev_pos, prev_winner))
        return True
