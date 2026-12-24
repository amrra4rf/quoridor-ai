import json
from pathlib import Path
from typing import Any, Dict, Tuple

from quoridor.board import Move, QuoridorBoard


def save_game(
    filepath: str,
    board: QuoridorBoard,
    mode: str,
    ai_level: str,
    human_player: int,
) -> None:
    """Save the complete game state and move history to a JSON file."""
    payload: Dict[str, Any] = {
        "version": 1,
        "size": board.size,
        "walls_per_player": board.walls_per_player,
        "mode": mode,
        "ai_level": ai_level,
        "human_player": human_player,
        "moves": [m.to_dict() for m, _, _ in board.history],
        "redo": [m.to_dict() for m in board.redo_stack],
    }
    Path(filepath).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_game(filepath: str) -> Tuple[QuoridorBoard, Dict[str, Any]]:
    """Load a saved game JSON file and replay moves onto a fresh QuoridorBoard."""
    raw = json.loads(Path(filepath).read_text(encoding="utf-8"))
    size = int(raw.get("size", 9))
    walls = int(raw.get("walls_per_player", 10))
    board = QuoridorBoard(size=size, walls_per_player=walls)

    for move_dict in raw.get("moves", []):
        move = Move.from_dict(move_dict)
        ok, reason = board.apply_move(move)
        if not ok:
            raise ValueError(f"Saved game contains illegal move {move}: {reason}")

    redo_moves = [Move.from_dict(m) for m in raw.get("redo", [])]
    if redo_moves:
        # Validate that every move in the redo stack is legal in replay order (top of stack first)
        probe = board.clone()
        for move in reversed(redo_moves):
            ok, reason = probe.apply_move(move)
            if not ok:
                raise ValueError(f"Saved game contains illegal redo move {move}: {reason}")
    board.redo_stack = redo_moves
    mode = raw.get("mode", "hvc")
    ai_level = raw.get("ai_level", "hard")
    human_player = int(raw.get("human_player", 1))
    if mode not in ("hvc", "hvh"):
        raise ValueError(f"Invalid saved mode: {mode}")
    if ai_level not in ("random", "easy", "greedy", "medium", "hard"):
        raise ValueError(f"Invalid saved AI level: {ai_level}")
    if human_player not in (0, 1):
        raise ValueError(f"Invalid saved human_player: {human_player}")
    meta = {
        "mode": mode,
        "ai_level": ai_level,
        "human_player": human_player,
    }
    return board, meta
