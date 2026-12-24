# Quoridor with Classical AI (CSE472s)

Two-player desktop implementation of Quoridor in Python, built with Tkinter and a classical search AI (Minimax, Alpha-Beta pruning, iterative deepening, move ordering, and a Zobrist transposition table).

![Quoridor GUI](assets/gui_screenshot.png)

## Demo video

Demo video link: [Watch Demo Video on Google Drive](https://drive.google.com/file/d/1cMnKcprRJpT6cC8oX_xl7R9_kdx1XEY-/view?usp=sharing)

## What is included

- Full two-player Quoridor ruleset on a 9x9 board (10 walls per player, orthogonal movement, straight and diagonal jumps, wall overlap/crossing checks, and BFS path validation).
- Two game modes: Human vs Human on one computer, and Human vs Computer with selectable side (Player 1 Red or Player 2 Blue).
- Four AI options: Random, Easy (Greedy shortest path), Medium (fixed depth-3 Minimax), and Hard (Alpha-Beta pruning with iterative deepening under a 2.0-second move limit, move ordering, and a transposition table).
- Bonus features: JSON save and load, full undo and redo history, custom odd board sizes (5x5, 7x7, 9x9) with configurable wall counts, and a benchmarked transposition table plus move ordering.

## Project layout

```text
quoridor-ai/
├── main.py                     # Entry point to launch the game
├── quoridor/
│   ├── board.py                # Rules, bitmask edge blocking, jump logic, undo/redo
│   ├── pathfinding.py          # BFS shortest-path distance and reachability check
│   ├── evaluation.py           # Hand-tuned heuristic evaluation and weights
│   ├── transposition.py        # 64-bit Zobrist hashing and bounded transposition table
│   ├── ai.py                   # Random, Greedy, Medium Minimax, Hard Alpha-Beta + ID
│   ├── storage.py              # JSON game serialization and replay loader
│   └── gui.py                  # Tkinter Canvas board and control panel
└── experiments/
    ├── run_experiments.py      # Tournament runner, pruning benchmark, and chart generator
    └── results/                # Benchmark JSON summary and PNG charts
```

## Installation and running

The game uses Python 3.10+ and the standard library (`tkinter` is included with standard Windows and macOS Python installers).

```bash
python main.py
```

To re-run the AI benchmarks and regenerate the charts (requires `matplotlib` and `numpy`):

```bash
pip install matplotlib numpy
python experiments/run_experiments.py
```

## Controls

- Click any green dot on the board to move your pawn to that square.
- Switch to `Wall H` or `Wall V` in the side panel (or press `H` / `V`) to place a wall. Green preview means legal; red preview means blocked or illegal.
- Press `R` or right-click the board to rotate between horizontal and vertical wall placement. Press `M` to return to pawn movement.
- Use `Undo`, `Redo`, `Save Game`, `Load Game`, and `New / Reset Game` from the side panel. Changing board size or wall count applies when you click `New / Reset Game`.

## Summary of experiment results

All win-rate experiments ran 50 games per matchup with sides alternating (25 as Player 1, 25 as Player 2) and a 2.0-second move limit for Hard AI:

| Matchup | Games | Stronger AI Wins | Win Rate |
| --- | ---: | ---: | ---: |
| Hard vs Random (Easy) | 50 | 50 | 100.0% |
| Hard vs Easy (Greedy) | 50 | 50 | 100.0% |
| Medium vs Easy (Greedy) | 50 | 49 | 98.0% |
| Hard vs Medium | 50 | 41 | 82.0% |

At depth 3 across 24 sampled positions, Alpha-Beta pruning reduced average visited nodes from 2,424.2 (plain Minimax) to 459.0 (81.1% reduction). Adding move ordering and the Zobrist transposition table lowered that further to 354.6 nodes (85.4% total reduction, or 22.8% over plain Alpha-Beta). Within the 2.0-second limit, Hard AI reached an average completed depth of 4.83 plies across 2,591 recorded moves.
