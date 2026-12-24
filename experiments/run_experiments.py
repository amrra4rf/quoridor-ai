import argparse
import json
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quoridor.ai import GreedyAI, HardAI, MediumAI, RandomAI
from quoridor.board import Move, QuoridorBoard
from quoridor.evaluation import DEFAULT_WEIGHTS, EvalWeights, evaluate

RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DISPLAY_NAMES = {
    "random": "Random (Easy)",
    "greedy": "Easy (Greedy)",
    "medium": "Medium",
    "hard": "Hard",
}


def _display_name(kind: str) -> str:
    return DISPLAY_NAMES.get(kind, kind.title())


def _log(msg: str) -> None:
    print(msg, flush=True)


def _worker_init() -> None:
    """Ignore Ctrl+C in worker processes so the parent can shut down cleanly."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _make_agent(kind: str, seed: int, hard_time_limit: float = 2.0):
    if kind == "random":
        return RandomAI(seed=seed)
    if kind == "greedy":
        return GreedyAI(seed=seed)
    if kind == "medium":
        return MediumAI(depth=3, seed=seed)
    if kind == "hard":
        return HardAI(time_limit=hard_time_limit, seed=seed)
    raise ValueError(kind)


def _play_single_game(args: Tuple[str, str, int, float]) -> Dict:
    t_game = time.perf_counter()
    agent_a, agent_b, game_idx, hard_time = args
    # Alternate starting sides: even games A is P0, odd games B is P0
    swap = (game_idx % 2) == 1
    p0_kind, p1_kind = (agent_b, agent_a) if swap else (agent_a, agent_b)

    a0 = _make_agent(p0_kind, seed=1000 + game_idx * 2, hard_time_limit=hard_time)
    a1 = _make_agent(p1_kind, seed=1000 + game_idx * 2 + 1, hard_time_limit=hard_time)

    board = QuoridorBoard(size=9, walls_per_player=10)
    hard_depths: List[int] = []
    hard_times_ms: List[float] = []
    max_plies = 160

    for _ in range(max_plies):
        if board.is_game_over():
            break
        cur = board.current_player
        ai = a0 if cur == 0 else a1
        stats = ai.choose_move_with_stats(board)
        if (cur == 0 and p0_kind == "hard") or (cur == 1 and p1_kind == "hard"):
            hard_depths.append(stats.depth_reached)
            hard_times_ms.append(stats.time_ms)
        ok, err = board.apply_move(stats.move)
        if not ok:
            raise RuntimeError(f"Illegal move by {ai.name}: {stats.move} ({err})")

    winner_label = "draw"
    if board.winner is not None:
        win_kind = p0_kind if board.winner == 0 else p1_kind
        winner_label = "A" if win_kind == agent_a else "B"

    return {
        "game_idx": game_idx,
        "swap": swap,
        "winner": winner_label,
        "plies": len(board.history),
        "hard_depths": hard_depths,
        "hard_times_ms": hard_times_ms,
        "game_elapsed_s": round(time.perf_counter() - t_game, 1),
    }


def _terminate_pool(pool: ProcessPoolExecutor) -> None:
    pool.shutdown(wait=False, cancel_futures=True)
    procs = getattr(pool, "_processes", None)
    if procs:
        for proc in list(procs.values()):
            try:
                if proc.is_alive():
                    proc.terminate()
            except Exception:
                pass


def run_matchup(
    agent_a: str,
    agent_b: str,
    num_games: int = 50,
    hard_time: float = 2.0,
    workers: int = 12,
    matchup_label: str = "",
) -> Dict:
    t0 = time.perf_counter()
    prefix = f"[Matchup {matchup_label}]" if matchup_label else "[Matchup]"
    name_a = _display_name(agent_a)
    name_b = _display_name(agent_b)
    _log(
        f"\n{prefix} Starting {name_a} vs {name_b} "
        f"({num_games} games, {workers} workers, hard_time={hard_time}s)..."
    )
    tasks = [(agent_a, agent_b, i, hard_time) for i in range(num_games)]
    wins_a = 0
    wins_b = 0
    draws = 0
    all_depths: List[int] = []
    all_times: List[float] = []
    total_plies = 0
    completed = 0

    pool = ProcessPoolExecutor(max_workers=workers, initializer=_worker_init)
    try:
        futures = [pool.submit(_play_single_game, task) for task in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            completed += 1
            if res["winner"] == "A":
                wins_a += 1
                winner_name = name_a
            elif res["winner"] == "B":
                wins_b += 1
                winner_name = name_b
            else:
                draws += 1
                winner_name = "Draw"
            total_plies += res["plies"]
            all_depths.extend(res["hard_depths"])
            all_times.extend(res["hard_times_ms"])

            elapsed_so_far = time.perf_counter() - t0
            eta_s = (elapsed_so_far / completed) * (num_games - completed)
            depth_info = ""
            if res["hard_depths"]:
                avg_d = sum(res["hard_depths"]) / len(res["hard_depths"])
                depth_info = f", hard depth={avg_d:.1f}"
            _log(
                f"  [{name_a} vs {name_b}] Game {completed:2d}/{num_games} "
                f"(id={res['game_idx']:2d}) -> {winner_name:<13} "
                f"in {res['plies']:3d} plies ({res['game_elapsed_s']:5.1f}s{depth_info}) | "
                f"Score {name_a}={wins_a} {name_b}={wins_b} D={draws} | "
                f"Elapsed {elapsed_so_far:5.1f}s, ETA ~{eta_s:4.0f}s"
            )
    except KeyboardInterrupt:
        _terminate_pool(pool)
        raise
    else:
        pool.shutdown(wait=True)

    elapsed = time.perf_counter() - t0
    summary = {
        "agent_a": agent_a,
        "agent_b": agent_b,
        "games": num_games,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "win_rate_a": round(100.0 * wins_a / num_games, 1),
        "win_rate_b": round(100.0 * wins_b / num_games, 1),
        "avg_plies": round(total_plies / num_games, 1),
        "hard_avg_depth": round(sum(all_depths) / len(all_depths), 2) if all_depths else 0.0,
        "hard_max_time_ms": round(max(all_times), 1) if all_times else 0.0,
        "hard_depths": all_depths,
        "elapsed_s": round(elapsed, 1),
    }
    _log(
        f"{prefix} DONE {name_a} vs {name_b} ({num_games} games): "
        f"{name_a}={wins_a} ({summary['win_rate_a']}%), "
        f"{name_b}={wins_b} ({summary['win_rate_b']}%), draws={draws} | {elapsed:.1f}s"
    )
    return summary


def build_benchmark_positions(count: int = 24) -> List[Tuple[str, QuoridorBoard]]:
    """Generate 24 deterministic positions across opening, midgame, and endgame."""
    _log(f"\n[Step 1/5] Generating up to {count} deterministic benchmark positions...")
    positions: List[Tuple[str, QuoridorBoard]] = []
    seeds = [11, 22, 33, 44, 55, 66, 77, 88]
    sample_plies = [4, 14, 24]  # opening, midgame, endgame

    for s in seeds:
        b = QuoridorBoard(size=9, walls_per_player=10)
        a0 = MediumAI(depth=3, seed=s)
        a1 = GreedyAI(seed=s + 100)
        for ply in range(1, 28):
            if b.is_game_over():
                break
            ai = a0 if b.current_player == 0 else a1
            move = ai.choose_move(b)
            b.apply_move(move)
            if ply in sample_plies and not b.is_game_over():
                phase = "opening" if ply <= 6 else ("midgame" if ply <= 16 else "endgame")
                positions.append((phase, b.clone()))
            if len(positions) >= count:
                _log(f"  Generated {len(positions)} positions.")
                return positions

    counts = {p: sum(1 for ph, _ in positions if ph == p) for p in ("opening", "midgame", "endgame")}
    _log(
        f"  Generated {len(positions)} positions "
        f"(opening={counts['opening']}, midgame={counts['midgame']}, endgame={counts['endgame']})."
    )
    return positions[:count]


def run_pruning_benchmark(positions: List[Tuple[str, QuoridorBoard]], hard_time: float = 2.0) -> Dict:
    """Compare plain Minimax, plain Alpha-Beta, and Alpha-Beta + Ordering + TT at depth 3."""
    _log(f"\n[Step 2/5] Running pruning & iterative-deepening benchmark on {len(positions)} positions...")
    mm_nodes: List[int] = []
    ab_plain_nodes: List[int] = []
    ab_opt_nodes: List[int] = []

    mm_ms: List[float] = []
    ab_plain_ms: List[float] = []
    ab_opt_ms: List[float] = []

    id_depths_by_phase: Dict[str, List[int]] = {"opening": [], "midgame": [], "endgame": []}
    id_times_ms: List[float] = []

    total = len(positions)
    for idx, (phase, pos) in enumerate(positions):
        # Use identical max_walls=10 and depth=3 for a fair apples-to-apples node count
        mm = MediumAI(depth=3, max_walls=10, seed=idx)
        ab_plain = HardAI(max_walls=10, use_move_ordering=False, use_tt=False, seed=idx)
        ab_opt = HardAI(max_walls=10, use_move_ordering=True, use_tt=True, seed=idx)

        s_mm = mm.choose_move_with_stats(pos.clone())
        s_ab = ab_plain.search_fixed_depth(pos.clone(), depth=3)
        s_opt = ab_opt.search_fixed_depth(pos.clone(), depth=3)

        mm_nodes.append(s_mm.nodes)
        ab_plain_nodes.append(s_ab.nodes)
        ab_opt_nodes.append(s_opt.nodes)

        mm_ms.append(s_mm.time_ms)
        ab_plain_ms.append(s_ab.time_ms)
        ab_opt_ms.append(s_opt.time_ms)

        # Also measure iterative deepening depth on this exact position
        hard_id = HardAI(time_limit=hard_time, max_walls=14, use_move_ordering=True, use_tt=True, seed=idx)
        s_id = hard_id.choose_move_with_stats(pos.clone())
        id_depths_by_phase[phase].append(s_id.depth_reached)
        id_times_ms.append(s_id.time_ms)

        _log(
            f"  [Pruning {idx + 1:2d}/{total} ({phase:<7})] "
            f"Minimax={s_mm.nodes:5d} ({s_mm.time_ms:5.1f}ms) | "
            f"AB={s_ab.nodes:4d} ({s_ab.time_ms:4.1f}ms) | "
            f"AB+TT={s_opt.nodes:4d} ({s_opt.time_ms:4.1f}ms) | "
            f"ID depth={s_id.depth_reached} ({s_id.time_ms:6.1f}ms)"
        )

    avg_mm = float(np.mean(mm_nodes))
    avg_ab = float(np.mean(ab_plain_nodes))
    avg_opt = float(np.mean(ab_opt_nodes))

    result = {
        "num_positions": len(positions),
        "depth": 3,
        "minimax_avg_nodes": round(avg_mm, 1),
        "alphabeta_plain_avg_nodes": round(avg_ab, 1),
        "alphabeta_opt_avg_nodes": round(avg_opt, 1),
        "minimax_avg_ms": round(float(np.mean(mm_ms)), 1),
        "alphabeta_plain_avg_ms": round(float(np.mean(ab_plain_ms)), 1),
        "alphabeta_opt_avg_ms": round(float(np.mean(ab_opt_ms)), 1),
        "ab_plain_reduction_pct": round(100.0 * (1.0 - avg_ab / avg_mm), 1),
        "ab_opt_reduction_pct": round(100.0 * (1.0 - avg_opt / avg_mm), 1),
        "opt_vs_plain_ab_reduction_pct": round(100.0 * (1.0 - avg_opt / avg_ab), 1),
        "id_avg_depth_overall": round(
            float(np.mean([d for lst in id_depths_by_phase.values() for d in lst])), 2
        ),
        "id_avg_depth_by_phase": {
            k: round(float(np.mean(v)), 2) if v else 0.0 for k, v in id_depths_by_phase.items()
        },
        "id_max_time_ms": round(max(id_times_ms), 1),
    }
    _log(
        f"[Pruning Summary @ depth 3, n={len(positions)}] "
        f"Minimax={result['minimax_avg_nodes']} nodes ({result['minimax_avg_ms']}ms), "
        f"AB Plain={result['alphabeta_plain_avg_nodes']} ({result['ab_plain_reduction_pct']}% cut), "
        f"AB+Order+TT={result['alphabeta_opt_avg_nodes']} ({result['ab_opt_reduction_pct']}% cut)"
    )
    return result


def run_weight_sensitivity_example() -> Dict:
    """Demonstrate a concrete position where changing wall_diff weight flips the AI decision."""
    _log("\n[Step 3/5] Running heuristic weight sensitivity example...")
    b = QuoridorBoard(size=9, walls_per_player=10)
    b.pawns = [(3, 4), (5, 4)]
    b.walls_left = [6, 6]
    b.apply_move(Move("wall", 4, 2, "H"))
    b.apply_move(Move("wall", 4, 5, "H"))
    b.current_player = 0

    w_default = DEFAULT_WEIGHTS  # wall_diff = 2.2
    w_hoard = EvalWeights(
        path_diff=10.0,
        wall_diff=14.0,
        mobility_diff=0.6,
        center_control=0.25,
        tempo_bonus=3.5,
    )

    ai_default = HardAI(weights=w_default, max_walls=14, use_move_ordering=True, use_tt=True, seed=1)
    ai_hoard = HardAI(weights=w_hoard, max_walls=14, use_move_ordering=True, use_tt=True, seed=1)

    res_default = ai_default.search_fixed_depth(b.clone(), depth=3)
    res_hoard = ai_hoard.search_fixed_depth(b.clone(), depth=3)

    example = {
        "p0_pos": b.pawns[0],
        "p1_pos": b.pawns[1],
        "p0_dist": b.shortest_distance(0),
        "p1_dist": b.shortest_distance(1),
        "walls_left": b.walls_left,
        "default_wall_weight": w_default.wall_diff,
        "default_move": res_default.move.label(),
        "default_score": round(res_default.score, 2),
        "modified_wall_weight": w_hoard.wall_diff,
        "modified_move": res_hoard.move.label(),
        "modified_score": round(res_hoard.score, 2),
    }
    _log(
        f"  [Weight Sensitivity] wall_diff={w_default.wall_diff} -> {example['default_move']} "
        f"(score {example['default_score']}); wall_diff={w_hoard.wall_diff} -> {example['modified_move']} "
        f"(score {example['modified_score']})"
    )
    return example


def generate_charts(matchups: List[Dict], pruning: Dict, all_hard_depths: List[int]) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#444444"})

    # 1. Win rates chart
    labels = [
        f"{_display_name(m['agent_b'])}\nvs {_display_name(m['agent_a'])}" for m in matchups
    ]
    stronger_rates = [m["win_rate_b"] for m in matchups]
    colors = ["#2e7d32", "#1565c0", "#ef6c00", "#6a1b9a"]

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    bars = ax.bar(labels, stronger_rates, color=colors, width=0.52, edgecolor="#222222", linewidth=0.7)
    ax.axhline(90, color="#c62828", linestyle="--", linewidth=1.1, label="Target vs Random (90%)")
    ax.axhline(70, color="#f57c00", linestyle=":", linewidth=1.2, label="Target vs Greedy (70%)")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Win Rate (%)")
    ax.set_title("AI Matchup Win Rates (50 Games Each, Sides Alternating)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    for bar, rate in zip(bars, stronger_rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.0,
            f"{rate:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "win_rates.png")
    plt.close(fig)

    # 2. Pruning comparison chart
    methods = ["Plain Minimax", "Plain Alpha-Beta", "Alpha-Beta +\nOrdering + TT"]
    nodes = [
        pruning["minimax_avg_nodes"],
        pruning["alphabeta_plain_avg_nodes"],
        pruning["alphabeta_opt_avg_nodes"],
    ]
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=180)
    bars = ax.bar(methods, nodes, color=["#b71c1c", "#1976d2", "#2e7d32"], width=0.48, edgecolor="#222222", linewidth=0.7)
    ax.set_ylabel("Average Nodes Searched (Depth 3)")
    ax.set_title(f"Search Tree Pruning Comparison ({pruning['num_positions']} Positions, Depth 3)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(nodes) * 1.18)

    for bar, n in zip(bars, nodes):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(nodes) * 0.025,
            f"{n:,.0f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pruning_comparison.png")
    plt.close(fig)

    # 3. Iterative deepening depth histogram
    if all_hard_depths:
        min_d, max_d = min(all_hard_depths), max(all_hard_depths)
        bins = list(range(min_d, max_d + 2))
        fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=180)
        counts, _, patches = ax.hist(
            all_hard_depths,
            bins=bins,
            align="left",
            rwidth=0.65,
            color="#283593",
            edgecolor="#111111",
        )
        avg_d = float(np.mean(all_hard_depths))
        ax.axvline(avg_d, color="#d84315", linestyle="--", linewidth=1.6, label=f"Mean Depth = {avg_d:.2f}")
        ax.set_xticks(range(min_d, max_d + 1))
        ax.set_xlabel("Completed Search Depth (Plies)")
        ax.set_ylabel("Number of Moves")
        ax.set_title("Hard AI Iterative Deepening Depth Distribution (2.0s Limit)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "id_depth_distribution.png")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Quoridor AI evaluation benchmarks.")
    parser.add_argument("--games", type=int, default=50, help="Games per matchup (default: 50)")
    parser.add_argument("--hard-time", type=float, default=2.0, help="Hard AI time limit in seconds (default: 2.0)")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4), help="Parallel worker processes")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (6 games/matchup, 0.5s Hard AI limit)")
    args = parser.parse_args()

    num_games = 6 if args.quick else args.games
    hard_time = 0.5 if args.quick else args.hard_time
    workers = max(1, args.workers)

    t_all = time.perf_counter()
    _log(
        f"Running Quoridor AI experiments "
        f"(games/matchup={num_games}, hard_time={hard_time}s, workers={workers})..."
    )
    _log("Press Ctrl+C at any time to stop cleanly.")

    positions = build_benchmark_positions(count=24)
    pruning = run_pruning_benchmark(positions, hard_time=hard_time)
    weight_example = run_weight_sensitivity_example()

    _log("\n[Step 4/5] Running head-to-head AI matchups (sides alternating)...")
    m_rand_hard = run_matchup("random", "hard", num_games=num_games, hard_time=hard_time, workers=workers, matchup_label="1/4")
    m_greedy_hard = run_matchup("greedy", "hard", num_games=num_games, hard_time=hard_time, workers=workers, matchup_label="2/4")
    m_greedy_med = run_matchup("greedy", "medium", num_games=num_games, hard_time=hard_time, workers=workers, matchup_label="3/4")
    m_med_hard = run_matchup("medium", "hard", num_games=num_games, hard_time=hard_time, workers=workers, matchup_label="4/4")

    matchups = [m_rand_hard, m_greedy_hard, m_greedy_med, m_med_hard]
    all_hard_depths = (
        m_rand_hard["hard_depths"]
        + m_greedy_hard["hard_depths"]
        + m_med_hard["hard_depths"]
    )
    _log(f"\n[Step 5/5] Generating charts and saving summary to {RESULTS_DIR}...")
    generate_charts(matchups, pruning, all_hard_depths)

    # Strip raw per-move lists before writing compact summary.json
    compact_matchups = [{k: v for k, v in m.items() if k != "hard_depths"} for m in matchups]
    summary = {
        "matchups": compact_matchups,
        "pruning": pruning,
        "iterative_deepening_overall": {
            "total_hard_moves": len(all_hard_depths),
            "avg_depth": round(float(np.mean(all_hard_depths)), 2) if all_hard_depths else 0.0,
            "min_depth": int(min(all_hard_depths)) if all_hard_depths else 0,
            "max_depth": int(max(all_hard_depths)) if all_hard_depths else 0,
        },
        "weight_sensitivity": weight_example,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log(f"Saved results and charts to {RESULTS_DIR} (total time: {time.perf_counter() - t_all:.1f}s).")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        _log("\nInterrupted by user. Workers stopped cleanly.")
        sys.exit(130)
