import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional, Tuple

from quoridor.ai import SearchStats, create_ai
from quoridor.board import Move, QuoridorBoard
from quoridor.storage import load_game, save_game


class QuoridorGUI:
    """Tkinter desktop interface for two-player Quoridor."""

    BG_COLOR = "#1e222a"
    PANEL_COLOR = "#262b36"
    BOARD_BG = "#3a2e25"
    CELL_COLOR = "#d8c3a5"
    CELL_P0_GOAL = "#e6cfc2"
    CELL_P1_GOAL = "#c5d8e6"
    P0_COLOR = "#d9534f"
    P1_COLOR = "#337ab7"
    WALL_COLOR = "#f0ad4e"
    WALL_BORDER = "#8a5a14"
    HIGHLIGHT_COLOR = "#4caf50"
    INVALID_COLOR = "#e53935"
    TEXT_COLOR = "#f1f3f5"
    MUTED_TEXT = "#aab2c0"

    AI_LEVEL_LABELS = {
        "easy": "Easy (Greedy)",
        "random": "Easy (Random)",
        "medium": "Medium",
        "hard": "Hard",
    }
    AI_LABEL_TO_KEY = {v: k for k, v in AI_LEVEL_LABELS.items()}

    def __init__(self, root: tk.Tk, auto_start_ai: bool = True) -> None:
        self.root = root
        self.root.title("Quoridor - Classical AI (CSE472s)")
        self.root.configure(bg=self.BG_COLOR)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.board = QuoridorBoard(size=9, walls_per_player=10)
        self.mode_var = tk.StringVar(value="hvc")
        self.ai_level_var = tk.StringVar(value="Hard")
        self.human_side_var = tk.IntVar(value=1)  # 0 = Top (P1), 1 = Bottom (P2)
        self.action_var = tk.StringVar(value="move")  # move | wall_h | wall_v
        self.size_var = tk.IntVar(value=9)
        self.walls_var = tk.IntVar(value=10)

        self.ai_thinking = False
        self.search_generation = 0
        self.hover_wall: Optional[Tuple[str, int, int]] = None
        self.last_ai_stats: Optional[SearchStats] = None

        self.canvas_size = 640
        self.margin = 34
        self._compute_geometry()

        self._build_layout()
        self._bind_events()
        self._update_all()
        if auto_start_ai:
            self._maybe_trigger_ai()

    def _on_close(self) -> None:
        self.search_generation += 1
        self.ai_thinking = False
        self.root.destroy()

    def _compute_geometry(self) -> None:
        n = self.board.size
        usable = self.canvas_size - 2 * self.margin
        # Each cell gets 4 parts and each wall groove gets 1 part
        unit = usable / (5 * n - 1)
        self.cell_px = unit * 4.0
        self.gap_px = unit * 1.0
        self.step_px = self.cell_px + self.gap_px

    def _build_layout(self) -> None:
        main_frame = tk.Frame(self.root, bg=self.BG_COLOR, padx=16, pady=16)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left column: board canvas
        board_frame = tk.Frame(main_frame, bg=self.BG_COLOR)
        board_frame.pack(side=tk.LEFT, padx=(0, 16))

        self.canvas = tk.Canvas(
            board_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            bg=self.BOARD_BG,
            highlightthickness=2,
            highlightbackground="#6e5a49",
        )
        self.canvas.pack()

        hint = tk.Label(
            board_frame,
            text="Tip: Click highlighted squares to move, or switch to Wall mode (press R or right-click to rotate).",
            bg=self.BG_COLOR,
            fg=self.MUTED_TEXT,
            font=("Segoe UI", 9),
            pady=6,
        )
        hint.pack()

        # Right column: controls and status
        panel = tk.Frame(main_frame, bg=self.PANEL_COLOR, padx=12, pady=10, width=295)
        panel.pack(side=tk.RIGHT, fill=tk.Y)
        panel.pack_propagate(False)

        title = tk.Label(
            panel,
            text="Quoridor",
            bg=self.PANEL_COLOR,
            fg=self.TEXT_COLOR,
            font=("Segoe UI", 14, "bold"),
        )
        title.pack(anchor="w")

        # Turn and wall counters
        self.turn_label = tk.Label(
            panel,
            text="",
            bg=self.PANEL_COLOR,
            fg=self.TEXT_COLOR,
            font=("Segoe UI", 10, "bold"),
            pady=3,
        )
        self.turn_label.pack(anchor="w")

        counters = tk.Frame(panel, bg=self.PANEL_COLOR)
        counters.pack(fill=tk.X, pady=(0, 6))

        self.p0_label = tk.Label(
            counters,
            text="",
            bg="#3b2628",
            fg="#ffb3b0",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=4,
        )
        self.p0_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.p1_label = tk.Label(
            counters,
            text="",
            bg="#223142",
            fg="#a8d1ff",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=4,
        )
        self.p1_label.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # Status message box
        self.status_label = tk.Label(
            panel,
            text="Game ready.",
            bg="#1b1f27",
            fg="#dce1e8",
            font=("Segoe UI", 9),
            wraplength=260,
            justify=tk.LEFT,
            anchor="w",
            padx=8,
            pady=5,
            height=2,
        )
        self.status_label.pack(fill=tk.X, pady=(0, 6))

        # Action mode buttons
        tk.Label(
            panel,
            text="Input Mode",
            bg=self.PANEL_COLOR,
            fg=self.MUTED_TEXT,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")

        action_frame = tk.Frame(panel, bg=self.PANEL_COLOR)
        action_frame.pack(fill=tk.X, pady=(4, 10))

        for label, val in (
            ("Move", "move"),
            ("Wall H", "wall_h"),
            ("Wall V", "wall_v"),
        ):
            rb = tk.Radiobutton(
                action_frame,
                text=label,
                variable=self.action_var,
                value=val,
                indicatoron=False,
                bg="#333947",
                fg=self.TEXT_COLOR,
                selectcolor="#4b6eaf",
                activebackground="#4b6eaf",
                activeforeground=self.TEXT_COLOR,
                font=("Segoe UI", 9, "bold"),
                relief=tk.FLAT,
                padx=8,
                pady=5,
                command=self._on_action_change,
            )
            rb.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        # Game mode settings
        self._section_label(panel, "Game Mode")
        mode_row = tk.Frame(panel, bg=self.PANEL_COLOR)
        mode_row.pack(fill=tk.X, pady=(2, 6))
        for text, val in (("Human vs Computer", "hvc"), ("Human vs Human", "hvh")):
            tk.Radiobutton(
                mode_row,
                text=text,
                variable=self.mode_var,
                value=val,
                bg=self.PANEL_COLOR,
                fg=self.TEXT_COLOR,
                selectcolor="#1e222a",
                activebackground=self.PANEL_COLOR,
                activeforeground=self.TEXT_COLOR,
                font=("Segoe UI", 9),
                command=self._on_mode_change,
            ).pack(side=tk.LEFT, padx=(0, 8))

        # AI level selector
        self._section_label(panel, "AI Level")
        self.ai_combo = ttk.Combobox(
            panel,
            textvariable=self.ai_level_var,
            state="readonly",
            values=list(self.AI_LEVEL_LABELS.values()),
        )
        self.ai_combo.pack(fill=tk.X, pady=(2, 6))

        # Human side selector
        self._section_label(panel, "Human Side (vs Computer)")
        side_row = tk.Frame(panel, bg=self.PANEL_COLOR)
        side_row.pack(fill=tk.X, pady=(2, 8))
        tk.Radiobutton(
            side_row,
            text="P1 (Red/Top)",
            variable=self.human_side_var,
            value=0,
            bg=self.PANEL_COLOR,
            fg=self.TEXT_COLOR,
            selectcolor="#1e222a",
            activebackground=self.PANEL_COLOR,
            activeforeground=self.TEXT_COLOR,
            font=("Segoe UI", 9),
            command=self._on_side_change,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Radiobutton(
            side_row,
            text="P2 (Blue/Bot)",
            variable=self.human_side_var,
            value=1,
            bg=self.PANEL_COLOR,
            fg=self.TEXT_COLOR,
            selectcolor="#1e222a",
            activebackground=self.PANEL_COLOR,
            activeforeground=self.TEXT_COLOR,
            font=("Segoe UI", 9),
            command=self._on_side_change,
        ).pack(side=tk.LEFT)

        # Custom board size & wall count (Bonus)
        self._section_label(panel, "Board Size & Walls (New Game)")
        custom_row = tk.Frame(panel, bg=self.PANEL_COLOR)
        custom_row.pack(fill=tk.X, pady=(2, 10))
        tk.Label(custom_row, text="Grid:", bg=self.PANEL_COLOR, fg=self.TEXT_COLOR, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        ttk.Combobox(
            custom_row,
            textvariable=self.size_var,
            state="readonly",
            width=4,
            values=[5, 7, 9],
        ).pack(side=tk.LEFT, padx=(4, 12))
        tk.Label(custom_row, text="Walls:", bg=self.PANEL_COLOR, fg=self.TEXT_COLOR, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        tk.Spinbox(
            custom_row,
            from_=0,
            to=15,
            textvariable=self.walls_var,
            state="readonly",
            readonlybackground="#ffffff",
            width=4,
        ).pack(side=tk.LEFT, padx=(4, 0))

        # Control buttons
        btn_style = {
            "bg": "#3b4252",
            "fg": self.TEXT_COLOR,
            "activebackground": "#4c566a",
            "activeforeground": self.TEXT_COLOR,
            "relief": tk.FLAT,
            "font": ("Segoe UI", 9, "bold"),
            "pady": 4,
        }

        tk.Button(panel, text="New / Reset Game", command=self.new_game, **{**btn_style, "bg": "#3c7a57"}).pack(
            fill=tk.X, pady=(0, 4)
        )

        ur_row = tk.Frame(panel, bg=self.PANEL_COLOR)
        ur_row.pack(fill=tk.X, pady=(0, 4))
        tk.Button(ur_row, text="Undo", command=self.undo_move, **btn_style).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3)
        )
        tk.Button(ur_row, text="Redo", command=self.redo_move, **btn_style).pack(
            side=tk.RIGHT, fill=tk.X, expand=True, padx=(3, 0)
        )

        sl_row = tk.Frame(panel, bg=self.PANEL_COLOR)
        sl_row.pack(fill=tk.X, pady=(0, 6))
        tk.Button(sl_row, text="Save Game", command=self.save_dialog, **btn_style).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3)
        )
        tk.Button(sl_row, text="Load Game", command=self.load_dialog, **btn_style).pack(
            side=tk.RIGHT, fill=tk.X, expand=True, padx=(3, 0)
        )

        # AI telemetry readout
        self.stats_label = tk.Label(
            panel,
            text="AI stats: -",
            bg=self.PANEL_COLOR,
            fg=self.MUTED_TEXT,
            font=("Consolas", 8),
            justify=tk.LEFT,
            anchor="w",
        )
        self.stats_label.pack(fill=tk.X, side=tk.BOTTOM)

    def _section_label(self, parent: tk.Frame, text: str) -> None:
        tk.Label(
            parent,
            text=text,
            bg=self.PANEL_COLOR,
            fg=self.MUTED_TEXT,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")

    def _bind_events(self) -> None:
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Button-3>", self._rotate_wall_mode)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self.root.bind("<r>", self._rotate_wall_mode)
        self.root.bind("<R>", self._rotate_wall_mode)
        self.root.bind("<m>", lambda _: self._set_action("move"))
        self.root.bind("<h>", lambda _: self._set_action("wall_h"))
        self.root.bind("<v>", lambda _: self._set_action("wall_v"))

    def _set_action(self, mode: str) -> None:
        self.action_var.set(mode)
        self._on_action_change()

    def _on_action_change(self) -> None:
        if self.action_var.get() == "move":
            self.hover_wall = None
        self._draw_board()

    def _rotate_wall_mode(self, _event=None) -> None:
        cur = self.action_var.get()
        self.action_var.set("wall_v" if cur == "wall_h" else "wall_h")
        self._draw_board()

    def _on_mode_change(self) -> None:
        is_ai = self.mode_var.get() == "hvc"
        self.ai_combo.configure(state="readonly" if is_ai else "disabled")
        self.search_generation += 1
        self.ai_thinking = False
        self._update_all()
        if is_ai:
            self._maybe_trigger_ai()

    def _on_side_change(self) -> None:
        if self.mode_var.get() != "hvc":
            return
        self.search_generation += 1
        self.ai_thinking = False
        self._update_all()
        self._maybe_trigger_ai()

    def _is_ai_turn(self) -> bool:
        if self.board.is_game_over():
            return False
        if self.mode_var.get() != "hvc":
            return False
        return self.board.current_player != self.human_side_var.get()

    def _cell_bounds(self, r: int, c: int) -> Tuple[float, float, float, float]:
        x1 = self.margin + c * self.step_px
        y1 = self.margin + r * self.step_px
        return x1, y1, x1 + self.cell_px, y1 + self.cell_px

    def _wall_bounds(self, orient: str, r: int, c: int) -> Tuple[float, float, float, float]:
        if orient == "H":
            x1 = self.margin + c * self.step_px
            y1 = self.margin + r * self.step_px + self.cell_px
            x2 = x1 + 2 * self.cell_px + self.gap_px
            y2 = y1 + self.gap_px
            return x1, y1, x2, y2
        x1 = self.margin + c * self.step_px + self.cell_px
        y1 = self.margin + r * self.step_px
        x2 = x1 + self.gap_px
        y2 = y1 + 2 * self.cell_px + self.gap_px
        return x1, y1, x2, y2

    def _pixel_to_cell(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        rx = x - self.margin
        ry = y - self.margin
        if rx < 0 or ry < 0:
            return None
        c = int(rx // self.step_px)
        r = int(ry // self.step_px)
        if not (0 <= r < self.board.size and 0 <= c < self.board.size):
            return None
        if (rx % self.step_px) <= self.cell_px and (ry % self.step_px) <= self.cell_px:
            return r, c
        return None

    def _pixel_to_wall(self, x: float, y: float, orient: str) -> Optional[Tuple[int, int]]:
        w_dim = self.board.size - 1
        rx = x - self.margin
        ry = y - self.margin
        if orient == "H":
            r = round((ry - self.cell_px - self.gap_px / 2) / self.step_px)
            c = int((rx - self.cell_px / 2) // self.step_px)
        else:
            c = round((rx - self.cell_px - self.gap_px / 2) / self.step_px)
            r = int((ry - self.cell_px / 2) // self.step_px)
        r = max(0, min(w_dim - 1, r))
        c = max(0, min(w_dim - 1, c))
        return r, c

    def _on_canvas_motion(self, event) -> None:
        if self.ai_thinking or self.board.is_game_over():
            return
        act = self.action_var.get()
        if act in ("wall_h", "wall_v"):
            orient = "H" if act == "wall_h" else "V"
            coords = self._pixel_to_wall(event.x, event.y, orient)
            new_hover = (orient, coords[0], coords[1]) if coords else None
            if new_hover != self.hover_wall:
                self.hover_wall = new_hover
                self._draw_board()

    def _on_canvas_leave(self, _event) -> None:
        if self.hover_wall is not None:
            self.hover_wall = None
            self._draw_board()

    def _on_canvas_click(self, event) -> None:
        if self.ai_thinking or self.board.is_game_over() or self._is_ai_turn():
            return

        act = self.action_var.get()
        if act == "move":
            cell = self._pixel_to_cell(event.x, event.y)
            if cell is None:
                return
            move = Move("move", cell[0], cell[1])
            ok, reason = self.board.apply_move(move)
            if not ok:
                self._set_status(reason)
                return
            self._after_move(move)
        else:
            orient = "H" if act == "wall_h" else "V"
            coords = self._pixel_to_wall(event.x, event.y, orient)
            if coords is None:
                return
            move = Move("wall", coords[0], coords[1], orient)
            ok, reason = self.board.apply_move(move)
            if not ok:
                self._set_status(reason)
                return
            self.hover_wall = None
            self._after_move(move)

    def _after_move(self, move: Move) -> None:
        if self.board.is_game_over():
            winner_name = self._player_name(self.board.winner)
            self._set_status(f"{winner_name} wins the game!")
            self._update_all()
            messagebox.showinfo("Game Over", f"{winner_name} reached the goal row and won!")
            return

        next_name = self._player_name(self.board.current_player)
        self._set_status(f"Played {move.label()}. {next_name}'s turn.")
        self._update_all()
        self._maybe_trigger_ai()

    def _maybe_trigger_ai(self) -> None:
        if not self._is_ai_turn() or self.ai_thinking:
            return

        self.ai_thinking = True
        gen = self.search_generation
        level = self.ai_level_var.get()
        board_copy = self.board.clone()
        self._set_status(f"Computer ({level}) is thinking...")
        self._draw_board()

        def worker() -> None:
            ai = create_ai(level, time_limit=2.0)
            stats = ai.choose_move_with_stats(board_copy)
            if gen != self.search_generation:
                return
            try:
                self.root.after(0, lambda: self._finish_ai_move(gen, stats))
            except (RuntimeError, tk.TclError):
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _finish_ai_move(self, gen: int, stats: SearchStats) -> None:
        if gen != self.search_generation:
            return
        self.ai_thinking = False
        self.last_ai_stats = stats
        ok, reason = self.board.apply_move(stats.move)
        if not ok:
            self._set_status(f"AI error: {reason}")
            self._update_all()
            return
        self._after_move(stats.move)

    def _player_name(self, player: Optional[int]) -> str:
        if player is None:
            return ""
        base = "Player 1 (Red)" if player == 0 else "Player 2 (Blue)"
        if self.mode_var.get() == "hvc" and player != self.human_side_var.get():
            return f"Computer ({'Red' if player == 0 else 'Blue'})"
        return base

    def _set_status(self, message: str) -> None:
        self.status_label.configure(text=message)

    def _update_all(self) -> None:
        if self.board.is_game_over():
            self.turn_label.configure(text=f"Winner: {self._player_name(self.board.winner)}")
        else:
            self.turn_label.configure(text=f"Turn: {self._player_name(self.board.current_player)}")

        self.p0_label.configure(text=f"P1 Red\nWalls: {self.board.walls_left[0]}")
        self.p1_label.configure(text=f"P2 Blue\nWalls: {self.board.walls_left[1]}")

        if self.last_ai_stats is not None:
            s = self.last_ai_stats
            self.stats_label.configure(
                text=f"Last AI: depth={s.depth_reached} | nodes={s.nodes:,} | {s.time_ms:.0f} ms"
            )
        else:
            self.stats_label.configure(text="Last AI: -")

        self._draw_board()

    def _draw_board(self) -> None:
        self.canvas.delete("all")
        n = self.board.size

        # Coordinates along top and left margins
        for i in range(n):
            col_x = self.margin + i * self.step_px + self.cell_px / 2
            row_y = self.margin + i * self.step_px + self.cell_px / 2
            self.canvas.create_text(
                col_x, self.margin / 2, text=chr(ord("A") + i), fill="#cbb79d", font=("Segoe UI", 9, "bold")
            )
            self.canvas.create_text(
                self.margin / 2, row_y, text=str(i + 1), fill="#cbb79d", font=("Segoe UI", 9, "bold")
            )

        # Squares
        for r in range(n):
            for c in range(n):
                x1, y1, x2, y2 = self._cell_bounds(r, c)
                fill = self.CELL_COLOR
                if r == 0:
                    fill = self.CELL_P1_GOAL
                elif r == n - 1:
                    fill = self.CELL_P0_GOAL
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline="#9e876f", width=1)

        # Highlight legal pawn moves when it is a human player's turn
        if not self.board.is_game_over() and not self._is_ai_turn() and not self.ai_thinking:
            for m in self.board.get_legal_pawn_moves(self.board.current_player):
                x1, y1, x2, y2 = self._cell_bounds(m.row, m.col)
                pad = self.cell_px * 0.28
                self.canvas.create_oval(
                    x1 + pad,
                    y1 + pad,
                    x2 - pad,
                    y2 - pad,
                    fill=self.HIGHLIGHT_COLOR,
                    outline="#2e7d32",
                    width=2,
                )

        # Placed walls
        for orient, r, c, owner in self.board.placed_walls:
            x1, y1, x2, y2 = self._wall_bounds(orient, r, c)
            self.canvas.create_rectangle(
                x1, y1, x2, y2, fill=self.WALL_COLOR, outline=self.WALL_BORDER, width=2
            )

        # Hover wall preview
        if self.hover_wall is not None and not self.board.is_game_over() and not self._is_ai_turn():
            orient, r, c = self.hover_wall
            valid = self.board.is_valid_wall(orient, r, c, self.board.current_player)
            x1, y1, x2, y2 = self._wall_bounds(orient, r, c)
            color = self.HIGHLIGHT_COLOR if valid else self.INVALID_COLOR
            self.canvas.create_rectangle(
                x1, y1, x2, y2, fill=color, outline="#ffffff", width=2, stipple="gray50"
            )

        # Pawns
        for idx, (pr, pc) in enumerate(self.board.pawns):
            x1, y1, x2, y2 = self._cell_bounds(pr, pc)
            pad = self.cell_px * 0.14
            fill = self.P0_COLOR if idx == 0 else self.P1_COLOR
            ring = "#ffd54f" if (idx == self.board.current_player and not self.board.is_game_over()) else "#222222"
            ring_w = 3 if idx == self.board.current_player else 1
            self.canvas.create_oval(
                x1 + pad, y1 + pad, x2 - pad, y2 - pad, fill=fill, outline=ring, width=ring_w
            )
            label = "P1" if idx == 0 else "P2"
            self.canvas.create_text(
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                text=label,
                fill="#ffffff",
                font=("Segoe UI", max(8, int(self.cell_px * 0.28)), "bold"),
            )

    def new_game(self) -> None:
        self.search_generation += 1
        self.ai_thinking = False
        self.hover_wall = None
        self.last_ai_stats = None
        try:
            size = int(self.size_var.get())
        except (tk.TclError, ValueError):
            size = 9
            self.size_var.set(size)
        try:
            walls = max(0, min(15, int(self.walls_var.get())))
        except (tk.TclError, ValueError):
            walls = 10
        self.walls_var.set(walls)
        self.board = QuoridorBoard(size=size, walls_per_player=walls)
        self._compute_geometry()
        self._set_status("Started a new game.")
        self._update_all()
        self._maybe_trigger_ai()

    def undo_move(self) -> None:
        self.search_generation += 1
        self.ai_thinking = False
        if self.mode_var.get() == "hvc":
            ai_turn_or_human_just_moved = self.board.current_player != self.human_side_var.get()
            if ai_turn_or_human_just_moved:
                # Cancel AI turn (or undo the human's game-ending move) and return to human's turn
                if not self.board.undo():
                    self._set_status("Nothing to undo.")
                    return
            elif len(self.board.history) >= 2:
                # Undo both the AI reply and the human's preceding move
                self.board.undo()
                self.board.undo()
            else:
                self._set_status("Nothing to undo.")
                return
        elif not self.board.undo():
            self._set_status("Nothing to undo.")
            return
        self._set_status("Undid last move.")
        self._update_all()

    def redo_move(self) -> None:
        self.search_generation += 1
        self.ai_thinking = False
        if not self.board.redo():
            self._set_status("Nothing to redo.")
            return
        # In Human vs AI mode, also replay the saved AI reply if present
        if self.mode_var.get() == "hvc" and self._is_ai_turn() and self.board.redo_stack:
            self.board.redo()
        self._set_status("Redid move.")
        self._update_all()
        self._maybe_trigger_ai()

    def save_dialog(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Quoridor Game",
            defaultextension=".json",
            filetypes=[("Quoridor Save", "*.json")],
        )
        if not path:
            return
        save_game(
            path,
            self.board,
            self.mode_var.get(),
            self.AI_LABEL_TO_KEY.get(self.ai_level_var.get(), self.ai_level_var.get().lower()),
            self.human_side_var.get(),
        )
        self._set_status(f"Saved game to {path}")

    def load_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Load Quoridor Game",
            filetypes=[("Quoridor Save", "*.json")],
        )
        if not path:
            return
        try:
            board, meta = load_game(path)
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))
            return
        self.search_generation += 1
        self.ai_thinking = False
        self.board = board
        self.size_var.set(board.size)
        self.walls_var.set(board.walls_per_player)
        self.mode_var.set(meta["mode"])
        raw_level = meta["ai_level"]
        self.ai_level_var.set(self.AI_LEVEL_LABELS.get(raw_level, raw_level))
        self.human_side_var.set(meta["human_player"])
        self.ai_combo.configure(state="readonly" if meta["mode"] == "hvc" else "disabled")
        self._compute_geometry()
        self._set_status(f"Loaded game from {path}")
        self._update_all()
        self._maybe_trigger_ai()


def run_gui() -> None:
    root = tk.Tk()
    QuoridorGUI(root)
    root.mainloop()
