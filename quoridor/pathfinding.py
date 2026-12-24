from collections import deque
from typing import List, Optional, Tuple

# Direction bit flags matching QuoridorBoard.blocked
UP = 1
DOWN = 2
LEFT = 4
RIGHT = 8


def shortest_path_length(
    size: int,
    blocked: List[int],
    start: Tuple[int, int],
    goal_row: int,
) -> int:
    """Return the minimum number of orthogonal steps from start to goal_row, or -1 if unreachable."""
    sr, sc = start
    if sr == goal_row:
        return 0

    start_idx = sr * size + sc
    goal_start = goal_row * size
    goal_end = goal_start + size

    dist = [-1] * (size * size)
    dist[start_idx] = 0
    queue = deque([start_idx])

    while queue:
        idx = queue.popleft()
        d = dist[idx] + 1
        b = blocked[idx]

        if not (b & UP):
            nxt = idx - size
            if dist[nxt] == -1:
                if goal_start <= nxt < goal_end:
                    return d
                dist[nxt] = d
                queue.append(nxt)

        if not (b & DOWN):
            nxt = idx + size
            if dist[nxt] == -1:
                if goal_start <= nxt < goal_end:
                    return d
                dist[nxt] = d
                queue.append(nxt)

        if not (b & LEFT):
            nxt = idx - 1
            if dist[nxt] == -1:
                if goal_start <= nxt < goal_end:
                    return d
                dist[nxt] = d
                queue.append(nxt)

        if not (b & RIGHT):
            nxt = idx + 1
            if dist[nxt] == -1:
                if goal_start <= nxt < goal_end:
                    return d
                dist[nxt] = d
                queue.append(nxt)

    return -1


def has_path(
    size: int,
    blocked: List[int],
    start: Tuple[int, int],
    goal_row: int,
) -> bool:
    """Return True if any path exists from start to goal_row."""
    return shortest_path_length(size, blocked, start, goal_row) != -1


def shortest_path(
    size: int,
    blocked: List[int],
    start: Tuple[int, int],
    goal_row: int,
) -> Optional[List[Tuple[int, int]]]:
    """Return one shortest path of (row, col) squares from start to goal_row, or None if blocked."""
    sr, sc = start
    if sr == goal_row:
        return [start]

    start_idx = sr * size + sc
    goal_start = goal_row * size
    goal_end = goal_start + size

    parent = [-1] * (size * size)
    parent[start_idx] = start_idx
    queue = deque([start_idx])
    found = -1

    while queue:
        idx = queue.popleft()
        b = blocked[idx]

        # Prefer moving toward the goal row first so greedy paths look natural
        if goal_row > sr:
            order = (
                (DOWN, size),
                (LEFT, -1),
                (RIGHT, 1),
                (UP, -size),
            )
        else:
            order = (
                (UP, -size),
                (LEFT, -1),
                (RIGHT, 1),
                (DOWN, size),
            )

        for bit, offset in order:
            if not (b & bit):
                nxt = idx + offset
                if parent[nxt] == -1:
                    parent[nxt] = idx
                    if goal_start <= nxt < goal_end:
                        found = nxt
                        break
                    queue.append(nxt)
        if found != -1:
            break

    if found == -1:
        return None

    path: List[Tuple[int, int]] = []
    cur = found
    while cur != start_idx:
        path.append((cur // size, cur % size))
        cur = parent[cur]
    path.append(start)
    path.reverse()
    return path
