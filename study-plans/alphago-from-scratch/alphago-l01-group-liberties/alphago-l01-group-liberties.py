import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    b = np.array(board)  # a copy, so the input is preserved
    n = b.shape[0]
    color = b[row, col]

    group = {(row, col)}
    liberties = set()
    stack = [(row, col)]

    while stack:
        r, c = stack.pop()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if not (0 <= nr < n and 0 <= nc < n):
                continue  # off the board
            if b[nr, nc] == 0:
                liberties.add((nr, nc))
            elif b[nr, nc] == color and (nr, nc) not in group:
                group.add((nr, nc))
                stack.append((nr, nc))

    return sorted(map(list, group)), sorted(map(list, liberties))
