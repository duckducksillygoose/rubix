#writing some tests, sanity checks

"""Sanity tests for the move tables. Run:  python test_moves.py"""
import numpy as np
from movelist import MOVE_TABLES, MOVE_NAMES, FACES

IDENT = np.arange(54)
SOLVED = np.repeat(np.arange(6), 9)  # colour id per sticker, faces U R F D L B


def apply(state, seq):
    for m in seq.split():
        state = state[MOVE_TABLES[m]]
    return state


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ALL TESTS PASSED")