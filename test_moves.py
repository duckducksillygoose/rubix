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

def test_all_are_permutations():
    #each number should appear exactly once.
    for m, p in MOVE_TABLES.items():
        assert sorted(p) == list(range(54)), m   # `m` is shown if it fails

def test_move_orders():
    #Basic turn arithmetic that must hold for every face:
     # - four quarter turns   -> back to start
     # - a half turn twice    -> back to start
    #a move then its undo -> back to start
      #- two quarter turns    -> same as one half turn

    for f in FACES:
        s = SOLVED.copy()
        assert (apply(s, f + " " + f + " " + f + " " + f) == s).all()   # F F F F
        assert (apply(s, f + "2 " + f + "2") == s).all()                # F2 F2
        assert (apply(s, f + " " + f + "'") == s).all()                 # F F'
        assert (apply(s, f + " " + f) == apply(s, f + "2")).all()       # F F == F2

    print("move orders ok")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ALL TESTS PASSED")