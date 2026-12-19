import numpy as np
import random
from movelist import MOVE_NAMES, MOVE_PERMS, FACE_OF_MOVE

from sklearn.neural_network import MLPRegressor

model = MLPRegressor(hidden_layer_sizes = (256, 256), activation = "relu", solver= "adam", max_iter = 1, warm_start = True)

COLOURS = ["W", "R", "G", "Y", "O", "B"]  # defining the moves
#opposite faces now get opposite colours

SOLVED = np.repeat(np.arange(6), 9).astype(np.int8)


def one_hot_encode(states):
    #turns cubes into 0/1 vectors
    states = np.atleast_2d(states)
    return np.eye(6, dtype=np.float32)[states].reshape(len(states), -1)


#add all of my moves

def apply_move(state, move):
    return state[MOVE_PERMS[MOVE_NAMES.index(move)]]

def is_solved(states):
    return (np.atleast_2d(states) == SOLVED).all(axis=1)

RNG = np.random.default_rng(0)   # fixed seed: every run gives the same results


def scramble(depth):

    state = SOLVED.copy()
    moves = []
    last_face = -1
    for _ in range(depth):
        while True:
            m = RNG.integers(len(MOVE_NAMES))
            if FACE_OF_MOVE[m] != last_face:
                break
        state = state[MOVE_PERMS[m]]
        moves.append(m)
        last_face = FACE_OF_MOVE[m]
    return state, moves

def heuristic_distance(state):
    return np.sum(state == SOLVED) #how close are we to a complete cube?


def make_batch(n, max_depth):
#make n practice cubes
    X = np.empty((n, 54), dtype=np.int8)
    y = np.empty(n, dtype=np.float32)
    for i in range(n):
        d = 0 if RNG.random() < 0.02 else int(RNG.integers(1, max_depth + 1))
        X[i], _ = scramble(d)
        y[i] = d
    return X, y