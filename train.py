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


def compute_rewards(state):
    d0 = heuristic_distance(state)
    rewards = []

    for move in MOVE_NAMES:
        next_state = apply_move(state, move)
        d1 = heuristic_distance(next_state)
        rewards.append(d1 - d0)  # positive = closer to solved

    return np.array(rewards, dtype=np.float32)


X_init = one_hot_encode(SOLVED).reshape(1, -1)
y_init = compute_rewards(SOLVED).reshape(1, -1)
model.partial_fit(X_init, y_init)


for step in range(2000):
    X_batch = []
    y_batch = []

    for _ in range(64):
        s = scramble()
        X_batch.append(one_hot_encode(s)[0])
        y_batch.append(compute_rewards(s))

    X_batch = np.array(X_batch)
    y_batch = np.array(y_batch)

    model.partial_fit(X_batch, y_batch)

    if step % 200 == 0:
        loss = np.mean((model.predict(X_batch) - y_batch)**2)
        print(f"step {step}, loss {loss:.4f}")