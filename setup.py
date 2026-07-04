import numpy as np
import random
from movelist import MOVE_TABLES

from sklearn.neural_network import MLPRegressor

model = MLPRegressor(hidden_layer_sizes = (256, 256), activation = "relu", solver= "adam", max_iter = 1, warm_start = True)

COLOURS = ["W", "R", "B", "O", "G", "Y"]  # defining the moves

def solved_cube():
    # 6 faces × 9 stickers each
    print(np.array([c for c in COLOURS for _ in range(9)]))
    return

def one_hot_encode(state):
    mapping = {c: i for i, c in enumerate(COLOURS)}
    idxs = np.array([mapping[c] for c in state])
    one_hot = np.eye(len(COLOURS))[idxs]  # 1 dimensional vector
    return one_hot.flatten()  


solved_cube()

#add all of my moves

U_perm = np.array([
    6,3,0,7,4,1,8,5,2,   # U face rotated
    9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,
    27,28,29,30,31,32,33,34,35,
    36,37,38,39,40,41,42,43,44,
    45,46,47,48,49,50,51,52,53
])

move_table= {"U:": U_perm}

MOVE_NAMES = list(move_table.keys())

def apply_move(state, move):
    perm = move_table[move]
    return state[perm] #make move function



def scramble(n_moves=5):
    state = solved_cube()
    for _ in range(n_moves):
        move = random.choice(list(MOVE_TABLES.keys()))
        state = apply_move(state, move)
    return state


def heuristic_distance(state):
    return np.sum(state == solved_cube()) #how close are we to a complete cube?


def compute_rewards(state):
    d0 = heuristic_distance(state)
    rewards = []

    for move in MOVE_NAMES:
        next_state = apply_move(state, move)
        d1 = heuristic_distance(next_state)
        rewards.append(d1 - d0)  # positive = closer to solved

    return np.array(rewards, dtype=np.float32)


X_init = one_hot_encode(solved_cube()).reshape(1, -1)
y_init = compute_rewards(solved_cube()).reshape(1, -1)
model.partial_fit(X_init, y_init)


for step in range(2000):
    X_batch = []
    y_batch = []

    for _ in range(64):
        s = scramble()
        X_batch.append(one_hot_encode(s))
        y_batch.append(compute_rewards(s))

    X_batch = np.array(X_batch)
    y_batch = np.array(y_batch)

    model.partial_fit(X_batch, y_batch)

    if step % 200 == 0:
        loss = np.mean((model.predict(X_batch) - y_batch)**2)
        print(f"step {step}, loss {loss:.4f}")