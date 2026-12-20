import numpy as np
import random
from movelist import MOVE_NAMES, MOVE_PERMS, FACE_OF_MOVE
import joblib

from sklearn.neural_network import MLPRegressor
import time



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

def train(steps=1500, batch=256, max_depth=8, log_every=250):
#main training function, might build a param dist later
    model = MLPRegressor(hidden_layer_sizes=(512, 256),activation="relu",solver="adam",learning_rate_init=1e-3,random_state=0)

    history = {"step": [], "loss": [], "val_step": [], "val_mae": []}
    t0 = time.time()
    for step in range(steps):
        X, y = make_batch(batch, max_depth)
        model.partial_fit(one_hot_encode(X), y)
        history["step"].append(step)
        history["loss"].append(model.loss_)
        if step % log_every == 0 or step == steps - 1:
            Xv, yv = make_batch(1000, max_depth)               # fresh cubes to test on
            mae = np.abs(model.predict(one_hot_encode(Xv)) - yv).mean()
            history["val_step"].append(step)
            history["val_mae"].append(mae)
            pct = 100 * (step + 1) / steps
            print(f"[{pct:3.0f}%] step {step + 1:5d}/{steps}  loss {model.loss_:.4f}  "
                  f"val error {mae:.3f} moves  ({time.time() - t0:.0f}s)")
    return model, history

def solve(model, start, beam_width=1000, max_steps=14):
#beam search
    if is_solved(start)[0]:
        return []
    states = start.reshape(1, 54)     # cubes currently in the beam
    paths = [[]]                      # moves that led to each cube
    seen = {start.tobytes()}          # cubes already visited
    for _ in range(max_steps):
        # all 18 moves on all beam cubes at once -> (beam*18, 54)
        children = states[:, MOVE_PERMS].reshape(-1, 54)

        parents = np.repeat(np.arange(len(states)), len(MOVE_NAMES))

        move_ids = np.tile(np.arange(len(MOVE_NAMES)), len(states))

        # did any child reach solved? then return the moves
        solved_idx = np.flatnonzero(is_solved(children))
        if len(solved_idx):
            i = solved_idx[0]

            return [MOVE_NAMES[m] for m in paths[parents[i]]] + [MOVE_NAMES[move_ids[i]]]

        # drop cubes we've seen before
        keep = []
        for i, row in enumerate(children):
            key = row.tobytes()
            if key not in seen:
                seen.add(key)
                keep.append(i)

        keep = np.array(keep)
        children, parents, move_ids = children[keep], parents[keep], move_ids[keep]

        # keep the children the network thinks are closest to solved
        scores = model.predict(one_hot_encode(children))
        order = np.argsort(scores)[:beam_width]


        paths = [paths[parents[i]] + [move_ids[i]] for i in order]
        states = children[order]
    return None


def check_solution(start, move_names):#sanity check
    s = start.copy()
    for m in move_names:
        s = apply_move(s, m)
    return bool(is_solved(s)[0])

def evaluate(model, depths=(1, 2, 3, 4, 5, 6, 7, 8), trials=30, beam_width=1000):

    print(f"\nsolve rate (beam width {beam_width}, {trials} random scrambles per depth)")
    results = []

    for d in depths:
        
        ok, lengths, t0 = 0, [], time.time()
        for _ in range(trials):
            s, _ = scramble(d)
            sol = solve(model, s, beam_width=beam_width)
            if sol is not None and check_solution(s, sol):
                ok += 1
                lengths.append(len(sol))
                results.append((d, ok, trials))
        avg = f"{np.mean(lengths):.1f}" if lengths else "-"
        print(f"  depth {d}: {ok}/{trials} solved, avg solution length {avg}, "
              f"{(time.time() - t0) / trials:.2f}s per solve")

    return results



if __name__ == "__main__":
 

    model, history = train()
    joblib.dump(model, "model.joblib")     # save so we don't have to retrain
    # -> training_curve.png

    results = evaluate(model)
    # -> solve_rates.png

    # Solve one example scramble and animate the answer -> solution.gif
    demo, _ = scramble(7)
    answer = solve(model, demo)
