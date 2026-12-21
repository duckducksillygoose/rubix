RUBIK'S CUBE SOLVER (MLP + BEAM SEARCH)
======================================

A 3x3 Rubik's cube solver that uses a small neural network to estimate how far a cube is from solved, then searches for a solution using those estimates. Built with NumPy and scikit-learn.

HOW IT WORKS
------------

1. Cube state. A cube is 54 sticker colours (6 faces x 9), stored as a NumPy array of ids 0-5. Faces are ordered U, R, F, D, L, B.
2. Moves. There are 18 moves (U, U', U2, and the same for R, F, D, L, B). Each move is a permutation of the 54 slots, generated from 3D sticker geometry in movelist.py instead of typed by hand.
3. Training data. Scramble a solved cube by k random moves and label the result with k, an estimate of its distance from solved. Scrambles never turn the same face twice in a row, so moves can't cancel.
4. Model. An MLPRegressor (two hidden layers, 512 and 256 units) takes the one-hot encoded cube (324 inputs) and predicts the number of moves from solved.
5. Solver. Beam search: from the cubes currently held, try all 18 moves, ask the model which results look closest to solved, keep the best 1000, and repeat until a cube is solved.

FILES
-----

  movelist.py: Generates the 18 move permutations from cube geometry
  train.py: Cube helpers, scrambling, training, beam search solver and evaluation
  visualize.py: Draws the cube, animates solutions, plots training and solve-rate charts
  test_moves.py: Sanity tests for the move tables
  NOTES.md: Project notes and the original plan

SETUP
-----

    pip install -r requirements.txt

Requires Python 3 with numpy, scikit-learn, joblib and matplotlib.

USAGE
-----

Check the moves are correct first:

    python test_moves.py

You should see ALL TESTS PASSED. Then train, evaluate and generate the pictures (about a minute):

    python train.py

This saves:

- model.joblib: the trained network
- training_curve.png: training loss and validation error over time
- solve_rates.png: percentage solved at each scramble depth
- solution.gif: an animated example solve

To solve a cube with a saved model (in Python):

    import joblib
    from train import scramble, solve

    model = joblib.load("model.joblib")
    cube, _ = scramble(6)
    print(solve(model, cube))     # e.g. ['U', "R'", 'F2', ...]

RESULTS
-------

Beam width 1000, 30 random scrambles per depth:

  Scramble depths 1 to 8: 30/30 solved at every depth

Beyond the training depth (beam width 3000, 10 scrambles each): depth 10 solved 10/10, depth 12 solved 5/10, depth 14 solved 1/10.

LIMITATIONS
-----------

- The model trains on scrambles of up to 8 moves, so it gets unreliable beyond that.
- The label (scramble depth) is only an upper bound on the true distance.
- At shallow depths, part of the success comes from the beam search covering a large share of reachable cubes, not only from the model.
- It does not find shortest solutions in general.

IDEAS FOR NEXT STEPS
--------------------
Maybe A star search? Also visualisation
- DeepCubeA-style training: target = 1 + the smallest predicted distance among a cube's 18 neighbours, which removes the depth limit.
- A* or weighted A* search instead of beam search.
- Move to PyTorch for faster training.
