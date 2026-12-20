"""
movelist.py  --  builds the 18 Rubik's cube moves.

THE BIG IDEA
------------
We store a cube as a list of 54 numbers, one per sticker (6 faces x 9 stickers).
A "move" is just a re-shuffling of that list: after a turn, the sticker that used
to be in slot 7 might now be in slot 12, and so on. So each move is a
PERMUTATION: a list of 54 numbers saying "which old slot does each new slot copy from?"

    new_state = old_state[perm]      # numpy fancy indexing: new[i] = old[perm[i]]

Typing 18 permutations of 54 numbers by hand is how bugs sneak in (the old version
had them). Instead we describe the cube as real 3D geometry, physically rotate the
stickers in code, and READ OFF the permutation. The computer does the tedious part.

HOW STICKERS ARE NUMBERED
-------------------------
Faces come in this order, 9 stickers each:

    U = 0-8,  R = 9-17,  F = 18-26,  D = 27-35,  L = 36-44,  B = 45-53
    (Up, Right, Front, Down, Left, Back)

Inside a face, sticker number = 3*row + col, looking straight at that face:

    0 1 2
    3 4 5      (4 is always the centre sticker; centres never move)
    6 7 8
"""
import numpy as np

# ---------------------------------------------------------------------------
# STEP 1: describe the cube in 3D
# ---------------------------------------------------------------------------

# The order matters: it decides which sticker numbers belong to which face.
FACES = ["U", "R", "F", "D", "L", "B"]

# Pick 3D axes:  x points right,  y points up,  z points toward YOU (the front).
# Each face has an "outward normal": an arrow pointing straight out of the face.
# e.g. the top face (U) points up (+y), the right face (R) points right (+x).
NORMALS = {
    "U": (0, 1, 0), "D": (0, -1, 0),
    "R": (1, 0, 0), "L": (-1, 0, 0),
    "F": (0, 0, 1), "B": (0, 0, -1),
}


def _sticker_position(face, row, col):
    """Return the (x, y, z) location of the sticker at (row, col) on `face`.

    The cube is 3 cubies wide, so each coordinate is -1, 0 or +1
    (-1 = left/bottom/back, 0 = middle, +1 = right/top/front).

    Each face is "read" the way you would look at it:
      - U is viewed from above, with the BACK edge at the top of the picture.
      - D is viewed from below, with the FRONT edge at the top of the picture.
      - R, F, L, B are viewed from outside, with the top edge at the top.
    That is why the formulas below differ face to face. The `row - 1` / `col - 1`
    turns row/col (0,1,2) into coordinates (-1,0,1); `1 - row` flips it so that
    row 0 (the top of the picture) becomes y = +1.
    """
    if face == "U":
        return (col - 1, 1, row - 1)    # top layer (y=+1); row 0 is the back (z=-1)
    if face == "R":
        return (1, 1 - row, 1 - col)    # right layer (x=+1); col 0 is the front (z=+1)
    if face == "F":
        return (col - 1, 1 - row, 1)    # front layer (z=+1)
    if face == "D":
        return (col - 1, -1, 1 - row)   # bottom layer (y=-1); row 0 is the front (z=+1)
    if face == "L":
        return (-1, 1 - row, col - 1)   # left layer (x=-1); col 0 is the back (z=-1)
    if face == "B":
        return (1 - col, 1 - row, -1)   # back layer (z=-1); col 0 is the right (x=+1)
    raise ValueError(face)


# A sticker is fully described by TWO things:
#   (position of the little cube it is stuck on,  which way it faces)
# We list all 54 in sticker-number order, so STICKERS[i] describes sticker i.
STICKERS = [
    (_sticker_position(f, r, c), NORMALS[f])
    for f in FACES        # faces in U, R, F, D, L, B order...
    for r in range(3)     # ...then rows 0-2...
    for c in range(3)     # ...then columns 0-2  => 54 stickers, numbered 0..53
]

# Reverse lookup: given (position, facing), which sticker number is it?
# Used after rotating a sticker to find out which slot it landed in.
INDEX_OF = {s: i for i, s in enumerate(STICKERS)}


# ---------------------------------------------------------------------------
# STEP 2: rotate stickers in 3D to build one move
# ---------------------------------------------------------------------------

def _rotate_cw(v, axis):
    """Rotate the 3D vector `v` a quarter turn CLOCKWISE around `axis`,
    where "clockwise" means as seen when looking at the face from outside the cube.

    `axis` is the face's outward normal. The maths is the standard 90-degree
    rotation formula (Rodrigues' rotation formula with the angle set to -90):

        rotated = n * (n . v)  -  (n x v)

    (`.` = dot product, `x` = cross product). You don't need to memorise it:
    it just spins the arrow `v` around `axis`. With whole numbers going in,
    whole numbers come out, so there is no rounding error.
    """
    n = np.array(axis)
    v = np.array(v)
    return tuple(int(x) for x in (n * np.dot(n, v) - np.cross(n, v)))


def _quarter_turn(face):
    """Return the permutation for ONE clockwise quarter turn of `face`.

    Plan: go through every sticker. If it sits in the layer being turned, spin it
    (both where it is AND which way it faces), then see which slot it ended up in.
    """
    axis = NORMALS[face]
    perm = np.arange(54)    # start as "nothing moves": perm[i] = i

    for src, (pos, normal) in enumerate(STICKERS):
        # np.dot(pos, axis) == 1 means this sticker's cubie is in the outermost
        # layer on the side of `face`. (E.g. for U the axis is (0,1,0), so this
        # is true exactly when y == 1: the top layer.) Stickers in the middle
        # or the opposite layer don't move.
        if np.dot(pos, axis) == 1:
            # Spin the position AND the facing direction. Rotating the facing
            # direction is what carries side-strip stickers onto the neighbouring
            # face (e.g. a sticker facing front ends up facing left).
            dest = INDEX_OF[(_rotate_cw(pos, axis), _rotate_cw(normal, axis))]

            # Sticker `src` moved INTO slot `dest`. In "new = old[perm]" form,
            # that means: the new value in slot dest comes from old slot src.
            perm[dest] = src
    return perm


def _compose(p, q):
    """Do permutation p first, then q, and return the single combined permutation.
    Because new = old[p] and then newer = new[q], we get newer = old[p][q] = old[p[q]]."""
    return p[q]


def _build_tables():
    """Make all 18 moves from the 6 quarter turns.

    For each face F we make three moves:
        F   clockwise quarter turn            (built from geometry above)
        F2  half turn  = quarter turn done twice
        F'  anticlockwise = clockwise done three times
            (three clockwise quarters equal one anticlockwise quarter)
    "'" is read "prime" and means anticlockwise.
    """
    tables = {}
    for f in FACES:
        p1 = _quarter_turn(f)          # F
        p2 = _compose(p1, p1)          # F2
        p3 = _compose(p2, p1)          # F'
        tables[f] = p1
        tables[f + "'"] = p3
        tables[f + "2"] = p2
    return tables


# ---------------------------------------------------------------------------
# STEP 3: the things other files actually import
# ---------------------------------------------------------------------------

# Dictionary: move name -> permutation, e.g. MOVE_TABLES["R'"].
# Use it like:   new_state = state[MOVE_TABLES["R'"]]
MOVE_TABLES = _build_tables()

# The 18 names as a list, in a fixed order: U, U', U2, R, R', R2, ...
# A move's position in this list is its "move number" (0-17); the neural-net
# solver and the beam search refer to moves by that number.
MOVE_NAMES = list(MOVE_TABLES.keys())

# All 18 permutations stacked into one 2D array of shape (18, 54).
# Row m is the permutation for MOVE_NAMES[m]. Lets us apply ALL 18 moves to a
# whole batch of cubes in one numpy operation: states[:, MOVE_PERMS].
MOVE_PERMS = np.stack([MOVE_TABLES[m] for m in MOVE_NAMES])


def _inverse_name(m):
    """Name of the move that undoes m:  U <-> U',  U2 <-> U2 (a half turn undoes itself)."""
    suffix = m[1:]                                   # "" , "'" or "2"
    return m[0] + {"": "'", "'": "", "2": "2"}[suffix]


# INVERSE_INDEX[m] = move number of the move that undoes move number m.
# Handy for avoiding pointless "U then U'" sequences.
INVERSE_INDEX = np.array([MOVE_NAMES.index(_inverse_name(m)) for m in MOVE_NAMES])

# FACE_OF_MOVE[m] = which face (0-5) move number m turns.
# Used by scramble() so it never turns the same face twice in a row
# (e.g. "U then U2" is just another single U move, so it adds nothing new).
FACE_OF_MOVE = np.array([FACES.index(m[0]) for m in MOVE_NAMES])
