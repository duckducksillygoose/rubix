#what I want is a random scrambled cube with the model and then solve

import train
from movelist import *

import argparse
from pathlib import Path
import joblib

from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).resolve().parent


#import image stuff

RGB = [
    (245, 245, 245),  # white
    (200, 35, 50),    # red
    (0, 160, 80),     # green
    (255, 214, 0),    # yellow
    (255, 125, 0),    # orange
    (20, 85, 200),    # blue
]


WIDTH, HEIGHT = 900, 480
SS = 2  # draw at 2x size, then shrink

BACKGROUND = (24, 26, 32)
PLASTIC = (8, 8, 10)
TEXT = (235, 236, 240)
DIM = (120, 124, 136)
ACCENT = (255, 205, 70)

def draw_net(draw, state):
#unfold
    layout = {"U": (1, 0), "L": (0, 1), "F": (1, 1),
              "R": (2, 1), "B": (3, 1), "D": (1, 2)}   # (column, row) of each face
    cell, gap, x0, y0 = 30, 6, 485, 120
    for f, name in enumerate(FACES):
        col, row = layout[name]
        fx = x0 + col * (3 * cell + gap)
        fy = y0 + row * (3 * cell + gap)
        for i in range(9):
            r, c = divmod(i, 3)
            box = [(fx + c * cell) * SS, (fy + r * cell) * SS,
                   (fx + (c + 1) * cell) * SS, (fy + (r + 1) * cell) * SS]
            draw.rectangle(box, fill=RGB[state[9 * f + i]],
                           outline=PLASTIC, width=2 * SS)

def rotation(axis, angle):
    """3x3 matrix rotating by `angle` radians around `axis` (right-hand rule)."""
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


VIEW = rotation((1, 0, 0), np.radians(28)) @ rotation((0, 1, 0), np.radians(-35))

def to_screen(points):
#orthographics
    p = points @ VIEW.T
    scale, cx, cy = 76, 235, 290
    return [((cx + scale * x) * SS, (cy - scale * y) * SS) for x, y, _ in p]


def square(centre, normal, half):

    u = np.roll(np.abs(normal), 1)
    v = np.cross(normal, u)
    return np.array([centre + half * (a * u + b * v)
                     for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def draw_block(draw, state, lo, hi, axis, spin):

    bounds = np.array([[-1.5, 1.5]] * 3)
    k = int(np.flatnonzero(axis)[0])
    bounds[k] = sorted((lo * axis[k], hi * axis[k]))
    middle = bounds.mean(axis=1)
    half = (bounds[:, 1] - bounds[:, 0]) / 2

    for normal in NORMALS.values():
        n = np.array(normal, dtype=float)
        if (VIEW @ spin @ n)[2] <= 1e-9:      # facing away from the camera
            continue

        # black plastic side of the slab
        i = int(np.flatnonzero(n)[0])
        u, v = np.eye(3)[(i + 1) % 3], np.eye(3)[(i + 2) % 3]
        corners = [middle + n * half[i] + a * u * half[(i + 1) % 3]
                   + b * v * half[(i + 2) % 3]
                   for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        draw.polygon(to_screen(np.array(corners) @ spin.T), fill=PLASTIC)

        # stickers on that side which belong to this slab
        for slot, (pos, facing) in enumerate(STICKERS):
            if facing != normal or not lo - 0.1 < np.dot(pos, axis) < hi + 0.1:
                continue
            centre = np.array(pos) + 0.5 * n
            quad = square(centre, n, 0.43) @ spin.T
            draw.polygon(to_screen(quad), fill=RGB[state[slot]])

def draw_cube(draw, state, face=None, angle=0.0):
    still = np.eye(3)
    if face is None:
        draw_block(draw, state, -1.5, 1.5, np.array([0, 1, 0]), still)
        return
    axis = np.array(NORMALS[face])
    blocks = [(-1.5, 0.5, still), (0.5, 1.5, rotation(axis, angle))]
    # Painter's algorithm: draw the block further from the camera first.
    if (VIEW @ axis)[2] < 0:
        blocks.reverse()
    for lo, hi, spin in blocks:
        draw_block(draw, state, lo, hi, axis, spin)



def font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size * SS)
    except OSError:                       # not installed: use Pillow's built-in
        return ImageFont.load_default(size * SS)


def render(state, title, moves, current, face=None, angle=0.0):
    """One GIF frame. `current` is the index in `moves` being performed."""
    img = Image.new("RGB", (WIDTH * SS, HEIGHT * SS), BACKGROUND)
    draw = ImageDraw.Draw(img)
    draw.text((30 * SS, 22 * SS), title, font=font(26), fill=TEXT)

    x = 30 * SS
    for i, move in enumerate(moves):
        colour = ACCENT if i == current else TEXT if i < current else DIM
        draw.text((x, 66 * SS), move, font=font(22), fill=colour)
        x += draw.textlength(move, font=font(22)) + 16 * SS

    draw_cube(draw, state, face, angle)
    draw_net(draw, state)
    return img.resize((WIDTH, HEIGHT), Image.LANCZOS)


class Gif:
    def __init__(self):
        self.frames, self.times = [], []

    def add(self, image, ms):
        self.frames.append(image)
        self.times.append(ms)

    def play(self, state, title, moves, steps, ms):
        """Animate `moves` starting from `state`; return the final state."""
        for i, move in enumerate(moves):
            face, suffix = move[0], move[1:]
            # clockwise seen from outside = negative angle about the face normal
            total = {"": -90, "'": 90, "2": -180}[suffix]
            n = steps * (2 if suffix == "2" else 1)
            for k in range(n):
                t = k / n
                eased = t * t * (3 - 2 * t)       # slow start, slow finish
                self.add(render(state, title, moves, i, face,
                                np.radians(total * eased)), ms)
            state = state[MOVE_TABLES[move]]
            self.add(render(state, title, moves, i), ms * 3)
        return state

    def save(self, path):
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:],
                            duration=self.times, loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser(description="Solve and animate a random cube.")
    ap.add_argument("--depth", type=int, default=7, help="scramble length")
    ap.add_argument("--seed", type=int, help="omit for a different cube each run")
    ap.add_argument("--beam", type=int, default=1000, help="beam search width")
    ap.add_argument("--model", default=HERE / "model.joblib")
    ap.add_argument("--out", default="solution.gif")
    args = ap.parse_args()

    seed = args.seed
    if seed is None:
        seed = int(np.random.default_rng().integers(1_000_000))
    train.RNG = np.random.default_rng(seed)   # train.py fixes seed 0 by default

    model = joblib.load(args.model)
    start, ids = train.scramble(args.depth)
    scramble_moves = [MOVE_NAMES[m] for m in ids]
    print(f"seed     : {seed}")
    print(f"scramble : {' '.join(scramble_moves)}")

    solution = train.solve(model, start, beam_width=args.beam,
                           max_steps=max(14, args.depth + 4))
    if solution is None:
        raise SystemExit("No solution found. Try a bigger --beam or a smaller --depth.")
    assert train.check_solution(start, solution)
    print(f"solution : {' '.join(solution) or '(already solved)'}")

    gif = Gif()
    gif.add(render(start, "Scrambled", solution, -1), 1500)
    state = gif.play(start, "Solving", solution, steps=10, ms=50)
    assert train.is_solved(state)[0]
    gif.add(render(state, f"Solved in {len(solution)} moves",
                   solution, len(solution)), 3000)
    gif.save(args.out)
    print(f"saved    : {args.out} ({len(gif.frames)} frames)")


if __name__ == "__main__":
    main()
