#what I want is a random scrambled cube with the model and then solve

import train
from movelist import *

import argparse
from pathlib import Path
import joblib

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
