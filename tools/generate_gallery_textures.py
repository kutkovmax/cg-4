"""Generate restrained, tileable BMP materials for the shadow demo room."""

from pathlib import Path
from PIL import Image
import math
import random


ROOT = Path(__file__).resolve().parents[1] / "assets"
SIZE = 128
rng = random.Random(42)


def write(name, pixel):
    image = Image.new("RGB", (SIZE, SIZE))
    image.putdata([pixel(x, y) for y in range(SIZE) for x in range(SIZE)])
    image.save(ROOT / name, format="BMP")


def stone(x, y):
    grain = rng.randint(-7, 7)
    vein = 9 if abs(math.sin(x * 0.045 + y * 0.12 + math.sin(y * 0.08))) > 0.985 else 0
    v = grain + vein
    return 183 + v, 185 + v, 189 + v


def wall(x, y):
    grain = rng.randint(-4, 4)
    joint = -15 if x < 3 or x > 124 or y < 2 or y > 125 else 0
    v = grain + joint
    return 112 + v, 128 + v, 142 + v


def floor(x, y):
    grain = rng.randint(-5, 5)
    joint = -30 if x < 3 or x > 124 or y < 3 or y > 124 else 0
    v = grain + joint
    return 165 + v, 169 + v, 174 + v


write("gallery_stone.bmp", stone)
write("gallery_wall.bmp", wall)
write("gallery_floor.bmp", floor)
