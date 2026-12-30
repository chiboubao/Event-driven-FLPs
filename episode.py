"""
The environment at work: an episode of random moves, as an animated picture.

  python episode.py                                       20 moves with 9 workstations
  python episode.py --workstations 25 --moves 40          4, 9, 16, 25, 36 or 49 workstations

Prints each move with its cost and its reward, and writes runs/episode.gif. The pictures are the display of the environment,
env.render(): green = corner of a site, blue = reference corner of a workstation, red = pickup (P) or delivery (D) point,
purple = two points at the same place. The numbers on the aisles are distances.
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image

from flp.problem.demand_changes import demand_of, random_mix
from flp.problem.environment import FLPEnv
from flp.settings import RUNS


def save_gif(images, path, seconds=0.8):
    """The palette holds the few colours of the pictures, and their mixes with white for the edges of the texts."""
    colors = [255 * np.array(to_rgb(name)) for name in ('black', 'grey', 'green', 'blue', 'red', 'purple')]
    mixes = [color + (255 - color) * k / 8 for color in colors for k in range(8)] + [np.full(3, 255.0)]
    palette = Image.new('P', (1, 1))
    palette.putpalette(np.rint(mixes).astype(int).ravel().tolist())
    frames = [Image.fromarray(image).quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 * seconds), loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workstations', type=int, default=9, choices=(4, 9, 16, 25, 36, 49))
    parser.add_argument('--moves', type=int, default=20)
    parser.add_argument('--seed', type=int, default=28409, help='another number gives another demand and other moves (default: the picture of the README)')
    parser.add_argument('--out', type=Path, default=RUNS / 'episode.gif')
    args = parser.parse_args()

    n, rng = args.workstations, np.random.default_rng(args.seed)
    env = FLPEnv(n, episode_length=args.moves)
    env.reset(demand_of(random_mix(n, rng), n))            # a random product mix; the first layout is the default one
    print(f'{n} workstations, {env.n_actions} possible moves, cost of the default layout {env.cost:.0f}\n')
    images, done = [env.render()], False
    while not done:
        action = int(rng.integers(env.n_actions))
        observation, reward, done = env.step(action)
        images.append(env.render())
        print(f'{env.t:>3}  {env.action_names[action]:<36}cost {env.cost:>6.0f}   reward {reward:+.3f}')
    save_gif(images, args.out)
    print(f'\nsaved in {args.out}')


if __name__ == '__main__':
    main()
