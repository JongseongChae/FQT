"""Download the OGBench datasets used in the paper.

The datasets are saved in `~/.ogbench/data` and shared by all five tasks of each environment.
"""

import ogbench
from absl import app

DATASET_NAMES = [
    'antmaze-large-navigate-v0',
    'antmaze-giant-navigate-v0',
    'humanoidmaze-medium-navigate-v0',
    'humanoidmaze-large-navigate-v0',
    'antsoccer-arena-navigate-v0',
    'cube-single-play-v0',
    'cube-double-play-v0',
    'scene-play-v0',
    'puzzle-3x3-play-v0',
    'puzzle-4x4-play-v0',
]


def main(_):
    ogbench.download_datasets(DATASET_NAMES)


if __name__ == '__main__':
    app.run(main)
