"""Re-extract the paper's path features, using its exact probability inputs."""
from functools import cache
import sys

import numpy as np

from pathlens_inputs import ENGINE, resolve


MAIN = 'pathprob-improve-20261019/data/author_probabilities'
UPX = 'pathprob-generalize-20261019/data/models_original_behavior/upx2025/probabilities.txt'
VOX = 'pathprob-generalize-20261019/data/models_original_behavior/vox2025/probabilities.txt'
SUPPLEMENTAL = {'upx2025_pre_event': UPX, 'vox2025_pre_event': VOX}


@cache
def detector(table):
    sys.path.insert(0, str(ENGINE))
    from detect import Detector
    return Detector(resolve(table))


def compute_features(name, source, select=slice(None)):
    encoded = source['paths'][select]
    paths = [tuple(map(int, value.split('|'))) for value in encoded]
    expected = source['X'][select]
    data = np.asarray(detector(SUPPLEMENTAL.get(name, MAIN)).features(paths))
    if not np.array_equal(expected, data):
        raise ValueError(f'{name}: recalculated features differ from the manuscript input')
    return data
