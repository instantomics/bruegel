import numpy as np

import math

def manhattan(x, y):
    return np.abs(x - y[..., None])


def angular(x, y):
    return np.abs((((x - y[..., None]) + math.pi) % (math.tau)) - math.pi)

def gaussian(distance):
    return np.exp(-(distance**2) / 2) / 2.506

def weight(x, knot, basis = gaussian, distance = angular, bw = 1.0):
    weights = basis(bw[..., None] * distance(knot, x))
    weights = weights / weights.sum(-1)[..., None]  # -1 refers to the knot dimension
    return weights