import numpy as np


def angle_to_cos_sin(angle):
    radians = np.deg2rad(angle)
    return np.cos(radians), np.sin(radians)
