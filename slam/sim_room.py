from types import SimpleNamespace

import numpy as np
from sahara_slam import ANGLES
from scan_bridge import PACKET


WALLS = [
    ((-2, -1.4), (2.7, -1.4)),
    ((2.7, -1.4), (2.7, 1.9)),
    ((2.7, 1.9), (-2, 1.9)),
    ((-2, 1.9), (-2, -1.4)),
    ((1.35, 0.30), (1.35, 1.05)),
    ((1.35, 1.05), (0.85, 1.05))
]


def point(angle, distance):
    return SimpleNamespace(angle=angle, range=distance)


def room_packet(x=0, y=0, yaw=0):
    angles = ANGLES + yaw
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    nearest = np.full(360, np.inf)

    for start, stop in WALLS:
        offset = np.asarray(start) - [x, y]
        edge = np.subtract(stop, start)
        det = direction[:, 0] * edge[1] - direction[:, 1] * edge[0]

        valid = abs(det) > 1e-9
        denom = np.where(valid, det, 1)
        t = (offset[0] * edge[1] - offset[1] * edge[0]) / denom
        u = (offset[0] * direction[:, 1] - offset[1] * direction[:, 0]) / denom

        hits = valid & (t > 0.25) & (t <= 5) & (u >= 0) & (u <= 1)
        nearest[hits] = np.minimum(nearest[hits], t[hits])

    mm = np.rint(1000 * np.where(np.isfinite(nearest), nearest, 0)).astype(int)
    return PACKET.pack(*mm)


def square():
    corners = np.array([[0, 0], [0.65, 0], [0.65, 0.65], [0, 0.65], [0, 0]])
    poses = []

    for a, b in zip(corners, corners[1:]):
        poses.extend((x, y, 0) for x, y in np.linspace(a, b, 14, endpoint=False))

    return poses + [(0, 0, 0)]
