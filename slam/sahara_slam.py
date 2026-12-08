import argparse
import math
import socket
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

if __package__:
    from .scan_bridge import ADDRESS, PACKET
else:
    from scan_bridge import ADDRESS, PACKET


ANGLES = np.deg2rad(np.arange(360))
DIRECTIONS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def cloud(packet):
    """Convert one scan into forward-X, left-Y points in metres."""
    mm = np.array(PACKET.unpack(packet))
    valid = (mm >= 250) & (mm <= 5000)
    return DIRECTIONS[valid] * mm[valid, None] / 1000


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def transform(points, pose):
    return points @ rotation(pose[2]).T + pose[:2]


def compose(a, b):
    return np.r_[transform(b[:2], a), wrap(a[2] + b[2])]


def relative(a, b):
    return np.r_[rotation(-a[2]) @ (b[:2] - a[:2]), wrap(b[2] - a[2])]


def match(reference, moving, seed, gate=0.30):
    """Estimate the moving scan's pose in the reference scan's frame."""
    if min(len(reference), len(moving)) < 35:
        return None

    tree = cKDTree(reference)
    pose = np.array(seed, dtype=float)

    for _ in range(35):
        moved = transform(moving, pose)
        distance, index = tree.query(moved)
        good = distance < gate

        if good.sum() < max(30, 0.60 * len(moving)):
            return None

        # Remove the worst matches, including some returns from moving people.
        good &= distance <= np.quantile(distance[good], 0.85) + 1e-9
        src = moved[good]
        dst = reference[index[good]]

        x = src - src.mean(axis=0)
        y = dst - dst.mean(axis=0)

        # A single straight wall gives weak information about motion along it.
        if np.linalg.eigvalsh(x.T @ x / len(x))[0] < 0.01:
            return None

        cross = np.sum(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])
        angle = math.atan2(cross, np.sum(x * y))
        shift = dst.mean(axis=0) - rotation(angle) @ src.mean(axis=0)

        pose = compose(np.r_[shift, angle], pose)

        if np.linalg.norm(shift) < 0.0005 and abs(angle) < 0.0005:
            break

    moved = transform(moving, pose)
    forward = tree.query(moved)[0]
    reverse = cKDTree(moved).query(reference)[0]

    if min(np.mean(forward < 0.10), np.mean(reverse < 0.10)) < 0.65:
        return None

    return pose


class Slam:
    def __init__(self):
        self.scans = []
        self.poses = []
        self.edges = []
        self.pose = np.zeros(3)
        self.loops = 0

    def add(self, points):
        """Process one scan. Return True if the pose estimate was accepted."""
        if len(points) < 35:
            return False

        if not self.scans:
            if np.linalg.eigvalsh(np.cov(points.T))[0] < 0.01:
                return False

            self.scans.append(points)
            self.poses.append(self.pose.copy())
            return True

        anchor = self.poses[-1]
        seed = relative(anchor, self.pose)
        delta = match(self.scans[-1], points, seed)

        if delta is None:
            return False

        step = relative(seed, delta)
        if np.linalg.norm(step[:2]) > 0.40 or abs(step[2]) > 0.40:
            return False

        self.pose = compose(anchor, delta)

        # Track small movements without storing a new keyframe every scan.
        if np.linalg.norm(delta[:2]) < 0.15 and abs(delta[2]) < 0.15:
            return True

        j = len(self.scans)
        self.edges.append((j - 1, j, delta))
        self.scans.append(points)
        self.poses.append(self.pose.copy())

        # Look for a previously visited location, excluding recent neighbours.
        nearby = sorted(
            range(max(0, j - 9)),
            key=lambda i: np.linalg.norm(self.poses[i][:2] - self.pose[:2])
        )

        for i in nearby[:3]:
            guess = relative(self.poses[i], self.pose)

            if np.linalg.norm(guess[:2]) > 0.45:
                break

            loop = match(self.scans[i], points, guess, gate=0.20)
            if loop is None:
                continue

            correction = relative(guess, loop)
            if np.linalg.norm(correction[:2]) > 0.20 or abs(correction[2]) > 0.18:
                continue

            self.edges.append((i, j, loop))
            self.optimize()
            self.loops += 1
            break

        return True

    def optimize(self):
        """Correct keyframe poses while keeping the starting position fixed."""
        def residual(values):
            poses = np.vstack((self.poses[0], values.reshape(-1, 3)))
            errors = []

            for i, j, observed in self.edges:
                predicted = relative(poses[i], poses[j])
                error = relative(observed, predicted)
                errors.extend(error / [0.05, 0.05, 0.035])

            return errors

        pattern = lil_matrix((3 * len(self.edges), 3 * (len(self.poses) - 1)))

        for k, (i, j, _) in enumerate(self.edges):
            for node in (i, j):
                if node:
                    pattern[3*k:3*k+3, 3*(node-1):3*node] = 1

        fit = least_squares(
            residual,
            np.asarray(self.poses[1:]).ravel(),
            jac_sparsity=pattern.tocsr(),
            loss="soft_l1",
            max_nfev=30
        )

        self.poses[1:] = list(fit.x.reshape(-1, 3))
        self.pose = self.poses[-1].copy()

    def grid(self, res=0.05):
        """Build an occupancy grid by tracing rays to their measured endpoints."""
        if not self.scans:
            raise ValueError("No accepted scans")

        hits = [transform(scan, pose) for scan, pose in zip(self.scans, self.poses)]
        bounds = np.vstack(hits + [np.asarray(self.poses)[:, :2]])
        origin = np.floor(bounds.min(axis=0) / res) * res - 2 * res
        width, height = np.ceil((bounds.max(axis=0) - origin) / res).astype(int) + 3
        score = np.zeros((height, width), dtype=np.int16)

        for pose, ends in zip(self.poses, hits):
            start = np.floor((pose[:2] - origin) / res).astype(int)
            ends = np.floor((ends - origin) / res).astype(int)
            free = set()
            occupied = set(map(tuple, ends))

            for end in ends:
                steps = int(np.max(np.abs(end - start)))
                if steps:
                    ray = np.rint(np.linspace(start, end, steps + 1)[:-1]).astype(int)
                    free.update(map(tuple, ray))

            for x, y in free - occupied:
                score[y, x] = max(-20, int(score[y, x]) - 1)

            for x, y in occupied:
                score[y, x] = min(20, int(score[y, x]) + 3)

        image = np.full(score.shape, 205, dtype=np.uint8)
        image[score < 0] = 254
        image[score > 0] = 0
        return image, origin

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        image, origin = self.grid()
        height, width = image.shape
        header = f"P5\n{width} {height}\n255\n".encode()
        (folder / "map.pgm").write_bytes(header + image[::-1].tobytes())

        (folder / "map.yaml").write_text(
            f"image: map.pgm\nresolution: 0.05\n"
            f"origin: [{origin[0]}, {origin[1]}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
        )

        np.savetxt(
            folder / "keyframes.csv",
            self.poses,
            delimiter=",",
            header="x_m,y_m,yaw_rad",
            comments=""
        )


def packets(stream):
    while packet := stream.read(PACKET.size):
        if len(packet) != PACKET.size:
            raise ValueError("Incomplete final scan in recording")
        yield packet


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()

    # Each run gets a new directory so an earlier recording is preserved.
    args.out.mkdir(parents=True, exist_ok=False)
    slam = Slam()
    accepted = 0
    total = 0

    try:
        if args.replay:
            with args.replay.open("rb") as stream:
                for packet in packets(stream):
                    accepted += slam.add(cloud(packet))
                    total += 1
        else:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.bind(ADDRESS)

                with (args.out / "scans.bin").open("wb") as log:
                    print("Listening on", ADDRESS, "| Ctrl+C to save", flush=True)

                    while True:
                        packet = sock.recv(PACKET.size + 1)
                        if len(packet) != PACKET.size:
                            continue

                        log.write(packet)
                        accepted += slam.add(cloud(packet))
                        total += 1

                        if total % 20 == 0:
                            print("Scans, accepted, pose:", total, accepted, slam.pose, flush=True)

    except KeyboardInterrupt:
        pass

    if slam.scans:
        slam.save(args.out)

    print(f"{accepted}/{total} accepted, {len(slam.scans)} keyframes, "
          f"{slam.loops} loop closures")


if __name__ == "__main__":
    run()
