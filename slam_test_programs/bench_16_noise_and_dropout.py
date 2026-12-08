"""How much range noise or random ray loss changes straight-line tracking?

Each setting gets the same ground-truth route and reproducible random streams.
Compare accepted scans AND position error: a stalled pose can look stable.
"""
import argparse
import numpy as np
from bench_output import report
from scan_bridge import PACKET
from sahara_slam import Slam, cloud
from sim_room import room_packet


def corrupt(packet, rng, sigma_mm, dropout):
    ranges = np.asarray(PACKET.unpack(packet))
    jitter = rng.normal(0, sigma_mm, len(ranges))
    observed = np.rint(ranges + jitter).astype(int)
    keep = (ranges > 0) & (rng.random(len(ranges)) >= dropout)
    keep &= (observed >= 250) & (observed <= 5000)
    return PACKET.pack(*np.where(keep, observed, 0))


def trial(route, seed, sigma, loss):
    rng = np.random.default_rng(seed)
    slam = Slam()
    accepted = 0
    errors = []
    beam_counts = []
    for x, clean in route:
        points = cloud(corrupt(clean, rng, sigma, loss))
        beam_counts.append(len(points))
        accepted += slam.add(points)
        errors.append(np.linalg.norm(slam.pose[:2] - [x, 0]))
    return {
        "seed": seed, "noise_mm": sigma, "ray_loss": loss,
        "accepted": accepted, "total": len(route),
        "mean_beams": round(np.mean(beam_counts), 1),
        "rms_error_m": round(np.sqrt(np.mean(np.square(errors))), 4),
        "end_error_m": round(errors[-1], 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=160)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--csv")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    route = [(x, room_packet(x)) for x in np.linspace(0, 0.72, 25)]
    rows = []
    for seed in range(args.seed, args.seed + args.trials):
        for sigma in (0, 10, 35):
            for loss in (0.0, 0.35, 0.75):
                rows.append(trial(route, seed, sigma, loss))
    report(rows, args.csv)
    controls = [row for row in rows if row["noise_mm"] == row["ray_loss"] == 0]
    assert all(row["accepted"] == len(route) and row["end_error_m"] < 0.06 for row in controls)


if __name__ == "__main__":
    main()
