"""Does a moving foreground object pull the estimated trajectory sideways?

A short moving wall segment approximates a person crossing in front of SAHARA.
Ray casting handles occlusion. Compare paired runs with identical robot motion.
"""
import argparse
import numpy as np
from bench_output import report
from scan_bridge import PACKET
from sahara_slam import Slam, cloud
from sim_room import WALLS, room_packet


def crossing_segment(progress, distance, width):
    centre_y = -0.85 + 1.7 * progress
    return ((distance, centre_y - width / 2), (distance, centre_y + width / 2))


def run_pair(distance, width, frames):
    control, moving = Slam(), Slam()
    rows = []
    for index, progress in enumerate(np.linspace(0, 1, frames)):
        x = 0.35 * progress
        fixed = room_packet(x)
        person = crossing_segment(progress, distance, width)
        disturbed = room_packet(x, walls=WALLS + [person])
        baseline = np.array(PACKET.unpack(fixed))
        observed = np.array(PACKET.unpack(disturbed))
        occluded = np.count_nonzero((observed > 0) & (observed != baseline))
        clean_ok = control.add(cloud(fixed))
        moving_ok = moving.add(cloud(disturbed))
        rows.append({
            "frame": index, "person_centre_y_m": round(np.mean([p[1] for p in person]), 3),
            "affected_bins": int(occluded), "clean_accepted": int(clean_ok),
            "moving_accepted": int(moving_ok),
            "clean_xy_error_m": round(np.linalg.norm(control.pose[:2] - [x, 0]), 4),
            "moving_xy_error_m": round(np.linalg.norm(moving.pose[:2] - [x, 0]), 4),
            "paired_pose_gap_m": round(np.linalg.norm(control.pose[:2] - moving.pose[:2]), 4),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=float, default=0.45)
    parser.add_argument("--distance", type=float, default=0.95)
    parser.add_argument("--frames", type=int, default=35)
    parser.add_argument("--csv")
    args = parser.parse_args()
    if not (0.65 <= args.distance <= 2.0 and 0 < args.width <= 1.2 and args.frames >= 12):
        parser.error("Use distance 0.65–2 m, width 0–1.2 m (positive), at least 12 frames")
    rows = run_pair(args.distance, args.width, args.frames)
    report(rows, args.csv)
    assert max(row["affected_bins"] for row in rows) > 0
    assert all(row["clean_accepted"] for row in rows)


if __name__ == "__main__":
    main()
