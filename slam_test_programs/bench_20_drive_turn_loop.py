"""Compare a differential-drive square with the fixed-heading square fixture.

Drive one side, turn in place, then drive again. The yaw crosses the +/-pi
boundary. Flip the direction to look for asymmetric errors.
"""
import argparse
import numpy as np
from bench_output import report
from sahara_slam import Slam, cloud, wrap
from sim_room import room_packet


def drive_and_turn(side, direction):
    xy = np.zeros(2)
    yaw = 0.0
    yield "start", np.r_[xy, yaw]
    for edge in range(4):
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        for distance in np.linspace(0, side, 17)[1:]:
            yield f"drive_{edge+1}", np.r_[xy + heading * distance, yaw]
        xy = xy + heading * side
        turn = direction * np.pi / 2
        for increment in np.linspace(0, turn, 37)[1:]:
            yield f"turn_{edge+1}", np.r_[xy, wrap(yaw + increment)]
        yaw = wrap(yaw + turn)


def measure(side, direction):
    slam = Slam()
    rows = []
    for frame, (phase, truth) in enumerate(drive_and_turn(side, direction)):
        accepted = slam.add(cloud(room_packet(*truth)))
        rows.append({
            "frame": frame, "phase": phase, "accepted": int(accepted),
            "true_x_m": round(truth[0], 4), "true_y_m": round(truth[1], 4),
            "est_x_m": round(slam.pose[0], 4), "est_y_m": round(slam.pose[1], 4),
            "xy_error_m": round(np.linalg.norm(slam.pose[:2] - truth[:2]), 4),
            "heading_error_deg": round(np.rad2deg(wrap(slam.pose[2] - truth[2])), 3),
            "keyframes": len(slam.poses), "loop_constraints": slam.loops
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=float, default=0.65)
    parser.add_argument("--clockwise", action="store_true")
    parser.add_argument("--csv")
    args = parser.parse_args()
    if not 0.3 <= args.side <= 0.9:
        parser.error("--side must be 0.3–0.9 m inside the simulated room")
    rows = measure(args.side, -1 if args.clockwise else 1)
    report(rows, args.csv)
    final = rows[-1]
    assert np.hypot(final["true_x_m"], final["true_y_m"]) < 0.001
    print(f"Final XY error {final['xy_error_m']} m; closures {final['loop_constraints']}")


if __name__ == "__main__":
    main()
