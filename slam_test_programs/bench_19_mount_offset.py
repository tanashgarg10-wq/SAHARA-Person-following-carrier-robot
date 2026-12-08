"""Measure the apparent chassis drift when an off-centre scanner turns in place.

SLAM measures the LiDAR's motion. Apply the known rigid mounting transform
to estimate chassis motion. Distances below refer to the starting chassis frame.
"""
import argparse
import numpy as np
from bench_output import report
from sahara_slam import Slam, cloud, compose, relative
from sim_room import room_packet


def run_mount(offset_x, offset_y, mount_yaw, turn_deg):
    mount = np.array([offset_x, offset_y, np.deg2rad(mount_yaw)])
    inverse_mount = relative(mount, np.zeros(3))
    slam = Slam()
    rows = []
    # Starting sensor pose in world coordinates equals the chassis-to-sensor mount.
    for angle in np.linspace(0, np.deg2rad(turn_deg), 46):
        chassis = np.array([0, 0, angle])
        sensor_world = compose(chassis, mount)
        packet = room_packet(*sensor_world)
        accepted = slam.add(cloud(packet))
        estimated_world = compose(mount, slam.pose)
        estimated_chassis = compose(estimated_world, inverse_mount)
        sensor_truth = relative(mount, sensor_world)
        rows.append({
            "turn_deg": round(np.rad2deg(angle), 2), "accepted": int(accepted),
            "expected_sensor_motion_m": round(np.linalg.norm(sensor_truth[:2]), 4),
            "apparent_drift_if_offset_ignored_m": round(np.linalg.norm(slam.pose[:2]), 4),
            "corrected_chassis_drift_m": round(np.linalg.norm(estimated_chassis[:2]), 4),
            "chassis_yaw_error_deg": round(np.rad2deg(estimated_chassis[2] - angle), 3)
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x", type=float, default=0.21, help="forward mount offset in metres")
    parser.add_argument("--y", type=float, default=0.08, help="left mount offset in metres")
    parser.add_argument("--mount-yaw", type=float, default=8, help="mount yaw in degrees")
    parser.add_argument("--turn", type=float, default=65)
    parser.add_argument("--csv")
    args = parser.parse_args()
    if max(abs(args.x), abs(args.y)) > 0.5 or not 1 <= abs(args.turn) <= 120:
        parser.error("Use offsets within 0.5 m and a turn between 1 and 120 degrees")
    rows = run_mount(args.x, args.y, args.mount_yaw, args.turn)
    report(rows, args.csv)
    # Independent geometric prediction for the arc traced by the sensor.
    expected = 2 * np.hypot(args.x, args.y) * abs(np.sin(np.deg2rad(args.turn) / 2))
    assert abs(rows[-1]["expected_sensor_motion_m"] - expected) < 0.0001


if __name__ == "__main__":
    main()
