"""Mask a contiguous sector to model a tray, bracket or blocked sensor window.

The mask is in the sensor frame. Compare a missing forward view with a side
or rear obstruction at the same width while the simulated robot follows an arc.
"""
import argparse
import numpy as np
from bench_output import report
from scan_bridge import PACKET
from sahara_slam import Slam, cloud
from sim_room import room_packet


def sector_mask(centre, width):
    angles = np.arange(360)
    signed = (angles - centre + 180) % 360 - 180
    return abs(signed) < width / 2


def arc():
    for t in np.linspace(0, 1, 28):
        x = 0.6 * t
        y = 0.16 * t ** 2
        yaw = 0.28 * t
        yield (x, y, yaw), np.array(PACKET.unpack(room_packet(x, y, yaw)))


def measure(route, centre, width):
    mask = sector_mask(centre, width)
    slam = Slam()
    missed = []
    errors = []
    for index, (truth, ranges) in enumerate(route):
        packet = PACKET.pack(*np.where(mask, 0, ranges))
        if not slam.add(cloud(packet)):
            missed.append(index)
        errors.append(np.linalg.norm(slam.pose[:2] - truth[:2]))
    return {
        "centre_deg": centre, "width_deg": width, "masked_bins": int(mask.sum()),
        "accepted": len(route) - len(missed), "first_reject": missed[0] if missed else "",
        "worst_xy_m": round(max(errors), 4), "end_xy_m": round(errors[-1], 4),
        "final_yaw_error_deg": round(np.rad2deg(slam.pose[2] - route[-1][0][2]), 2)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", type=float, default=[60, 120, 240])
    parser.add_argument("--csv")
    args = parser.parse_args()
    if any(not 0 < width <= 360 for width in args.widths):
        parser.error("Set sector widths between 0 (exclusive) and 360 degrees")
    route = list(arc())
    control = measure(route, 0, 0)
    rows = [control]
    for width in args.widths:
        for centre in (0, 90, 180, -90):
            rows.append(measure(route, centre, width))
    report(rows, args.csv)
    assert control["accepted"] == len(route) and control["end_xy_m"] < 0.07


if __name__ == "__main__":
    main()
