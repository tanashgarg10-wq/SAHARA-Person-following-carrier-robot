"""Time each tracking update and map rebuild on this computer.

Supply a SAHARA scans.bin to benchmark your own recording. Synthetic input
is used by default. An assumed scan rate sets a per-scan time budget;
the original fixed-size packet format does not contain hardware timestamps.
"""
import argparse
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from bench_output import report
from sahara_slam import Slam, cloud, packets
from sim_room import room_packet, square


def profile(source, hz):
    budget_ms = 1000 / hz
    rows = []
    slam = Slam()
    for frame, packet in enumerate(source):
        count_before = len(slam.poses)
        loops_before = slam.loops
        start = perf_counter_ns()
        points = cloud(packet)
        accepted = slam.add(points)
        duration = (perf_counter_ns() - start) / 1_000_000
        rows.append({
            "frame": frame, "returns": len(points), "accepted": int(accepted),
            "new_keyframe": int(len(slam.poses) > count_before),
            "new_loop": int(slam.loops > loops_before),
            "update_ms": round(duration, 3), "over_budget": int(duration > budget_ms)
        })
    if not rows or not slam.scans:
        raise ValueError("Recording contained no usable scans")
    start = perf_counter_ns()
    image, _ = slam.grid()
    grid_ms = (perf_counter_ns() - start) / 1_000_000
    return rows, grid_ms, image.shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, help="optional scans.bin")
    parser.add_argument("--hz", type=float, default=6.0)
    parser.add_argument("--csv")
    args = parser.parse_args()
    if not np.isfinite(args.hz) or args.hz <= 0:
        parser.error("--hz must be finite and positive")
    if args.recording:
        with args.recording.open("rb") as stream:
            rows, grid_ms, shape = profile(packets(stream), args.hz)
    else:
        rows, grid_ms, shape = profile((room_packet(*pose) for pose in square()), args.hz)
    report(rows, args.csv)
    median, p95, peak = np.percentile([row["update_ms"] for row in rows], [50, 95, 100])
    misses = sum(row["over_budget"] for row in rows)
    print(f"Update median/p95/max: {median:.2f}/{p95:.2f}/{peak:.2f} ms")
    print(f"Over budget: {misses}/{len(rows)}; map {shape}, rebuild {grid_ms:.1f} ms")


if __name__ == "__main__":
    main()
