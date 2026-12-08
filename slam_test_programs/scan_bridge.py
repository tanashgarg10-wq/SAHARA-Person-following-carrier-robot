"""Forward SAHARA's existing YDLidar readings to a mapper on the same Pi."""
import math
import socket
import struct

ADDRESS = ("127.0.0.1", 47831)
PACKET = struct.Struct("<360H")
sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sender.setblocking(False)


def pack_scan(points):
    bins = [0] * 360
    for point in points:
        if math.isfinite(point.angle) and 0.25 < point.range <= 5.0:
            index = round(-math.degrees(point.angle)) % 360
            millimetres = round(point.range * 1000)
            if bins[index] == 0 or millimetres < bins[index]:
                bins[index] = millimetres
    return PACKET.pack(*bins)


def publish_scan(points):
    try:
        sender.sendto(pack_scan(points), ADDRESS)
    except OSError:
        pass  # A missing mapper must not interrupt the follower.
