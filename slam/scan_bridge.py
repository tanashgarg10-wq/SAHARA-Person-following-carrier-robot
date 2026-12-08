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
        angle = point.angle
        distance = point.range

        if math.isfinite(angle) and 0.25 < distance <= 5.0:
            index = round(-math.degrees(angle)) % 360
            millimetres = round(distance * 1000)

            if bins[index] == 0 or millimetres < bins[index]:
                bins[index] = millimetres

    return PACKET.pack(*bins)


def publish_scan(points):
    packet = pack_scan(points)

    try:
        sender.sendto(packet, ADDRESS)
    except OSError:
        pass  # A missed mapping packet should not interrupt person-following.
