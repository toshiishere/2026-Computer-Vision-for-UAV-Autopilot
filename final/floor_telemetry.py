"""Floor-referenced altitude from Tello state packets."""
from math import isfinite
from statistics import median

from .config import (
    FLOOR_REFERENCE_PACKETS, LOW_FLIGHT_HEIGHT_KP, LOW_FLIGHT_HEIGHT_TOLERANCE_CM,
    LOW_FLIGHT_VERTICAL_SPEED_LIMIT, TOF_MAX_GAP, TOF_MAX_VALID, TOF_MIN_VALID,
)


def altitude_velocity(target, height):
    error = target - height
    if abs(error) <= LOW_FLIGHT_HEIGHT_TOLERANCE_CM:
        return 0
    speed = round(error * LOW_FLIGHT_HEIGHT_KP)
    return max(-LOW_FLIGHT_VERTICAL_SPEED_LIMIT, min(LOW_FLIGHT_VERTICAL_SPEED_LIMIT, speed))


class FloorTelemetry:
    def __init__(self):
        self.packet = None
        self.sample_time = None
        self.floor_offset = None
        self._floor_offsets = []

    def reset_reference_samples(self):
        self._floor_offsets.clear()

    def fresh(self, now):
        return self.sample_time is not None and now - self.sample_time <= TOF_MAX_GAP

    def update(self, packet, now):
        """Return whether a new, valid telemetry packet was received."""
        # DJITelloPy replaces the state dict for each received packet.
        if packet is self.packet:
            return False
        if not self.fresh(now):
            self.reset_reference_samples()
        self.packet = packet
        try:
            tof = float(packet['tof'])
            barometer_cm = 100 * float(packet['baro'])
        except (KeyError, TypeError, ValueError, OverflowError):
            self.sample_time = None
            return False
        if not TOF_MIN_VALID <= tof <= TOF_MAX_VALID or not isfinite(barometer_cm):
            self.sample_time = None
            return False
        self.sample_time, self.tof, self.barometer_cm = now, tof, barometer_cm
        if self.floor_offset is None:
            self._floor_offsets.append(tof - barometer_cm)
            if len(self._floor_offsets) >= FLOOR_REFERENCE_PACKETS:
                self.floor_offset = median(self._floor_offsets)
        return True

    @property
    def height(self):
        return self.barometer_cm + self.floor_offset
