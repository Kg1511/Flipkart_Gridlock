from __future__ import annotations

import math


def parse_timestamp_hm(value: object) -> tuple[int, int]:
    """Parse timestamps formatted like 'H:M' into (hour, minute)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0, 0
    s = str(value).strip()
    if s == "":
        return 0, 0
    parts = s.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid timestamp format: {value!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Out-of-range timestamp: {value!r}")
    return hour, minute
