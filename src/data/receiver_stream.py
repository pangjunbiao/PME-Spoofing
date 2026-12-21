
"""Receiver stream extraction. No reference trajectory or detector fitting."""
from pathlib import Path
from collections import Counter
from bisect import bisect_left
import re
import numpy as np

from src.data.urbannav_inputs import (
    NS, DAY_NS, rmc_time, tod_ns, coordinate,
    time_summary, read_nmea,
)


def crc24q(data):
    value = 0
    for byte in data:
        value ^= byte << 16
        for _ in range(8):
            value <<= 1
            if value & 0x1000000:
                value ^= 0x1864CFB
    return value & 0xFFFFFF


def stream_frames(raw, counts):
    """Yield checked NMEA frames; skip checksum-verified binary packets."""
    pattern = re.compile(
        br"\$[A-Z]{5},[ -~]{0,600}?\*[0-9A-Fa-f]{2}"
    )
    i = 0

    while i < len(raw):
        if raw[i:i + 2] == b"\xb5\x62" and i + 8 <= len(raw):
            size = int.from_bytes(raw[i + 4:i + 6], "little")
            end = i + size + 8
            if end <= len(raw):
                a = b = 0
                for byte in raw[i + 2:end - 2]:
                    a = (a + byte) & 255
                    b = (b + a) & 255
                if raw[end - 2:end] == bytes((a, b)):
                    counts["verified_UBX_packets"] += 1
                    i = end
                    continue
            counts["invalid_or_incomplete_UBX_candidates"] += 1

        if (
            raw[i] == 0xD3
            and i + 6 <= len(raw)
            and raw[i + 1] & 0xFC == 0
        ):
            size = ((raw[i + 1] & 3) << 8) | raw[i + 2]
            end = i + size + 6
            if end <= len(raw):
                expected = int.from_bytes(raw[end - 3:end], "big")
                if crc24q(raw[i:end - 3]) == expected:
                    counts["verified_RTCM3_packets"] += 1
                    i = end
                    continue

        match = pattern.match(raw, i) if raw[i] == 36 else None
        if match:
            end = match.end()
            if end < len(raw) and raw[end] not in (10, 13):
                counts["invalid_NMEA_terminators"] += 1
                i += 1
                continue

            packet = match.group()
            body, checksum = packet[1:].rsplit(b"*", 1)
            actual = 0
            for byte in body:
                actual ^= byte

            if actual == int(checksum, 16):
                fields = body.decode("ascii").split(",")
                counts[fields[0][-3:]] += 1
                yield i, fields, packet.decode("ascii")
            else:
                counts["bad_NMEA_checksum"] += 1

            i = end
            continue

        counts["unclassified_or_separator_bytes"] += 1
        i += 1


def read_receiver_stream(path):
    path = Path(path)
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Receiver file exceeds this adapter's 64 MiB limit")

    raw = path.read_bytes()
    counts = Counter()
    frames = list(stream_frames(raw, counts))

    # Retain compatibility with existing RMC-only verification fixtures.
    if not any(fields[0].endswith("GGA") for _, fields, _ in frames):
        result, arrays = read_nmea(path)
        result["adapter"] = "LEGACY_RMC_ONLY_INPUT"
        result["binary_stream_counts"] = dict(counts)
        return result, arrays

    newlines = [i for i, byte in enumerate(raw) if byte == 10]
    qualities = Counter()
    rows = []
    errors = []
    examples = []
    day = None
    clock_tod = None
    pending = None

    def emit(record, timestamp):
        row = {
            "time_ns": int(timestamp),
            "latitude_deg": record["lat"],
            "longitude_deg": record["lon"],
            "preceding_gga_quality": record["quality"],
            "source_line": record["line"],
            "gga_source_line": record["line"],
        }

        if rows and timestamp <= rows[-1]["time_ns"]:
            old = rows[-1]
            same = (
                timestamp == old["time_ns"]
                and row["latitude_deg"] == old["latitude_deg"]
                and row["longitude_deg"] == old["longitude_deg"]
                and row["preceding_gga_quality"]
                == old["preceding_gga_quality"]
            )
            if same:
                counts["identical_duplicate_GGA"] += 1
            else:
                counts["clock_or_duplicate_conflicts"] += 1
            return

        rows.append(row)

    for offset, fields, sentence in frames:
        kind = fields[0][-3:]
        line = bisect_left(newlines, offset) + 1

        if kind in ("RMC", "GGA") and len(examples) < 6:
            examples.append(sentence)

        try:
            if kind == "RMC":
                # Date is accepted only from an active RMC already observed.
                if len(fields) < 10 or fields[2] != "A":
                    continue

                stamp = rmc_time(fields[9], fields[1])
                new_day = stamp - stamp % DAY_NS

                if day is not None and new_day < day:
                    counts["clock_or_duplicate_conflicts"] += 1
                    continue

                day = new_day
                clock_tod = stamp % DAY_NS

                # Only a GGA from exactly this epoch can be released here.
                # Earlier undated positions are never backfilled.
                if pending is not None and pending["tod"] == clock_tod:
                    emit(pending, stamp)
                    counts["undated_prefix_GGA"] -= 1
                pending = None

            elif kind == "GGA":
                quality = int(fields[6])
                qualities[str(quality)] += 1

                if quality not in (1, 2, 4, 5):
                    counts["unsupported_or_invalid_GGA_quality"] += 1
                    continue

                current = tod_ns(fields[1])
                record = {
                    "tod": current,
                    "lat": coordinate(fields[2], fields[3], True),
                    "lon": coordinate(fields[4], fields[5], False),
                    "quality": quality,
                    "line": line,
                }

                if day is None:
                    pending = record
                    counts["undated_prefix_GGA"] += 1
                    continue

                if clock_tod is not None:
                    difference = current - clock_tod
                    if difference < -DAY_NS // 2:
                        day += DAY_NS
                    elif difference < 0 or difference > DAY_NS // 2:
                        counts["clock_or_duplicate_conflicts"] += 1
                        continue

                clock_tod = current
                emit(record, day + current)

        except (ValueError, IndexError, ArithmeticError) as error:
            counts["invalid_" + kind + "_records"] += 1
            if len(errors) < 5:
                errors.append({"line": line, "error": str(error)})

    timing = time_summary([r["time_ns"] for r in rows], 2.5)
    passed = bool(
        len(rows) >= 2
        and timing["strictly_increasing"]
        and counts["clock_or_duplicate_conflicts"] == 0
    )

    result = {
        "passed": passed,
        "adapter": "CHECKED_STREAM_GGA_WITH_PAST_RMC_DATE",
        "valid_position_rows": len(rows),
        "sentence_counts": dict(counts),
        "gga_quality_counts": dict(qualities),
        "timestamps": timing,
        "positions_with_preceding_rtk_quality": sum(
            r["preceding_gga_quality"] in (4, 5) for r in rows
        ),
        "positions_without_preceding_quality": 0,
        "first_rows": rows[:3],
        "last_rows": rows[-3:],
        "raw_sentence_examples": examples,
        "error_examples": errors,
        "position_source": "ORIGINAL_RECEIVER_GGA",
        "time_system": "UTC",
        "future_gga_used": False,
        "future_date_backfill": False,
        "reference_numeric_values_read": False,
        "receiver_internal_filter_certified": False,
        "note": (
            "Bad records are quarantined, not repaired. "
            "Undated prefix positions remain unavailable. "
            "GGA quality 2 is not promoted to RTK. "
            "Successful extraction does not approve detector scoring."
        ),
    }

    arrays = None
    if passed:
        fields = (
            "time_ns", "latitude_deg", "longitude_deg",
            "preceding_gga_quality", "source_line", "gga_source_line",
        )
        arrays = {
            key: np.asarray(
                [row[key] for row in rows],
                dtype=np.float64 if key.endswith("_deg") else np.int64,
            )
            for key in fields
        }

    return result, arrays
