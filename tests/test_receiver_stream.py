
from pathlib import Path
import tempfile
import unittest

from src.data.receiver_stream import read_receiver_stream, crc24q
from src.data.urbannav_inputs import NS


def sentence(body):
    data = body.encode("ascii")
    checksum = 0
    for byte in data:
        checksum ^= byte
    return b"$" + data + b"*%02X\r\n" % checksum


def rmc(time="023255.00"):
    return sentence(
        "GNRMC," + time
        + ",A,2218.07411,N,11410.74421,E,0.118,,170521,,,D,V"
    )


def gga(time="023255.00", latitude="2218.07411"):
    return sentence(
        "GNGGA," + time + "," + latitude
        + ",N,11410.74421,E,2,12,0.65,7.1,M,-1.6,M,,0000"
    )


def ubx(payload):
    body = b"\x02\x15" + len(payload).to_bytes(2, "little") + payload
    a = b = 0
    for byte in body:
        a = (a + byte) & 255
        b = (b + a) & 255
    return b"\xb5\x62" + body + bytes((a, b))


def parse(data):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "receiver.nmea"
        path.write_bytes(data)
        return read_receiver_stream(path)


class ReceiverStreamTests(unittest.TestCase):
    def test_binary_payload_cannot_create_a_position(self):
        fake = gga(latitude="2219.07411")
        report, arrays = parse(
            rmc() + ubx(fake) + gga() + gga("023256.00")
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(arrays["time_ns"]), 2)
        self.assertEqual(
            report["sentence_counts"]["verified_UBX_packets"], 1
        )

    def test_bad_checksum_is_quarantined(self):
        good = gga("023257.00")
        replacement = b"FF" if good[-4:-2] == b"00" else b"00"
        bad = good[:-4] + replacement + b"\r\n"
        report, arrays = parse(
            rmc() + gga() + bad + gga("023258.00")
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(arrays["time_ns"]), 2)
        self.assertEqual(
            report["sentence_counts"]["bad_NMEA_checksum"], 1
        )

    def test_old_undated_positions_are_not_backfilled(self):
        report, arrays = parse(
            gga("023254.00") + rmc() + gga() + gga("023256.00")
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(arrays["time_ns"]), 2)
        self.assertFalse(report["future_date_backfill"])

    def test_same_epoch_date_release(self):
        report, arrays = parse(
            gga() + rmc() + gga("023256.00")
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(arrays["time_ns"]), 2)

    def test_midnight_rollover(self):
        report, arrays = parse(
            rmc("235959.00") + gga("235959.00") + gga("000000.00")
        )
        self.assertTrue(report["passed"])
        self.assertEqual(
            int(arrays["time_ns"][1] - arrays["time_ns"][0]), NS
        )

    def test_conflicting_duplicate_is_not_hidden(self):
        report, arrays = parse(
            rmc() + gga()
            + gga(latitude="2219.07411") + gga("023256.00")
        )
        self.assertFalse(report["passed"])
        self.assertIsNone(arrays)

    def test_crc24q_known_check(self):
        self.assertEqual(crc24q(b"123456789"), 0xCDE703)
