# SPDX-License-Identifier: GPL-3.0-or-later
from openpitch.core.video.dji import parse_header, read_header


def _pb(field, value):
    """Minimal protobuf encoder: ints as varints, bytes/str as length-delimited."""

    def varint(n):
        out = bytearray()
        while True:
            out.append((n & 0x7F) | (0x80 if n > 0x7F else 0))
            n >>= 7
            if not n:
                return bytes(out)

    if isinstance(value, int):
        return varint(field << 3) + varint(value)
    value = value.encode() if isinstance(value, str) else value
    return varint(field << 3 | 2) + varint(len(value)) + value


def _header(fov=None, stabilization=None):
    info = (
        _pb(1, "dvtm_ac206.proto")
        + _pb(2, "02.01.19")
        + _pb(5, "SERIAL")
        + _pb(10, "DJI OsmoAction6")
    )
    stab = _pb(1, 1) if stabilization else b""
    header = _pb(1, info) + _pb(9, stab)
    mode = _pb(3, _pb(1, 3840) + _pb(2, 2880)) + (_pb(5, _pb(1, fov)) if fov else b"")
    return _pb(1, header) + _pb(2, mode)


def test_dji_header():
    h = parse_header(_header(fov=2, stabilization=True))
    assert (h.model, h.serial, h.firmware) == ("DJI OsmoAction6", "SERIAL", "02.01.19")
    assert (h.fov, h.stabilization) == ("standard", True)
    h = parse_header(_header(fov=3, stabilization=False))
    assert (h.fov, h.stabilization) == ("ultra_wide", False)
    assert parse_header(_header(fov=9)).fov == "unknown:9"
    assert parse_header(b"\xff\xff") == parse_header(b"")  # not protobuf: all None


def test_read_header_without_dji_track(videos):
    assert read_header(videos["regular"]) is None


def _meta(iso=None, shutter=None, wb=None):
    """A per-frame CAM meta packet: ISO a float32 (3.2.3.1), shutter two varints in
    bytes (3.2.4.1), white balance a varint (3.2.6.1)."""
    import struct

    fields = b""
    if iso is not None:
        fields += _pb(3, b"\x0d" + struct.pack("<f", iso))  # field 1, fixed32
    if shutter is not None:
        num, den = shutter
        fields += _pb(4, _pb(1, _varint_bytes(num) + _varint_bytes(den)))
    if wb is not None:
        fields += _pb(6, _pb(1, wb))
    return _pb(3, _pb(1, _pb(2, 123)) + _pb(2, fields))


def _varint_bytes(n):
    out = bytearray()
    while True:
        out.append((n & 0x7F) | (0x80 if n > 0x7F else 0))
        n >>= 7
        if not n:
            return bytes(out)


def test_exposure_fields():
    from openpitch.core.video.dji import parse_exposure

    e = parse_exposure(_meta(iso=800.0, shutter=(1, 100), wb=6000))
    assert (e.iso, e.shutter, e.wb_kelvin) == (800.0, "1/100", 6000)
    assert parse_exposure(_meta(shutter=(1, 250))).shutter == "1/250"  # two-byte varint
    assert parse_exposure(_meta(shutter=(1, 63))).iso is None
    assert parse_exposure(b"\xff") == parse_exposure(b"")


def test_exposure_summary():
    from fractions import Fraction

    from openpitch.core.video.dji import Exposure, ExposureSample, summarize_exposure

    def sample(t, iso, shutter, wb=6000):
        return ExposureSample(seconds=t, exposure=Exposure(iso=iso, shutter=shutter, wb_kelvin=wb))

    tb = Fraction(1, 50000)
    fixed = [sample(2.0 * k, 800.0, "1/100") for k in range(10)]
    s = summarize_exposure(fixed, fps=50, time_base=tb)
    assert s.fixed and not s.warnings() and s.shutter == ("1/100", "1/100")

    auto = [sample(0, 1600.0, "1/125", 3000), sample(2, 4000.0, "1/63", 3010),
            sample(4, 6400.0, "1/63", 3010), sample(6, 2000.0, "1/100", 3000)]  # fmt: skip
    s = summarize_exposure(auto, fps=59.94, time_base=tb)
    assert s.changing == ["iso", "shutter", "wb"]
    assert s.shutter == ("1/125", "1/63") and s.iso == (1600.0, 6400.0)
    (slow,) = s.slow_shutter
    assert (slow.start_s, slow.end_s, slow.worst) == (2, 6, "1/63")
    assert (slow.start_pts, slow.end_pts) == (100000, 300000)
    (high,) = s.high_iso
    assert (high.start_s, high.end_s, high.worst) == (2, 6, "6400")
    assert len(s.warnings()) == 3
    assert "only more light" not in s.warnings()[2]
    # Floodlights: the shutter held at the limit, so the high ISO was the light's.
    dim = [sample(2.0 * k, 12800.0, "1/100", 4000) for k in range(5)]
    (high,) = summarize_exposure(dim, fps=50, time_base=tb).warnings()
    assert "with the shutter at 1/100 already, only more light lowers it" in high
    # At 30 fps, 1/60 is half the frame interval: not slow.
    s = summarize_exposure([sample(0, 800.0, "1/60")], fps=30, time_base=tb)
    assert s.slow_limit == "1/60" and not s.slow_shutter
    assert summarize_exposure([], fps=50, time_base=tb) is None


def test_no_exposure_without_dji_track(videos):
    from openpitch.core.video.dji import exposure_summary

    assert exposure_summary(videos["regular"]) is None
