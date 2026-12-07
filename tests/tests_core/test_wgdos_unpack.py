import numpy as np
import pytest

from umfive.wgdos import unpack_wgdos


def pack_wgdos(rows, isc, byte_order="big"):
    """Pack rows of WGDOS data.

    Each row is a dict with keys ``base`` (``(sign, exponent,
    mantissa)`` of an IBM float), ``ibit``, and ``kind``, an array of
    per-point codes: 0 for a packed value, 1 for missing, 2 for
    minimum, 3 for zero. ``n`` holds the packed values.

    """
    ix = len(rows[0]["kind"])
    out = [np.zeros(3, dtype=">u4")]
    out[0][1] = np.array([isc]).astype(">i4").view(">u4")[0]
    out[0][2] = (ix << 16) | len(rows)

    for row in rows:
        kind = row["kind"]
        flags = 0
        maps = []
        if (kind == 1).any():
            flags |= 32
            maps.append(kind == 1)
        if (kind == 2).any():
            flags |= 64
            maps.append(kind == 2)
        if (kind == 3).any():
            flags |= 128
            # In the zero bitmap a set bit means "not zero"
            maps.append(kind != 3)

        bits = np.concatenate(maps).astype(np.uint8) if maps else []
        bits = np.asarray(bits, dtype=np.uint8)
        bits = np.pad(bits, (0, -bits.size % 32))

        n = row["n"]
        ibit = row["ibit"]
        if ibit:
            shifts = np.arange(ibit - 1, -1, -1, dtype=np.uint64)
            vbits = ((n[:, None] >> shifts) & 1).astype(np.uint8).ravel()
            vbits = np.pad(vbits, (0, -vbits.size % 32))
            bits = np.concatenate([bits, vbits])

        data = np.packbits(bits).view(">u4")
        sign, exponent, mantissa = row["base"]
        header = np.array(
            [
                (sign << 31) | (exponent << 24) | mantissa,
                ((ibit + flags) << 16) | data.size,
            ],
            dtype=">u4",
        )
        out.extend([header, data])

    # concatenate converts to native byte order
    buf = np.concatenate(out).astype(">u4").view(np.uint8)
    if byte_order == "swap4":
        buf = buf.reshape(-1, 4)[:, ::-1].ravel()
    elif byte_order == "swap8":
        buf = np.pad(buf, (0, -buf.size % 8))
        buf = buf.reshape(-1, 8)[:, ::-1].ravel()

    return buf.tobytes()


def make_case(rng, ix, iy, dtype, mdi=-1073741824.0, plain=False):
    """Make a random packed field and the expected unpacked values.

    If *plain* is True then no row has bitmaps.

    """
    dtype = np.dtype(dtype)
    isc = int(rng.integers(-20, 5))
    prec = dtype.type(2.0**isc)
    rows = []
    expected = np.empty((iy, ix), dtype=dtype)
    for j in range(iy):
        ibit = int(rng.integers(0, 32))
        # Use a subset of the bitmaps in each row
        allowed = [0] + [
            k for k in (1, 2, 3) if not plain and rng.random() < 0.4
        ]
        kind = rng.choice(allowed, size=ix)
        npacked = int((kind == 0).sum()) if ibit else 0
        n = rng.integers(0, 2**ibit, size=npacked, dtype=np.uint64)
        if ibit == 0:
            n = np.zeros(0, dtype=np.uint64)

        sign = int(rng.integers(0, 2))
        exponent = int(rng.integers(58, 70))
        mantissa = int(rng.integers(0, 2**24))
        base = dtype.type(
            (-1) ** sign * mantissa * 2.0 ** (4 * (exponent - 70))
        )
        rows.append(
            {"base": (sign, exponent, mantissa), "ibit": ibit,
             "kind": kind, "n": n}
        )

        row = np.full(ix, base, dtype=dtype)
        if ibit:
            row[kind == 0] = n.astype(dtype) * prec + base
        row[kind == 1] = mdi
        row[kind == 3] = 0
        expected[j] = row

    return rows, isc, expected.ravel()


def ibm_encode(value):
    """Return ``(sign, exponent, mantissa)`` for an IBM float.

    The value must be exactly representable.

    """
    if value == 0:
        return 0, 0, 0

    sign = int(value < 0)
    _, exp2 = np.frexp(abs(value))
    q = -(-int(exp2) // 4)  # ceil(exp2 / 4)
    mantissa = abs(value) / 16.0**q
    return sign, q + 64, int(mantissa * 2**24)


def rows_from_values(values, isc):
    """Make `pack_wgdos` rows from unpacked values.

    The values must lie on the lattice ``base + n * 2**isc`` of each
    row, which is true of any data that was previously unpacked.

    """
    prec = 2.0**isc
    rows = []
    for row in np.asarray(values, dtype=np.float64):
        base = row.min()
        n = np.rint((row - base) / prec).astype(np.uint64)
        rows.append(
            {
                "base": ibm_encode(base),
                "ibit": int(n.max()).bit_length(),
                "kind": np.zeros(row.size, dtype=int),
                "n": n,
            }
        )

    return rows


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("byte_order", ["big", "swap4", "swap8"])
@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("ix", [1, 7, 32, 33, 100])
def test_unpack_wgdos_synthetic(dtype, byte_order, ix, plain):
    rng = np.random.default_rng(ix)
    rows, isc, expected = make_case(rng, ix, 25, dtype, plain=plain)
    data = pack_wgdos(rows, isc, byte_order)
    word_size = np.dtype(dtype).itemsize
    result = unpack_wgdos(data, expected.size, -1073741824.0, word_size)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("byte_order", ["big", "swap4", "swap8"])
def test_unpack_wgdos_round_trip(byte_order):
    """Pack values and unpack them again."""
    rng = np.random.default_rng(42)
    isc = -8
    # Values on a lattice that float64 can represent exactly, so that
    # the packing is lossless
    values = rng.integers(-(2**15), 2**15, size=(30, 64)) * 2.0**isc

    rows = rows_from_values(values, isc)
    data = pack_wgdos(rows, isc, byte_order)
    result = unpack_wgdos(data, values.size, -1.0, 8)
    np.testing.assert_array_equal(result, values.ravel())


def test_unpack_wgdos_byte_order_hint():
    # For 256x17 data that is 4-byte swapped, the header also looks
    # like 4352x1 data when read as big-endian, so the layout can't be
    # found from the header alone.
    rng = np.random.default_rng(0)
    rows, isc, expected = make_case(rng, 256, 17, np.float32)
    data = pack_wgdos(rows, isc, "swap4")

    with pytest.raises(Exception):
        unpack_wgdos(data, expected.size, -1073741824.0, 4)

    result = unpack_wgdos(data, expected.size, -1073741824.0, 4, "little")
    np.testing.assert_array_equal(result, expected)

    # A wrong hint falls back to inspecting the header
    rows, isc, expected = make_case(rng, 100, 3, np.float32)
    data = pack_wgdos(rows, isc, "swap4")
    result = unpack_wgdos(data, expected.size, -1073741824.0, 4, "big")
    np.testing.assert_array_equal(result, expected)


def test_unpack_wgdos_row_overrun():
    # Truncate the declared length of a row so that its last value
    # does not fit: that value is set to the missing data value
    mdi = -1073741824.0
    rng = np.random.default_rng(1)
    rows, isc, expected = make_case(rng, 64, 4, np.float32, mdi=mdi)
    data = bytearray(pack_wgdos(rows, isc))
    assert unpack_wgdos(bytes(data), expected.size, mdi, 4).size

    # Row 0 header is at word 3; its second word holds ibit and nop
    nop_off = 4 * 4 + 2
    nop = int.from_bytes(data[nop_off : nop_off + 2], "big")
    data[nop_off : nop_off + 2] = (nop - 1).to_bytes(2, "big")
    # Remove the row's last word and keep the total length consistent
    last = 4 * (3 + 2 + nop - 1)
    del data[last : last + 4]

    with pytest.warns(RuntimeWarning, match="beyond the end of the row"):
        result = unpack_wgdos(bytes(data), expected.size, mdi, 4)

    assert result.size == expected.size
    assert (result.reshape(4, 64)[0] == mdi).any()
    np.testing.assert_array_equal(
        result.reshape(4, 64)[1:], expected.reshape(4, 64)[1:]
    )
