"""Pure-Python (numpy) WGDOS unpacking.

See UMDP F03, appendix B, for a description of the packing algorithm.

The unpacking is done with vectorised numpy operations. The only
serial step is finding the start of each row, since each row header
gives the length of the row. Rows without bitmaps (the common case)
are unpacked in cache-sized chunks by `_unpack_plain_rows`, and fields
with bitmaps are unpacked all at once.

A value that extends beyond the end of its row is malformed data. It
is set to the missing data value and a `RuntimeWarning` is issued.

"""

from __future__ import annotations

import sys
import warnings

import numpy as np

_FLT_MAX = float(np.finfo(np.float32).max)
_FLT_MIN = float(np.finfo(np.float32).tiny)

# The approximate number of points to unpack at a time, chosen so that
# the working arrays fit in the CPU cache
_CHUNK_POINTS = 1 << 16


def _ibm_to_float32(words):
    """Convert 4-byte IBM hexadecimal floats to `np.float32`.

    Out-of-range values are clamped, as in the original C code:
    overflow gives +-inf and underflow gives +-0.

    :Parameters:

        words: `np.ndarray`
            The words, as unsigned integers.

    :Returns:

        `np.ndarray`
            The values, as float32.

    """
    # A sign bit, a 7-bit exponent of 16 with a bias of 64, and a 24-bit
    # fraction, i.e. (-1)**sign * mantissa/2**24 * 16**(exponent - 64)
    sign = (words & 0x80000000) != 0
    exponent = ((words >> 24) & 0x7F).astype(np.int64)
    mantissa = (words & 0x00FFFFFF).astype(np.float64)
    d = np.ldexp(mantissa, 4 * (exponent - 70))
    d = np.where(d > _FLT_MAX, np.inf, np.where(d < _FLT_MIN, 0.0, d))
    return np.where(sign, -d, d).astype(np.float32)


def _get_bits(words, pos):
    """Return the bits at the given positions of a big-endian stream.

    :Parameters:

        words: `np.ndarray`
            The stream as native 32-bit unsigned integers.

        pos: `np.ndarray`
            The bit positions, where 0 is the most significant bit of
            the first word.

    :Returns:

        `np.ndarray`
            Boolean array of the bit values.

    """
    shift = (31 - (pos & 31)).astype(np.uint32)
    return ((words[pos >> 5] >> shift) & 1).astype(bool)


def _word_pairs(words):
    """Return ``words[i] << 32 | words[i + 1]`` for all ``i``.

    Consecutive word pairs are combined so that a value that
    straddles a word boundary can be extracted with shifts.

    :Parameters:

        words: `np.ndarray`
            The native-endian 32-bit unsigned integer words.

    :Returns:

        `np.ndarray`
            The 64-bit pairs, with one fewer element than ``words``.

    """
    n = words.size - 1
    z = np.empty((n, 2), dtype=np.uint32)
    hi, lo = (1, 0) if sys.byteorder == "little" else (0, 1)
    z[:, hi] = words[:-1]
    z[:, lo] = words[1:]
    return z.view(np.uint64).reshape(n)


def _unpack_plain_rows(pairs, ibit, first, base, ix, prec, dtype):
    """Unpack rows that have no bitmaps.

    Every point of such a row is a packed value. Each row starts on a
    word boundary, so for a given number of bits per value the word
    index and shift of each value are the same for every row. Rows are
    therefore grouped by number of bits, and processed in chunks that
    are small enough to stay in the CPU cache, which is much faster
    than operating on the whole field at once.

    :Parameters:

        pairs: `np.ndarray`
            The word pairs, from `_word_pairs`.

        ibit: `np.ndarray`
            The number of bits per value of each row.

        first: `np.ndarray`
            The index of the first data word of each row.

        base: `np.ndarray`
            The base value of each row, as ``dtype``.

        ix: `int`
            The number of points in a row.

        prec: scalar
            The precision, as ``dtype``.

        dtype: `np.dtype`
            The output data type.

    :Returns:

        `np.ndarray`
            The unpacked data, with shape ``(len(ibit), ix)``.

    """
    iy = ibit.size

    # Make sure that the pairs cover any (malformed) row that is
    # shorter than its values need
    need = int((first + (((ix - 1) * ibit) >> 5)).max()) + 1
    if need > pairs.size:
        pairs = np.concatenate(
            [pairs, np.zeros(need - pairs.size, dtype=np.uint64)]
        )

    out = np.empty((iy, ix), dtype=dtype)
    cols = np.arange(ix, dtype=np.int64)
    rows_per_chunk = max(1, _CHUNK_POINTS // ix)

    order = np.argsort(ibit, kind="stable")
    sorted_ibit = ibit[order]
    edges = np.flatnonzero(np.diff(sorted_ibit)) + 1
    group_starts = np.concatenate(([0], edges))
    group_ends = np.concatenate((edges, [iy]))

    chunk = np.empty((rows_per_chunk, ix), dtype=dtype)
    for start, end in zip(group_starts, group_ends):
        nbit = int(sorted_ibit[start])
        if nbit == 0:
            rows = order[start:end]
            out[rows] = base[rows, None]
            continue

        bit_pos = cols * nbit
        word_offset = bit_pos >> 5
        shift = (64 - nbit - (bit_pos & 31)).astype(np.uint64)
        mask = np.uint64((1 << nbit) - 1)

        for c in range(start, end, rows_per_chunk):
            rows = order[c : min(end, c + rows_per_chunk)]
            values = pairs[first[rows, None] + word_offset]
            values >>= shift
            values &= mask
            tmp = chunk[: rows.size]
            # Convert and multiply in the output precision
            np.multiply(values, prec, out=tmp, dtype=dtype, casting="unsafe")
            tmp += base[rows, None]
            out[rows] = tmp

    return out


def unpack_wgdos(data, nout, mdi, word_size, byte_order=None):
    """Unpack WGDOS packed data.

    :Parameters:

        data: `bytes`
            The raw bytes of the packed data.

        nout: `int`
            The size of the unpacked data in words.

        mdi: `float`
            The missing data value.

        word_size: `int`
            The word size (``4`` or ``8``).

        byte_order: `str` or `None`, optional
            The byte order of the file (``'big'`` or ``'little'``),
            if known. This is used to choose the byte swapping when
            the header is otherwise ambiguous. If `None`, or if it is
            inconsistent with the header, then the layout is found by
            inspecting the header.

    :Returns:

        `np.ndarray`
            The unpacked data in a 1-d array.

    """
    if word_size not in (4, 8):
        raise ValueError("word_size must be 4 or 8")
    if nout < 0:
        raise ValueError("nout must be >= 0")

    dtype = np.dtype(np.float32 if word_size == 4 else np.float64)

    buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size < 16:
        raise RuntimeError("WGDOS data header record mismatch")

    # The layouts, keyed by the size of the byte swap, are: big-endian
    # (0), 4-byte swapped, and 8-byte swapped. Each gives the header
    # offsets of the row length and the number of rows, and the
    # byte order in which to read them.
    layouts = {0: (8, 10, ">"), 4: (10, 8, "<"), 8: (14, 12, "<")}
    order_of_trial = [0, 4, 8]
    if byte_order is not None:
        # Try the layout implied by the known byte order first
        preferred = 0 if byte_order == "big" else word_size
        order_of_trial.remove(preferred)
        order_of_trial.insert(0, preferred)

    # Find the layout by checking that the row length and number of
    # rows in the header are consistent with ``nout``. This test alone
    # is ambiguous for some shapes (e.g. 256x17 when 4-byte swapped),
    # which is why the known byte order is tried first.
    header = buf[:16]
    swap = None
    for size in order_of_trial:
        ix_off, iy_off, order = layouts[size]
        ix = int(header[ix_off : ix_off + 2].view(order + "i2")[0])
        iy = int(header[iy_off : iy_off + 2].view(order + "i2")[0])
        if ix * iy == nout:
            swap = size
            break

    if swap is None:
        raise RuntimeError("WGDOS data header record mismatch")

    if swap:
        nswap = buf.size // swap * swap
        buf = buf.copy()
        buf[:nswap] = buf[:nswap].reshape(-1, swap)[:, ::-1].ravel()

    nwords = buf.size // 4
    # Native-endian words, with two words of padding so that the last
    # word can always be part of a word pair.
    words = np.zeros(nwords + 2, dtype=np.uint32)
    words[:nwords] = buf[: nwords * 4].view(">u4")

    isc = int(words[1:2].view(np.int32)[0])
    ix = int(buf[8:10].view(">i2")[0])
    iy = int(buf[10:12].view(">i2")[0])
    prec = dtype.type(2.0**isc)
    mdi = dtype.type(mdi)

    # Locate the row headers (the only serial part)
    starts = np.empty(iy, dtype=np.int64)
    icx = 3
    for j in range(iy):
        if icx + 1 >= nwords:
            raise ValueError("WGDOS data is truncated")
        starts[j] = icx
        icx += int(words[icx + 1] & 0xFFFF) + 2

    if icx > nwords:
        raise ValueError("WGDOS data is truncated")

    base = _ibm_to_float32(words[starts]).astype(dtype)
    ibit = (words[starts + 1] >> 16).astype(np.int64)
    first = starts + 2  # the first data word of each row

    btzer = ibit >= 128
    ibit -= 128 * btzer
    btmin = ibit >= 64
    ibit -= 64 * btmin
    btmis = ibit >= 32
    ibit -= 32 * btmis

    if (ibit > 32).any():
        raise RuntimeError(
            f"Number of bits used to pack wgdos data = {ibit.max()} "
            "must be <= 32"
        )

    pairs = _word_pairs(words)

    # The end of each row, in bits
    rowend = (first + (words[starts + 1] & 0xFFFF).astype(np.int64)) * 32

    plain = not (btzer.any() or btmin.any() or btmis.any())
    if plain and (first * 32 + ix * ibit > rowend).any():
        # Some rows do not contain all of their values, so use the
        # general path, which flags those values as missing
        plain = False

    if plain:
        # The common case of no bitmaps
        out = _unpack_plain_rows(pairs, ibit, first, base, ix, prec, dtype)
        return out.reshape(nout)

    # Fields with bitmaps are unpacked all at once. A value is extracted
    # from its word pair by shifting left, to discard the bits before
    # it, and then right, to discard the bits after it.
    rshift = (64 - ibit).astype(np.uint8)

    # Bitmaps, in the order: missing, minimum, zero
    cols = np.arange(ix, dtype=np.int64)

    def bitmap(flag, index):
        rows = np.flatnonzero(flag)
        out = np.zeros((iy, ix), dtype=bool)
        if rows.size:
            pos = (first[rows] * 32 + index[rows] * ix)[:, None] + cols
            out[rows] = _get_bits(words, pos)
        return out

    imis = bitmap(btmis, np.zeros(iy, dtype=np.int64))
    imin = bitmap(btmin, btmis.astype(np.int64))
    # A zero bitmap has 1 for points that are *not* zero
    izer = btzer[:, None] & ~bitmap(btzer, btmis.astype(np.int64) + btmin)

    # The points that have a packed value
    packed = ~(imis | imin | izer) & (ibit > 0)[:, None]
    counts = packed.sum(axis=1)
    total = int(counts.sum())

    # Points that are not packed values (minimum, and those of rows
    # with no bits per value) have the base value, unless overridden
    # below
    out = np.empty((iy, ix), dtype=dtype)
    out[:] = base[:, None]

    if total:
        # The packed values start at the next word boundary after the
        # bitmaps
        nmaps = btmis.astype(np.int64) + btmin + btzer
        data0 = first + (nmaps * ix + 31) // 32

        # The bit position of the k-th packed value in a row is
        # ``start + k * ibit``, where k is the index of the value
        # within its row.
        offsets = np.cumsum(counts) - counts
        start = data0 * 32 - offsets * ibit
        pos = np.repeat(start, counts) + np.arange(total) * np.repeat(
            ibit, counts
        )

        w = np.minimum(pos >> 5, pairs.size - 1)
        n = (pairs[w] << (pos & 31).astype(np.uint8)) >> np.repeat(
            rshift, counts
        )
        out[packed] = n.astype(dtype) * prec + np.repeat(base, counts)

        # Values that extend beyond the end of their row are malformed
        # data, so set them to the missing data value
        bad = pos + np.repeat(ibit, counts) > np.repeat(rowend, counts)
        if bad.any():
            overrun = np.zeros((iy, ix), dtype=bool)
            overrun[packed] = bad
            out[overrun] = mdi
            warnings.warn(
                f"WGDOS data has {int(bad.sum())} value(s) in "
                f"{np.unique(np.nonzero(overrun)[0]).size} row(s) that "
                "extend beyond the end of the row. These have been set "
                "to the missing data value.",
                RuntimeWarning,
                stacklevel=2,
            )

    # Zeros take precedence over missing data, as in the original C
    # code
    out[imis] = mdi
    out[izer] = 0

    return out.reshape(nout)
