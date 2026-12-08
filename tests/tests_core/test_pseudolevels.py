import numpy as np

import umfive
from umfive import LocalPosixReader
from umfive.constants import (
    INDEX_BLEV,
    INDEX_LBLEV,
    INDEX_LBUSER4,
    INDEX_LBUSER5,
    INDEX_LBVC,
    N_INT_HDR,
    N_REAL_HDR,
)
from umfive.core import detect_file_type, scan_pp_headers


def _fortran_record(payload):
    n = len(payload).to_bytes(4, "little")
    return n + payload + n


def _write_file(path, fields):
    """Write a PP file based on the first record of test.pp.

    :Parameters:

        fields: sequence of `dict`
            One per record. The keys are ``stash``, ``lbvc``,
            ``lblev``, ``blev``, ``lbuser5`` and ``value``.

    """
    src = "tests/data/test.pp"
    with LocalPosixReader(src) as reader:
        rec = scan_pp_headers(reader, detect_file_type(reader))[0]

    with open(src, "rb") as fh:
        raw = fh.read()

    nhdr = N_INT_HDR + N_REAL_HDR
    hdr0 = np.frombuffer(
        raw[rec.header_offset : rec.header_offset + nhdr * 4], dtype="<i4"
    ).copy()
    data0 = np.frombuffer(
        raw[rec.data_offset : rec.data_offset + rec.disk_length], dtype="<f4"
    )

    blob = b""
    for field in fields:
        hdr = hdr0.copy()
        hdr[INDEX_LBUSER4] = field["stash"]
        hdr[INDEX_LBVC] = field["lbvc"]
        hdr[INDEX_LBLEV] = field["lblev"]
        hdr[INDEX_LBUSER5] = field["lbuser5"]
        hdr.view("<f4")[N_INT_HDR + INDEX_BLEV] = field["blev"]
        data = np.full_like(data0, field["value"])
        blob += _fortran_record(hdr.tobytes()) + _fortran_record(
            data.tobytes()
        )

    path.write_bytes(blob)


def test_pseudolevels_and_vertical_levels(tmp_path):
    """Z and P are separate axes when both are present."""
    fields = []
    # 2 pressure levels, each with 3 pseudolevels. Written in an
    # order that is not the order of the axes.
    for lblev, blev in ((2, 700.0), (1, 850.0)):
        for p in (3, 1, 2):
            fields.append(
                {
                    "stash": 2530,
                    "lbvc": 8,
                    "lblev": lblev,
                    "blev": blev,
                    "lbuser5": p,
                    "value": 100 * lblev + p,
                }
            )

    # Pseudolevels on a surface field
    for p in (5, 7):
        fields.append(
            {
                "stash": 413,
                "lbvc": 129,
                "lblev": 9999,
                "blev": 0.0,
                "lbuser5": p,
                "value": p,
            }
        )

    path = tmp_path / "pseudolevels.pp"
    _write_file(path, fields)

    f = umfive.File(str(path))
    names = {k: f[k] for k in f.data_variables}
    v = next(var for name, var in names.items() if "s02i530" in name)
    assert v.shape[:2] == (1, 2) and v.shape[2] == 3
    assert len(v.shape) == 5
    assert v.chunks[:3] == (1, 1, 1)

    # Pressure levels are in reverse order of LBLEV
    data = v[...]
    for zi, lblev in enumerate((2, 1)):
        for pi, p in enumerate((1, 2, 3)):
            assert (data[0, zi, pi] == 100 * lblev + p).all()

    # The pseudolevel coordinate has the real LBUSER5 values
    p_ncvar = v.attrs["DIMENSION_LIST"][2][0]
    assert f[p_ncvar][...].tolist() == [1, 2, 3]

    # Pseudolevels without a vertical axis
    s = next(var for name, var in names.items() if "s00i413" in name)
    assert s.shape[0] == 1 and s.shape[1] == 2 and len(s.shape) == 4
    assert s.chunks[:2] == (1, 1)
    assert f[s.attrs["DIMENSION_LIST"][1][0]][...].tolist() == [5, 7]
    assert [float(s[0, i, 0, 0]) for i in range(2)] == [5.0, 7.0]
