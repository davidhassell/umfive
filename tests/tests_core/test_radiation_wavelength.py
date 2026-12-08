import numpy as np

import umfive
from umfive import LocalPosixReader
from umfive.constants import (
    INDEX_LBLEV,
    INDEX_LBSRCE,
    INDEX_LBUSER4,
    INDEX_LBUSER5,
    INDEX_LBUSER7,
    INDEX_LBVC,
    N_INT_HDR,
    N_REAL_HDR,
)
from umfive.core import detect_file_type, scan_pp_headers
from umfive.stash import _parse_cf_extra


def _fortran_record(payload):
    n = len(payload).to_bytes(4, "little")
    return n + payload + n


def test_parse_cf_extra_below():
    assert _parse_cf_extra("below=690nm") == {"below": ["690", "nm"]}
    assert _parse_cf_extra("below_690nm") == {}


def test_below_gives_radiation_wavelength_coordinate(tmp_path):
    """STASH 1204 has a 'below=690nm' qualifier, on a surface field."""
    src = "tests/data/test.pp"
    with LocalPosixReader(src) as reader:
        rec = scan_pp_headers(reader, detect_file_type(reader))[0]

    with open(src, "rb") as fh:
        raw = fh.read()

    nhdr = N_INT_HDR + N_REAL_HDR
    hdr = np.frombuffer(
        raw[rec.header_offset : rec.header_offset + nhdr * 4], dtype="<i4"
    ).copy()
    data = raw[rec.data_offset : rec.data_offset + rec.disk_length]

    hdr[INDEX_LBUSER4] = 1204
    hdr[INDEX_LBUSER5] = 0
    hdr[INDEX_LBVC] = 129
    hdr[INDEX_LBLEV] = 9999
    hdr[INDEX_LBSRCE] = 13081111
    hdr[INDEX_LBUSER7] = 1

    path = tmp_path / "below.pp"
    path.write_bytes(
        _fortran_record(hdr.tobytes()) + _fortran_record(data)
    )

    f = umfive.File(str(path))
    v = f["UM_m01s01i204_vn1308"]
    assert v.shape[0] == 1 and len(v.shape) == 3
    assert "radiation_wavelength" in v.attrs["coordinates"].split()

    rwl = f["radiation_wavelength"]
    assert rwl.attrs["units"] == "nm"
    assert rwl[()] == 690
    assert (f["radiation_wavelength_bounds"][...] == [0, 690]).all()
