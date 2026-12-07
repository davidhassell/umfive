import numpy as np
import pytest

from umfive import File


def test_wgdos_extension_importable():
    from umfive import _wgdos

    assert hasattr(_wgdos, "unwgdos")


def test_wgdos_read():
    # NOTE: wgdos_packed.pp is old, of unknown origin, and may be
    #       slightly malformed: its row 10 declares one more 16-bit
    #       packed value (149) than fits in its stated length (80
    #       words). The unpacker sets that value (element 2111) to
    #       the missing data value and issues a RuntimeWarning. The
    #       original C code instead read it from the next row's
    #       header, without byte-swapping it, giving -6.720703.
    #       Everything else in the file is bit-identical to the C
    #       result. See test_wgdos_unpack.py for tests that do not
    #       depend on this file.
    f = File("tests/data/wgdos_packed.pp")
    name = tuple(f.data_variables)[0]
    with pytest.warns(RuntimeWarning, match="beyond the end of the row"):
        data = f[name][...]

    assert data.shape == (1, 1, 145, 192)
    assert data.item(0) == -3.078369140625
    assert data.item(-1) == -9.35107421875
    assert data.item(2111) == -1073741824.0
    good = np.delete(data.ravel(), 2111)
    assert (good != -1073741824.0).all()
    assert good.mean() == np.float32(3.8084202)
