from umfive import File


def test_wgdos_extension_importable():
    from umfive import _wgdos

    assert hasattr(_wgdos, "unwgdos")


def test_wgdos_read():
    # NOTE: wgdos_packed.pp is old, of unknown origin, and may be
    #       slightly malformed: its row 10 declares one more 16-bit
    #       packed value (149) than fits in its stated length (80
    #       words). The unpacker reads that last value from the word
    #       after the end of the row (i.e. the next row's header),
    #       which is why element 2111 is 5.3322754 and the mean is
    #       3.808475. The original C code read the same location
    #       without byte-swapping it, giving -6.720703 and 3.808042.
    #       Everything else in the file is bit-identical to the C
    #       result. See test_wgdos_unpack.py for tests that do not
    #       depend on this file.
    f = File("tests/data/wgdos_packed.pp")
    name = tuple(f.data_variables)[0]
    data = f[name][...]
    assert data.shape == (1, 1, 145, 192)
    assert data.item(0) == -3.078369140625
    assert data.item(-1) == -9.35107421875
    assert data.mean() == 3.808475
