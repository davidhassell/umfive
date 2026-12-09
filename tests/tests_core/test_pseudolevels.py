import umfive


def test_pseudolevels_and_vertical_levels():
    """Z and P are separate axes when both are present.

    tests/data/pseudolevels.pp has 8 records, each an 11x11 field
    with a constant value, with a lookup header derived from the first
    record of test.pp:

    * STASH 2530, LBVC=8: pressure levels LBLEV=2 (BLEV=700) and
      LBLEV=1 (BLEV=850), each with pseudolevels LBUSER5=3, 1, 2. The
      value is 100 * LBLEV + LBUSER5, and the records are not in the
      order of the axes.

    * STASH 413, LBVC=129, LBLEV=9999: pseudolevels LBUSER5=5 and 7,
      with value LBUSER5.

    """
    f = umfive.File("tests/data/pseudolevels.pp")
    names = {k: f[k] for k in f.data_variables}

    v = next(var for name, var in names.items() if "s02i530" in name)
    assert v.shape == (1, 2, 3, 11, 11)
    assert v.chunks == (1, 1, 1, 11, 11)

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
    assert s.shape == (1, 2, 11, 11)
    assert s.chunks == (1, 1, 11, 11)
    assert f[s.attrs["DIMENSION_LIST"][1][0]][...].tolist() == [5, 7]
    assert [float(s[0, i, 0, 0]) for i in range(2)] == [5.0, 7.0]
