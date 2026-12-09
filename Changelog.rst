Version 0.6.0
-------------

**not yet released**

* Pseudolevels now have their own dimension, so that variables with
  both vertical levels and pseudolevels have 5-d data (time, vertical,
  pseudolevel, Y, X), with a chunk shape of (1, 1, 1, Y, X). A
  pseudolevel dimension is always created if there are any
  pseudolevels, even if there is only one. Pseudolevels on a single,
  unspecified level have no vertical dimension.
* Data variables whose lookup headers do not fill their time, vertical
  and pseudolevel grid are now skipped, with a warning, rather than
  being padded with NaNs
* Parse ``below=`` (rather than ``below_``) in the STASH-to-CF table,
  and create a scalar ``radiation_wavelength`` auxiliary coordinate
  for surface radiation fluxes, such as STASH codes 1203 and 1204
* Remove the unintended ``chunk_shape`` attribute of
  `umfive.DataVariable` (use ``chunks``)

Version 0.5.0
-------------

**2026-11-12**

* New function: `umfive.add_stash_record`
  (https://github.com/NCAS-CMS/umfive/issues/63)
* Update the `STASH_to_CF.txt` file to include more 1.5m and 10m
  vertical coordinates; more units; and atmosphere STASH codes up to
  UM vn14.2 (https://github.com/NCAS-CMS/umfive/issues/63)
* New lookup header inspection methods:
  `umfive.DataVariable.lookup_header`,
  `umfive.DataVariable.lookup_header_items`
  (https://github.com/NCAS-CMS/umfive/issues/57)
* Allow the decoding of run length encoded data
  (https://github.com/NCAS-CMS/umfive/issues/57)
* Fix multiple issues when reading UM dumps
  (https://github.com/NCAS-CMS/umfive/issues/57)
* Include ``--help`` option to `umdump`
  (https://github.com/NCAS-CMS/umfive/issues/50)

Version 0.4.0
-------------

**2026-10-13**

* Add documentation pages
  (https://github.com/NCAS-CMS/umfive/issues/34)
* Fix vertical dimension for single-surface variables
  (https://github.com/NCAS-CMS/umfive/issues/36)
* Fix bug when creating bounds and orography for atmosphere hybrid
  height coordinates (https://github.com/NCAS-CMS/umfive/issues/47)

Version 0.3.0
-------------

**2026-08-14**

* First public release.
