.. image:: docs/images/logo.jpeg

NIRSpec Piratical Pipeline
--------------------------

Plunder spectra from the JWST archive.

Piratical takes a catalogue of your sources, finds every public JWST NIRSpec MSA (and fixed slit) observation of them in the archive, downloads the data and reduces it with the jwst pipeline, giving a 2D and 1D spectrum of each source in each observation. Sources are found both in the source catalogues of each program's MSA files and on any open shutter or fixed slit they happened to fall on, so serendipitous spectra (e.g. sources in background shutters) are found too. The MSA files are cut down to your sources before reduction, so only their spectra are made.


Quick start
-----------

Install piratical (it needs the `jwst pipeline <https://github.com/spacetelescope/jwst>`_ and `mastquery <https://github.com/gbrammer/mastquery>`_) and set up `CRDS <https://jwst-pipeline.readthedocs.io/en/latest/jwst/user_documentation/reference_files_crds.html#crds-servers>`_ so the jwst pipeline can get its calibration files::

    pip install piratical
    export CRDS_SERVER_URL=https://jwst-crds.stsci.edu
    export CRDS_PATH=$HOME/crds_cache

Your catalogue needs ``ID``, ``RA`` and ``DEC`` columns (degrees) and can be a FITS file, astropy Table or pandas DataFrame. In a new directory (piratical writes all its files to the current directory)::

    import piratical

    pipe = piratical.piratical_pipeline("my_catalogue.fits", skip_l1_pipeline=True)
    pipe.run_pipeline()

Setting up the pipeline queries MAST, matches your sources and writes ``my_catalogue_nirspec_observations.fits``, listing every spectrum that will be made, so you can check what you'll get before downloading anything. Observations from visits that failed or only partly executed (e.g. jw04106007001, which stopped early) are left out by default, and piratical prints which ones; set ``keep_bad_visits=True`` to keep them (see "Visits that didn't execute correctly" below). ``run_pipeline()`` then downloads the data and runs the level 1 (unless skipped), 2 and 3 pipelines and the 1D extraction. ``skip_l1_pipeline=True`` downloads the MAST rate files instead of the raw data, which is much faster and smaller, but without the flicker noise correction piratical applies at level 1: good for a first look, then re-run without it for science. For worked examples see the `example notebooks <https://github.com/ACCarnall/piratical_pipeline/tree/master/examples>`_.

Useful options (see the ``piratical_pipeline`` docstring for all of them):

- ``programs=["3543", "4233"]``, ``gratings=["PRISM", "G395M"]``: only use these programs/gratings.
- ``match_method``: ``"both"`` (default), ``"catalogue"`` (MSA catalogue matches within ``match_radius``, default 0.2 arcsec) or ``"shutters"`` (sources on open shutters).
- ``shutter_margin``, ``shutter_error_margin``: how far inside a shutter a source must be to count.
- ``fixed_slits``, ``fixed_slit_mode``: search the fixed slits of MSA exposures and fixed slit mode observations (both default True).
- ``combine_observations``: combine observations of the same pointing into one spectrum (default True).
- ``remove_contaminated_backgrounds``: leave potentially contaminated nods out of background subtraction (default False).
- ``keep_bad_visits=True``: keep visits that didn't execute correctly (see below), which are otherwise left out.
- ``force_mast_update=True``: rebuild the cache (see below) from a new MAST query.


Outputs
-------

- ``<catalogue>_nirspec_observations.fits``: one row per source per 2D spectrum, with your catalogue's columns plus the program, grating/filter, exposure time and how the source was found (see below).
- ``s2d_files/``: 2D spectra, named ``<ID>_<grating>_<visit>_s2d.fits`` (e.g. ``12345_PRISM_jw03543001001_s2d.fits``), with ``s2d_sources.csv`` mapping each file to your source.
- ``x1d_files/``: 1D spectra as text files of wavelength (Angstrom), flux and error (erg/s/cm^2/Angstrom).
- ``plots/``: a plot of each 2D and 1D spectrum.
- ``uncal_files/``, ``rate_files/``, ``cal_files/``: downloaded and intermediate files (``rate_files/`` also holds the MSA files cut down to your sources).

Main columns of the observations table:

- ``match_method``: ``catalogue`` (MSA catalogue match), ``shutters`` (found on an open shutter), ``fixed_slit`` (in a fixed slit of an MSA exposure) or ``fixed_slit_mode`` (fixed slit mode observation).
- ``RA_2``, ``DEC_2``, ``separation``: the matched MSA source and its distance (arcsec) from yours.
- ``exptime``, ``n_nods``: exposure time and number of dither points (nods) the spectrum is made from.
- ``filebase``: the visit(s) of the spectrum, joined by ``+`` for combined observations.
- ``slitlet_id``, ``msa``, ``fixed_slit``, ``fixed_slit_name``: where the spectrum comes from.
- Quality flags, see below: ``shared_shutter``, ``background_potentially_contaminated``, ``no_sky_subtraction``, ``bad_visit``.


Cache
-----

The MSA files and the tables built from MAST queries of all public NIRSpec exposures, MSA sources and MSA astrometry (``NIRSpec_all_*.fits``) are the same for every catalogue, so they're kept in a cache folder shared by all your piratical runs, in any directory. It's ``~/.cache/piratical`` by default, or set the ``PIRATICAL_CACHE`` environment variable (or ``cache_dir`` option) to put it elsewhere. When the pipeline is set up it prints when the cache was last updated from MAST. The cache is updated automatically when it's more than 3 days old (``cache_update_days``), adding only new observations, or rebuilt from scratch with ``force_mast_update=True``. If an automatic update fails, e.g. with no internet connection, the cached tables are used. Several runs can share the cache at once: only one updates it at a time. The first run in a directory set up by an older version of piratical adds its MSA files and tables to the cache (if the cache doesn't have them yet), so they aren't downloaded again.


How it works
------------

**Finding sources on open shutters.** Shutter positions are computed for each exposure from a model of the MSA fitted to the planned positions of the sources in its MSA file (good to a few mas), or from the header pointing for exposures with fewer than two listed sources (~25 mas if corrected with another exposure in the visit, ~175 mas otherwise). Your catalogue should be on the same astrometric frame as the catalogues used to design the observations: offsets of ~0.05 arcsec are common, a large fraction of the 0.2 arcsec shutter width. Sources found on open shutters are added to the MSA files as sources of their own (IDs of 800000000 plus their catalogue row) at their input position, in the dithers they're on a shutter in, so each gets its own spectrum calibrated as a point source at its position. Sources sharing their shutter with another source are flagged ``shared_shutter``, as their spectra may be blended.

**Sources sharing a slitlet.** The jwst pipeline calibrates each slitlet for its primary source, so piratical makes your sources primary in their slitlets. If a slitlet contains more than one of your sources, its exposures are reduced again at level 2 with each further source made primary in turn (``<exposure>_p2_cal.fits`` etc.). Each source's spectrum is only made from the dithers in which it's in the slitlet.

**Combining split observations.** Some programs split one pointing across several observations (e.g. CAPERS). These are combined into one 2D spectrum per source if they have the same program, grating/filter and roll angle (within 1 degree) and their shared sources are at the same positions. Combined products are named after all their visits, e.g. ``12345_PRISM_jw06368013001+jw06368068001_s2d.fits``.

**Fixed slits.** Sources are also looked for in the S200A1, S200A2, S400A1 and S200B1 fixed slits of MSA exposures (IDs of 900000000 plus their catalogue row) and of fixed slit mode observations (where the slit is read out). Fixed slit mode slits are placed on the sky using the planned target position, good to ~20 mas after a target acquisition, otherwise a few tenths of an arcsec. Single-pointing visits where the slit rotation is ambiguous (~7% of exposures) are skipped.

**Visits that didn't execute correctly.** Exposures from visits whose status (``VISITSTA`` header keyword) isn't ``SUCCESSFUL``, or which weren't taken while fine guiding (``PCS_MODE`` isn't ``FINEGUIDE``, e.g. after a failed guide star acquisition, so the slits may be off their targets), are left out of the observations table and aren't downloaded or reduced. Piratical prints which visits were left out. With ``keep_bad_visits=True`` they're kept and their spectra flagged ``bad_visit``.

**Skipping empty detectors.** Piratical predicts which detector(s) the spectra of the cut down MSA files fall on and doesn't download or reduce the others (``skip_empty_detectors=True``). The prediction is cautious, so occasionally a detector with no spectra on it is still downloaded. Both detectors are always used for fixed slit mode.

**1D extraction.** 1D spectra are optimally extracted at the position each source is expected at in its 2D spectrum, from the MSA files, rather than at a trace found in the data, so faint sources aren't confused with noise or neighbours. If a significant trace (signal to noise of at least ``y_search_snr``, default 10) is within ``y_search`` pixels (default 3), it's used as the starting position instead, and the fit can move the centroid by up to ``y_tolerance`` pixels (default 1). By default the spatial profile is re-fitted along the spectrum in a rolling window (``rolling_width_pix``, default 51); ``method="simple"`` uses one profile, fitted to the wavelength-collapsed spectrum, at all wavelengths, e.g. ``extract_1d(s2d_file, method="simple")``.


Background subtraction
----------------------

The jwst pipeline subtracts the background of each exposure using the exposures at its other nods, so the background under a source comes from its shutter in the other nods. Piratical flags spectra where this may have gone wrong:

- ``background_potentially_contaminated``: another source is on the source's shutter, or within ``contaminated_background_clearance`` shutter pitches (default 0.5, ~0.27 arcsec) of it along the slitlet, in some of its background nods, so its background may be over-subtracted. All nods are still used by default. With ``remove_contaminated_backgrounds=True`` the contaminated nods are left out of the source's background instead (a little noisier), and dithers with no clean nods are left out of its spectrum.
- ``no_sky_subtraction``: the spectrum includes exposures that are the only one of their MSA configuration (or fixed slit mode exposure sequence) in their grating/filter, e.g. un-nodded high resolution grating observations. These have no other nods to subtract, so the jwst pipeline skips their background subtraction and the sky is left in the spectrum.

Piratical doesn't currently support master background subtraction (building the background from dedicated sky shutters), so spectra flagged ``no_sky_subtraction`` aren't sky subtracted at all, and the contamination check assumes nod subtraction.


FAQ/things to note
------------------

Q: Code won't run, pipeline crashes

A: Based on our testing the most likely cause for this is incompatible/bugged versions of one or more of the STScI python packages the jwst pipeline depends on, try upgrading these to the latest version.

....................

Q: I'm getting errors that say something about the CRDS server connection failing

A: To run the JWST pipeline you need to set some environment variables so the pipeline can download calibration files, details available here: `here <https://jwst-pipeline.readthedocs.io/en/latest/jwst/user_documentation/reference_files_crds.html#crds-servers>`_. Sometimes the CRDS server seems to go down and you might need to wait a few hours to be able to connect to it again.

....................

Q: Can I stop a run and restart it later?

A: Yes. Re-running in the same directory reuses the cache and skips files that are already downloaded (downloads are only saved once complete), but the level 2 and 3 pipelines are run again from the start.
