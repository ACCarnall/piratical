.. image:: docs/images/logo.jpeg

NIRSpec Piratical Pipeline
--------------------------

Plunder spectra from the JWST archive.


Finding sources on open shutters
--------------------------------

By default piratical finds archival spectra of your sources by matching them to the source catalogues in each program's MSA metadata files. Setting ``match_method="shutters"`` instead tests whether your sources fell on open MSA shutters in each exposure, whether or not the PI listed them, so it also finds sources observed serendipitously in background shutters or next to the intended target. ``match_method="both"`` combines the two::

    pipe = piratical.piratical_pipeline("my_catalogue.fits", match_method="both")

Shutter positions on the sky are computed from a fixed model of the MSA layout shipped with piratical, plus a scale, rotation and shift for each exposure fitted to the planned positions of the sources listed in its MSA file (good to a few mas). Exposures with fewer than two listed sources (e.g. blank-sky or calibration configurations) instead use the pointing in their FITS headers, taken from a small MAST query for their slitlet outlines and corrected using a calibrated exposure in the same visit where there is one (~25 mas), otherwise uncorrected (~175 mas). The ``astrometry`` and ``position_error_mas`` columns record which method was used for each match. Matches are saved to ``<catalogue>_shutter_matches.fits``. Your catalogue should be on the same astrometric frame as the catalogues used to design the observations: offsets of ~0.05 arcsec between catalogues are common and are a large fraction of the 0.2 arcsec shutter width. By default a source matches if its position is inside the best estimate of the open area of a shutter. ``shutter_margin`` (arcsec) makes this stricter (positive values) or more lenient (negative values, e.g. ``-0.03`` to accept sources on the shutter bars, which can still put light through the shutter if they're extended), and ``shutter_error_margin`` adds that many position errors to the margin, e.g. ``shutter_error_margin=1`` to only keep header-pointing matches which are secure.


Combining split observations
----------------------------

Some programs split one MSA pointing across several observations (e.g. CAPERS, program 6368), so a source can be observed in more than one visit. By default (``combine_observations=True``) the level 3 pipeline combines the exposures of these observations into one 2D spectrum per source. Observations with the same grating/filter are only combined if they're from the same program, have roll angles within 1 degree, share at least one source ID, place every shared source within 0.1 arcsec of the same sky position (so they're in the same field: source IDs aren't unique across a program's fields), and have no background or virtual slitlet numbers in common, which jwst would merge into one product. Combined products are named after all their visits joined by ``+``, e.g. ``12345_PRISM_jw06368013001+jw06368068001_s2d.fits``. Sources observed in only one of the combined observations get the same 2D spectrum as they would without combining. Set ``combine_observations=False`` to keep one product per visit.


Sources sharing a slitlet
-------------------------

The jwst pipeline calibrates each slitlet (path losses, wavelength zero point) for its primary source in the MSA file, and the level 3 pipeline makes one 2D spectrum per primary source. A source which isn't primary in every dither of its slitlet (e.g. it moves out of the slitlet in one nod, or another source is primary) would get calibrated for the wrong source and split across several products. Piratical therefore makes your matched sources primary in their slitlets wherever they're in them, when it cuts down the MSA files. If a slitlet contains more than one matched source, the level 2 pipeline is run again on those exposures with each further source made primary in turn (giving cal files named ``<exposure>_p2_cal.fits`` etc., using the MSA files in ``rate_files/pass2`` etc.). Before the level 3 pipeline, the slits of a slitlet with a primary source are all given the same source (your matched source if there is one, otherwise the source primary in the most dithers), so each slitlet gives one 2D spectrum, which is attributed to all of your sources matched to it. Dithers in which a slitlet has no primary source (e.g. your source has moved out of it) are left out, as the pipeline calibrates these as background, in different units.


1D extraction
-------------

1D spectra are extracted around the expected position of each source in its 2D spectrum, predicted from the MSA files rather than found from the data, so faint sources aren't confused with noise or brighter neighbours. Sources from the MSA catalogue are placed at their planned position in the shutter (or, if the slitlet's spectrum is for another source, at their MSA catalogue position relative to that source's planned position), sources found on open shutters at their input catalogue position relative to the slit's planned target (or, in background-only slitlets, at their sky position corrected for the pointing error measured from the MSA astrometry, which needs the cal files kept in ``cal_files``). On bright sources this is within one pixel of the trace 95% of the time. The extraction profile fit can still move the centroid by up to ``y_tolerance`` pixels (default 1), as sources aren't always where the MSA file planned them.

FAQ/things to note
------------------

Q: Code won't run, pipeline crashes

A: Based on our testing the most likely cause for this is incompatible/bugged versions of one or more of the STScI python packages the jwst pipeline depends on, try upgrading these to the latest version.

....................

Q: I'm getting errors that say something about the CRDS server connection failing

A: To run the JWST pipeline you need to set some environment variables so the pipeline can download calibration files, details available here: `here <https://jwst-pipeline.readthedocs.io/en/latest/jwst/user_documentation/reference_files_crds.html#crds-servers>`_. Sometimes the CRDS server seems to go down and you might need to wait a few hours to be able to connect to it again.

....................

Q: A step in the pipeline is failing, potentially saying something about missing ASDF or cannot reshape array?

A: You might have a partially downloaded rate or uncal file (depending on whether you're skipping the L1 pipeline or not). Since v0.5 downloads are written to a temporary .part file and only renamed once complete, so this shouldn't happen for new downloads, but files downloaded with older versions may still be truncated. Look in the uncal_files or rate_files directory for one or more files that are smaller than the others, try deleting them and running again.