.. image:: docs/images/logo.jpeg

NIRSpec Piratical Pipeline
--------------------------

Plunder spectra from the JWST archive.


Finding sources on open shutters
--------------------------------

Piratical finds archival spectra of your sources in two ways: by matching them to the source catalogues in each program's MSA metadata files, and by testing whether they fell on open MSA shutters in each exposure, whether or not the PI listed them, which also finds sources observed serendipitously in background shutters or next to the intended target. By default (``match_method="both"``) it does both, preferring the catalogue match where a source is found both ways. Set ``match_method="catalogue"`` or ``"shutters"`` to use only one::

    pipe = piratical.piratical_pipeline("my_catalogue.fits", match_method="catalogue")

Shutter positions on the sky are computed from a fixed model of the MSA layout shipped with piratical, plus a scale, rotation and shift for each exposure fitted to the planned positions of the sources listed in its MSA file (good to a few mas). Exposures with fewer than two listed sources (e.g. blank-sky or calibration configurations) instead use the pointing in their FITS headers, taken from a small MAST query for their slitlet outlines and corrected using a calibrated exposure in the same visit where there is one (~25 mas), otherwise uncorrected (~175 mas). How many sources were matched with each method is printed when the pipeline is set up. Sources found on open shutters are added to the cut-down MSA files as sources of their own (with source IDs of 800000000 plus their row in your catalogue, and your ID as the alias), at their input position, in each dither in which they're on an open shutter. So each gets its own 2D spectrum, calibrated as a point source at its own position and made only from the dithers in which it's in the slitlet. Sources sharing their shutter with another source in some dithers are still reduced as normal, but flagged (``shared_shutter`` column), as their spectra may be blended. Matches are listed in ``<catalogue>_nirspec_observations.fits`` with ``match_method`` set to ``shutters``. Your catalogue should be on the same astrometric frame as the catalogues used to design the observations: offsets of ~0.05 arcsec between catalogues are common and are a large fraction of the 0.2 arcsec shutter width. By default a source matches if its position is inside the best estimate of the open area of a shutter. ``shutter_margin`` (arcsec) makes this stricter (positive values) or more lenient (negative values, e.g. ``-0.03`` to accept sources on the shutter bars, which can still put light through the shutter if they're extended), and ``shutter_error_margin`` adds that many position errors to the margin, e.g. ``shutter_error_margin=1`` to only keep header-pointing matches which are secure.


Combining split observations
----------------------------

Some programs split one MSA pointing across several observations (e.g. CAPERS, program 6368), so a source can be observed in more than one visit. By default (``combine_observations=True``) the level 3 pipeline combines the exposures of these observations into one 2D spectrum per source. Observations with the same grating/filter are only combined if they're from the same program, have roll angles within 1 degree, share at least one source ID, place every shared source within 0.1 arcsec of the same sky position (so they're in the same field: source IDs aren't unique across a program's fields), and have no background or virtual slitlet numbers in common, which jwst would merge into one product. Combined products are named after all their visits joined by ``+``, e.g. ``12345_PRISM_jw06368013001+jw06368068001_s2d.fits``. Sources observed in only one of the combined observations get the same 2D spectrum as they would without combining. Which observations will be combined is decided when the pipeline is set up, and ``<catalogue>_nirspec_observations.fits`` gives one row per source per combined product: its ``filebase`` column gives the visits joined by ``+``, ``exptime`` is the total exposure time of the MSA configurations it's in, counting only the dither points (nods) its spectrum is made from (see below), and ``n_nods`` is the number of those dither points, summed over its configurations. Set ``combine_observations=False`` to keep one product per visit.


Sources sharing a slitlet
-------------------------

The jwst pipeline calibrates each slitlet (path losses, wavelength zero point) for its primary source in the MSA file, and the level 3 pipeline makes one 2D spectrum per primary source. A source which isn't primary in every dither of its slitlet (e.g. it moves out of the slitlet in one nod, or another source is primary) would get calibrated for the wrong source and split across several products. Piratical therefore makes your matched sources primary in their slitlets wherever they're in them, when it cuts down the MSA files. If a slitlet contains more than one matched source, the level 2 pipeline is run again on those exposures with each further source made primary in turn (giving cal files named ``<exposure>_p2_cal.fits`` etc., using the MSA files in ``rate_files/pass2`` etc.). Before the level 3 pipeline, the slits of a slitlet with a primary source are all given the same source (your matched source if there is one, otherwise the source primary in the most dithers), so each slitlet gives one 2D spectrum, which is attributed to all of your sources matched to it. Each source's spectrum is only made from the dithers in which it's in the slitlet: the slitlet is left out of the level 2 pass for that source in the other dithers (e.g. where it has moved out of the slitlet in one nod).


Background subtraction
----------------------

The jwst pipeline subtracts the background of MSA exposures using the exposures at the other dither points (nods), so the background under a source comes from the same shutter in the other nods. A nod is potentially contaminated if another source listed in the MSA file (or another of your sources found on an open shutter) is on the source's shutter in it, or within ``contaminated_background_clearance`` shutter pitches (default 0.5, about 0.27 arcsec) of the source's position along the slitlet, e.g. a bright neighbour just across the bar in the next shutter. Piratical flags sources with potentially contaminated background nods (``background_potentially_contaminated`` column) but by default still uses all their nods. With ``remove_contaminated_backgrounds=True``, sources with some potentially contaminated nods are instead reduced in another level 2 pass (as for shared slitlets) whose associations only list the uncontaminated nods as background, which is a little noisier. Dithers with no uncontaminated nods are then left out of the source's spectrum, and sources left with no dithers in an MSA configuration aren't reduced from it at all, and are listed when the pipeline is set up. Set ``contaminated_background_clearance=0`` to only check the shutter. The check assumes nod background subtraction, so the flag means little for programs using only master background subtraction. Exposures that are the only one of their MSA configuration (or fixed slit mode exposure sequence) in their grating/filter have no other nods to subtract, so the jwst pipeline skips their background subtraction. Spectra including any such exposures are flagged (``no_sky_subtraction`` column), and their number is printed when the pipeline is set up. Piratical doesn't apply master background subtraction, so these spectra are left with the sky in them.


Fixed slits
-----------

The S200A1, S200A2, S400A1 and S200B1 fixed slits are open in every MSA exposure. By default (with ``match_method="both"`` or ``"shutters"``, and ``fixed_slits=True``), piratical also looks for your sources in them, placing the slits on the sky with the same per-exposure MSA astrometry as the shutters. Sources found there are added to the cut-down MSA files as fixed slit targets (with source IDs of 900000000 plus their row in your catalogue, and your ID as the alias) and processed like other matched sources. The jwst pipeline only allows one target per fixed slit, so a second source in the same slit is reduced in another level 2 pass, as for shared slitlets. Fixed slit spectra are listed in ``<catalogue>_nirspec_observations.fits`` with the slit in the ``fixed_slit_name`` column; its boolean ``fixed_slit`` and ``msa`` columns say whether each spectrum comes from a fixed slit or from MSA shutters.

Fixed slit mode observations (e.g. program 2285) are also searched by default (``fixed_slit_mode=True``), whatever the ``match_method``. Their exposure list comes from a MAST query cached in ``NIRSpec_fixed_slit_exposures.fits``. Only the slits read out by each exposure's subarray are searched. The slits are placed on the sky using the planned target position in the primary slit, as the jwst pipeline does, the planned target offsets of the nods, and the slit rotation fitted to the slit outlines in MAST. The planned target position is good to ~20 mas after a target acquisition, otherwise the header pointing is good to a few tenths of an arcsec. Single-pointing visits where the slit rotation can't be determined unambiguously (~7% of fixed slit exposures) are skipped. Matches are listed in ``<catalogue>_nirspec_observations.fits`` as for fixed slit matches in MSA exposures, and give one 2D spectrum per slit and visit, named e.g. ``2285_target_G235M_jw02285002001_s2d.fits``.


Skipping empty detectors
------------------------

Once the MSA files are cut down to your matched sources, the spectra often only fall on one of the two detectors (e.g. prism spectra of sources away from the edge of the MSA all land on NRS1). By default (``skip_empty_detectors=True``) piratical predicts which detectors each MSA exposure's spectra fall on, using the jwst pipeline's own models of the spectrograph from the CRDS reference files (with a 20 pixel margin, as the grating wheel position measured in each exposure isn't known before it's downloaded), and doesn't download or reduce the others, which the jwst pipeline would skip anyway. Both detectors are used where this can't be predicted (e.g. the reference files can't be found) and for fixed slit mode exposures.


1D extraction
-------------

1D spectra are extracted around the expected position of each source in its 2D spectrum, predicted from the MSA files rather than found from the data, so faint sources aren't confused with noise or brighter neighbours. Sources from the MSA catalogue are placed at their planned position in the shutter (or, if the slitlet's spectrum is for another source, at their MSA catalogue position relative to that source's planned position), sources found on open shutters (or in the fixed slits) at their input catalogue position, where they're placed in the MSA file. On bright sources this is within one pixel of the trace 95% of the time. As sources aren't always where the MSA file planned them (e.g. clumpy galaxies whose catalogue centroid isn't on the brightest part), a significant trace (collapsed signal to noise of at least ``y_search_snr``, default 10) within ``y_search`` pixels (default 3) of the prediction is used as the starting position instead, and the extraction profile fit can then move the centroid by up to ``y_tolerance`` pixels (default 1).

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