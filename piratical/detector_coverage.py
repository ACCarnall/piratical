""" Predicts which NIRSpec detectors the spectra of the slits in an MSA
configuration fall on, so exposures of detectors with no slits on them
needn't be downloaded. Uses the jwst pipeline's own models of the
spectrograph (the same ones assign_wcs uses to drop slits which don't
fall on a detector), without the grating wheel tilt measured in each
exposure, which moves spectra by a few pixels, so a margin is allowed
around the detectors. """

import logging

import numpy as np
from astropy.modeling.models import Identity, Mapping
from astropy.io import fits

DETECTORS = ("NRS1", "NRS2")

# Reference files needed to project slits onto the detectors
REFTYPES = ["disperser", "wavelengthrange", "msa", "collimator", "fpa",
            "camera"]

_reference_files = {}


def _model(grating, filt, detector, program="1"):
    """ A minimal NRS_MSASPEC data model with the metadata needed to
    select the reference files and build the slit to detector
    transform. """

    from stdatamodels.jwst.datamodels import ImageModel

    model = ImageModel()
    model.meta.instrument.name = "NIRSPEC"
    model.meta.instrument.detector = detector
    model.meta.instrument.grating = grating
    model.meta.instrument.filter = filt
    model.meta.exposure.type = "NRS_MSASPEC"
    model.meta.observation.program_number = str(program).zfill(5)
    # The WCS reference files have one USEAFTER date covering the mission
    model.meta.observation.date = "2024-01-01"
    model.meta.observation.time = "00:00:00"
    model.meta.subarray.name = "FULL"
    model.meta.subarray.xstart = 1
    model.meta.subarray.ystart = 1
    model.meta.subarray.xsize = 2048
    model.meta.subarray.ysize = 2048
    return model


def reference_files(grating, filt):
    """ The reference files for projecting slits onto the detectors with a
    grating and filter, from CRDS (cached). """

    key = (grating, filt)
    if key not in _reference_files:
        from jwst.assign_wcs import AssignWcsStep

        step = AssignWcsStep()
        with _model(grating, filt, "NRS1") as model:
            _reference_files[key] = {
                r: step.get_reference_file(model, r) for r in REFTYPES}

    return _reference_files[key]


def _slit_to_detector(grating, filt, detector, refs, slits):
    """ The transform from (slit_id, x_slit, y_slit, wavelength) to
    detector pixels for a list of slits, and the wavelength range, as
    made in jwst.assign_wcs.nirspec.validate_open_slits, without the
    grating wheel tilt correction. """

    from jwst.assign_wcs import nirspec
    from stdatamodels.jwst.datamodels import DisperserModel

    model = _model(grating, filt, detector)
    disperser = DisperserModel(refs["disperser"])
    disperser = nirspec.correct_tilt(disperser, None, None)

    order, wrange = nirspec.get_spectral_order_wrange(
        model, refs["wavelengthrange"])
    model.meta.wcsinfo.waverange_start = wrange[0]
    model.meta.wcsinfo.waverange_end = wrange[1]
    model.meta.wcsinfo.spectral_order = order
    # The prism's dispersion depends on the grating wheel temperature
    model.meta.instrument.gwa_tilt = disperser["tref"]

    agreq = nirspec.angle_from_disperser(disperser, model)
    det2dms = nirspec.dms_to_sca(model).inverse[:-1]
    det2gwa = nirspec.detector_to_gwa(refs, detector, disperser)
    gwa2det = det2gwa[:-2].inverse
    collimator2gwa = nirspec.collimator_to_gwa(refs, disperser)

    col2det = (Mapping((0, 1, 3, 2))
               | collimator2gwa & Identity(2)
               | Mapping((3, 0, 1, 2, 4))
               | agreq & Identity(1)
               | gwa2det & Identity(1)
               | det2dms & Identity(1))

    slit2msa = nirspec.slit_to_msa(slits, refs["msa"])[0]
    model.close()
    return slit2msa & Identity(1) | col2det, wrange


def slits_on_detector(grating, filt, detector, slits, refs, margin=20,
                      n_wav=200):
    """ Names of the slits (jwst Slit objects) whose spectra fall within
    margin pixels of a detector. """

    transform, wrange = _slit_to_detector(grating, filt, detector, refs,
                                          slits)
    lam = np.linspace(wrange[0], wrange[1], n_wav)
    zeros = np.zeros(n_wav)

    on = []
    for slit in slits:
        x, y = [], []
        for y_slit in [slit.ymin, slit.ymax]:
            xs, ys, _ = transform(slit.slit_id, zeros,
                                  np.full(n_wav, y_slit), lam)
            x.append(xs)
            y.append(ys)

        # 1-based detector pixels
        x, y = np.concatenate(x), np.concatenate(y)
        ok = (np.isfinite(x) & np.isfinite(y)
              & (x > 0.5 - margin) & (x < 2048.5 + margin)
              & (y > 0.5 - margin) & (y < 2048.5 + margin))
        if np.any(ok):
            on.append(slit.name)

    return on


def msa_open_slits(msa_file, msa_metadata_id, program, refs):
    """ The open slits (jwst Slit objects) in any dither of an MSA
    configuration, as jwst makes them. """

    from jwst.assign_wcs import nirspec

    with fits.open(msa_file) as msa:
        shut = msa["SHUTTER_INFO"].data
        rows = shut["msa_metadata_id"] == msa_metadata_id
        dithers = np.unique(shut["dither_point_index"][rows])

    scales = nirspec.get_msa_slit_scales(refs["msa"])
    slits = {}
    for dither in dithers:
        for slit in nirspec.get_open_msa_slits(
                str(int(program)), msa_file, int(msa_metadata_id),
                int(dither), slit_scales=scales):
            slits.setdefault(slit.name, slit)

    return list(slits.values())


def predict_detectors(msa_files, msa_metadata_id, grating, filt, program,
                      margin=20):
    """ The detectors with spectra on them for an MSA configuration
    observed with a grating and filter, given its (cut down) MSA files
    (several for configurations reduced in extra level 2 passes).
    Returns None if this can't be worked out (e.g. the reference files
    aren't available), in which case both detectors should be used. """

    log = logging.getLogger("jwst")
    level = log.level
    log.setLevel(logging.ERROR)
    stpipe_log = logging.getLogger("stpipe")
    stpipe_level = stpipe_log.level
    stpipe_log.setLevel(logging.ERROR)

    try:
        refs = reference_files(grating, filt)
        slits = {}
        for msa_file in msa_files:
            for slit in msa_open_slits(msa_file, msa_metadata_id, program,
                                       refs):
                slits.setdefault(slit.name, slit)

        if not slits:
            return set()

        detectors = set()
        for detector in DETECTORS:
            if slits_on_detector(grating, filt, detector,
                                 list(slits.values()), refs, margin):
                detectors.add(detector)

        return detectors

    except Exception as err:
        print(f"Piratical: couldn't predict which detectors {grating}/{filt}"
              f" spectra from {msa_files[0]} fall on, so both will be used "
              f"({type(err).__name__}: {err})")
        return None

    finally:
        log.setLevel(level)
        stpipe_log.setLevel(stpipe_level)
