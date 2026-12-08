import os
import json
import numpy as np
import warnings

from scipy.optimize import minimize
from astropy.io import fits
from jwst import datamodels

from . import cache


def get_wavs(reduced):
    reducedsci = reduced.data
    wcsobj = reduced.meta.wcs
    y, x = np.mgrid[:reducedsci.shape[0], : reducedsci.shape[1]]
    det2sky = wcsobj.get_transform('detector', 'world')
    reducedra, reduceddec, reducedwave = det2sky(x, y)
    return reducedwave[0, :]


def _s2d_middle_wavelength(wcsobj, shape):
    ny, nx = shape
    _, _, wavs = wcsobj(np.arange(nx), np.full(nx, (ny - 1)/2.))
    return np.nanmedian(wavs)


def predict_fixed_slit_mode_y(s2d_file, ra, dec, transforms):
    """ Predicted spatial pixel position of a sky position in a fixed slit
    mode s2d file, at the median wavelength, from its WCS, after shifting
    the position to the frame of the header pointing (see
    fixed_slits.header_frame_position) with the transform of an exposure
    of the same visit (transforms from fixed_slits.
    fixed_slit_mode_transforms). Returns NaN if this isn't possible. """

    from .fixed_slits import header_frame_position

    with datamodels.open(s2d_file) as s2d:
        ny, nx = s2d.data.shape
        visit = "jw{}{}{}".format(s2d.meta.observation.program_number,
                                  s2d.meta.observation.observation_number,
                                  s2d.meta.observation.visit_number)
        tr = transforms[transforms["fileSetName"].str.startswith(visit)
                        & transforms["fit_ok"].astype(bool)]
        if len(tr) == 0:
            return np.nan
        ra, dec = header_frame_position(ra, dec, tr.iloc[0])
        try:
            wav = _s2d_middle_wavelength(s2d.meta.wcs, (ny, nx))
            _, y = s2d.meta.wcs.invert(ra, dec, wav)
        except Exception:
            return np.nan

    return float(y) if np.isfinite(y) and -0.5 < y < ny - 0.5 else np.nan


def _s2d_input_cal_files(s2d, cal_dir):
    """ Cal files that went into an s2d file, from its level 3 association
    file. """
    asn_name = s2d.meta.asn.table_name
    if not asn_name:
        return []
    asn_path = os.path.join(cal_dir, os.path.basename(asn_name))
    if not os.path.exists(asn_path):
        return []
    with open(asn_path) as f:
        asn = json.load(f)
    members = [m["expname"] for p in asn["products"] for m in p["members"]]
    return [os.path.join(cal_dir, os.path.basename(m)) for m in members
            if os.path.exists(os.path.join(cal_dir, os.path.basename(m)))]


# Slit positions read from cal file headers, by (path, modification
# time): each cal file goes into many s2d files
_CAL_SLIT_CACHE = {}


def _cal_slit_positions(cal_file):
    """ The MSA configuration, dither position and, for each source ID,
    the slitlet IDs and header WCS sky positions of the slitlet centres
    (the centroid of each slit's S_REGION footprint, which agrees with
    the WCS to ~0.2 mas) of the slits in a cal file, from its FITS
    headers (opening the data model, with every slit's WCS, is slow). """

    key = (os.path.abspath(cal_file), os.path.getmtime(cal_file))
    if key in _CAL_SLIT_CACHE:
        return _CAL_SLIT_CACHE[key]

    with fits.open(cal_file) as h:
        prim = h[0].header
        metid = prim.get("MSAMETID")
        out = {"msa_file": os.path.basename(str(prim.get("MSAMETFL", ""))),
               "msa_metadata_id": None if metid is None else int(metid),
               "dither": prim.get("PATT_NUM"),
               "slits": {}}
        for ext in h:
            hdr = ext.header
            if ext.name != "SCI" or "S_REGION" not in hdr:
                continue
            try:
                poly = np.array(hdr["S_REGION"].split()[2:], float)
                ra, dec = poly.reshape(-1, 2).mean(axis=0)
                slit_id = int(hdr["SLITID"])
                source_id = int(hdr["SOURCEID"])
            except (KeyError, ValueError, TypeError):
                continue
            out["slits"].setdefault(source_id, []).append(
                (slit_id, float(ra), float(dec)))

    _CAL_SLIT_CACHE[key] = out
    return out


_MSA_SLITLET_CACHE = {}


def _msa_slitlet_centres(msa_path, metid):
    """ (quadrant, row, centre column) of each slitlet of an MSA
    configuration, by slitlet_id: the centre of the slitlet's open
    shutters, as covered by its slit (see
    jwst.assign_wcs.nirspec.get_open_msa_slits). The open shutters are the
    same in every dither (some programs give a slitlet a different ID in
    each dither). """

    key = (os.path.abspath(msa_path), metid)
    if key not in _MSA_SLITLET_CACHE:
        shut = fits.getdata(msa_path, "SHUTTER_INFO")
        shut = shut[(shut["msa_metadata_id"] == metid)
                    & (shut["shutter_quadrant"] >= 1)
                    & (shut["shutter_quadrant"] <= 4)]
        centres = {}
        for slit_id in np.unique(shut["slitlet_id"]):
            rows = shut[shut["slitlet_id"] == slit_id]
            rows = rows[rows["dither_point_index"]
                        == rows["dither_point_index"][0]]
            cols = rows["shutter_column"]
            centres[int(slit_id)] = (
                int(rows["shutter_quadrant"][0]), float(rows["shutter_row"][0]),
                0.5*(float(cols.min()) + float(cols.max())))
        _MSA_SLITLET_CACHE[key] = centres
    return _MSA_SLITLET_CACHE[key]


def header_pointing_offsets(s2d, cal_dir="cal_files", msa_dir=None,
                            transforms=None, max_offset_arcsec=1.,
                            return_dither_mismatch=False):
    """ Header pointing errors (dra*cos(dec), ddec in degrees) of the
    exposures that went into an s2d file, measured by comparing where each
    exposure's WCS puts the slitlet with where the MSA astrometry (see
    msa_geometry.fit_exposure_transforms) says it was. The dither position
    is identified from the pointing rather than the header, as the two
    don't always agree.

    transforms : optional cache dict from MSA file name to the output of
    fit_exposure_transforms, filled in as needed.

    If return_dither_mismatch is True, also returns whether any exposure's
    pointing matches a different dither position from the one in its
    header, in which case the pipeline's planned source positions for it
    (source_xpos/ypos) come from the wrong dither. """

    if msa_dir is None:
        msa_dir = cache.msa_dir()

    from .msa_geometry import (fit_exposure_transforms, shutter_to_sky,
                               load_default_shape_model)

    if transforms is None:
        transforms = {}
    model = load_default_shape_model()

    offsets, mismatch = [], False
    for cal_file in _s2d_input_cal_files(s2d, cal_dir):
        cal = _cal_slit_positions(cal_file)
        slits = cal["slits"].get(s2d.source_id, [])
        msa_file, metid = cal["msa_file"], cal["msa_metadata_id"]
        dither = cal["dither"]
        if not slits or metid is None:
            continue

        path = os.path.join(msa_dir, msa_file)
        if msa_file not in transforms:
            transforms[msa_file] = (fit_exposure_transforms([path])
                                    if os.path.exists(path) else None)
        tr = transforms[msa_file]
        if tr is None or len(tr) == 0:
            continue
        tr = tr[(tr["msa_metadata_id"] == metid)
                & tr["fit_ok"].astype(bool)]
        if len(tr) == 0:
            continue
        centres = _msa_slitlet_centres(path, metid)

        for slit_id, ra_h, dec_h in slits:
            # MSA astrometry for the same slitlet centre, in each dither
            c = centres.get(slit_id)
            if c is None:
                continue
            best = None
            for _, t in tr.iterrows():
                ra_t, dec_t = shutter_to_sky(
                    np.array([c[0]]), np.array([c[1]]), np.array([c[2]]),
                    t, model)
                dra = (ra_h - ra_t[0])*np.cos(np.radians(dec_h))
                ddec = dec_h - dec_t[0]
                sep = np.hypot(dra, ddec)*3600.
                if best is None or sep < best[0]:
                    best = (sep, dra, ddec, t["dither_point_index"])

            if best is not None and best[0] < max_offset_arcsec:
                offsets.append(best[1:3])
                if dither is not None and best[3] != dither:
                    mismatch = True

    if return_dither_mismatch:
        return offsets, mismatch
    return offsets


def _slit_frame_y(s2d, wav):
    """ Spatial pixel of the slit's planned source position (from the MSA
    file) in an s2d file, as the jwst pipeline computes it. """
    slit2det = s2d.meta.wcs.get_transform("slit_frame", "detector")
    _, y = slit2det(s2d.source_xpos, s2d.source_ypos, wav)
    return float(y)


def _sky_y(s2d, ra, dec, wav):
    _, y = s2d.meta.wcs.backward_transform(ra, dec, wav)
    return float(y)


def predict_y_centroid(s2d_file, ra=None, dec=None, cal_dir="cal_files",
                       msa_dir=None, transforms=None):
    """ Predicted spatial pixel position of a source in an s2d file, at the
    median wavelength, from the MSA files rather than the data, so it
    works for sources too faint to see.

    With no ra/dec, predicts the position of the slit's own source from
    its planned position in the shutter (as given in the MSA file),
    mapped through the slit frame of the s2d WCS. This is good to ~0.2
    pixels where the source is where the MSA file says.

    With ra/dec (e.g. a source found on the slit by matching to open
    shutters, or the MSA catalogue position of a matched source which
    isn't the slit's own source), predicts the position of that sky
    position: the slit's planned source position, plus the offset between
    the two sky positions in the s2d WCS, in which header pointing errors
    cancel. For
    background-only slitlets there's no planned source, so the sky
    position is mapped directly, after correcting for the header pointing
    error measured from the MSA astrometry (see header_pointing_offsets).

    The pointing route is also used if the input exposures' pointing
    shows the pipeline used the wrong dither position for the planned
    source positions (header dither numbers don't always match the MSA
    file). That check, and the pointing correction, need the input cal
    files (from the level 3 association in cal_dir) and MSA files.

    Returns NaN if the position can't be computed or falls outside the 2D
    spectrum. """

    if msa_dir is None:
        msa_dir = cache.msa_dir()

    with datamodels.open(s2d_file) as s2d:
        ny, nx = s2d.data.shape
        try:
            wav = _s2d_middle_wavelength(s2d.meta.wcs, (ny, nx))
        except Exception:
            return np.nan

        try:
            offsets, mismatch = header_pointing_offsets(
                s2d, cal_dir=cal_dir, msa_dir=msa_dir, transforms=transforms,
                return_dither_mismatch=True)
        except Exception:
            offsets, mismatch = [], False

        src_ra, src_dec = s2d.source_ra, s2d.source_dec
        has_target = (s2d.source_id is not None and s2d.source_id > 0
                      and bool(src_ra or src_dec)
                      and "BKG" not in str(s2d.source_name))

        y_slit = np.nan
        if has_target and not mismatch:
            try:
                y_slit = _slit_frame_y(s2d, wav)
            except Exception:
                pass

        if ra is None or dec is None:
            ra, dec = src_ra, src_dec
            if not has_target:
                return np.nan

        y = np.nan
        try:
            if np.isfinite(y_slit):
                y = y_slit + (_sky_y(s2d, ra, dec, wav)
                              - _sky_y(s2d, src_ra, src_dec, wav))
            else:
                ra_h, dec_h = float(ra), float(dec)
                if offsets:
                    dra, ddec = np.median(np.array(offsets), axis=0)
                    ra_h += dra/np.cos(np.radians(dec_h))
                    dec_h += ddec
                y = _sky_y(s2d, ra_h, dec_h, wav)
        except Exception:
            return np.nan

    if not np.isfinite(y) or y < 0 or y > ny - 1:
        return np.nan

    return y


def model(param, x_vals):
    return param[0]*np.exp(-0.5*(x_vals-param[1])**2/param[2]**2)


def chisq(param, x_vals, y_vals):
    mod = model(param, x_vals)
    return np.nansum((mod - y_vals)**2)


def rolling_extraction(wavs, spec2d, spec2d_err, full_result, half_width_pix,
                       weights_collapsed):

    # the range in spec2d we want to keep, all other weights set to 0
    # (clamped to the array so negative indices don't wrap around)
    n_rows = spec2d.shape[0]
    clip = [int(np.round(full_result['x'][1]
                         - 3*full_result['x'][2])),
            int(np.round(full_result['x'][1]
                         + 3*full_result['x'][2]))]
    clip = [min(max(clip[0], 0), n_rows - 1),
            min(max(clip[1], 0), n_rows - 1)]

    weights = np.zeros(spec2d.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for i in range(spec2d.shape[1]):
            left = np.max([i-half_width_pix, 0])
            right = np.min([spec2d.shape[1], i+half_width_pix+1])
            if np.isnan(spec2d[:, left:right]).all():
                weights[:, i] = 0
            else:
                # check if the snr is too low for this slice
                snr = np.nansum(spec2d[clip[0]:clip[1]+1, i])
                err_slice = spec2d_err[clip[0]:clip[1]+1, i]**2
                snr /= np.sqrt(np.nansum(err_slice))

                if snr < 5 or np.isnan(snr):
                    # set weights with the collapsed weights
                    weights[:, i] = weights_collapsed
                else:
                    profile = 10**20*np.nanmedian(spec2d[:, left:right],
                                                  axis=1)
                    profile[profile < 0] = 0.
                    profile[np.isnan(profile)] = 0.
                    # remove outside source range
                    profile[:clip[0]] = 0.
                    profile[clip[1]+1:] = 0.
                    if np.sum(profile) == 0:
                        weights[:, i] = weights_collapsed
                    else:
                        profile /= np.sum(profile)
                        weights[:, i] = profile

    # Do optimal extraction
    extr = np.nansum(weights*spec2d/spec2d_err**2, axis=0)
    extr /= np.nansum(weights**2/spec2d_err**2, axis=0)
    extr_err = np.sqrt(1./np.nansum(weights**2/spec2d_err**2, axis=0))

    spec1d = np.c_[wavs, extr, extr_err]

    return spec1d


def find_trace(spec2d, spec2d_err, y_guess, y_search=3, min_snr=10):
    """ Centroid of the most significant trace within y_search pixels of
    y_guess, or y_guess if there's no trace with a wavelength-collapsed
    signal to noise of at least min_snr there. """

    if not y_search > 0:
        return y_guess

    with np.errstate(divide="ignore", invalid="ignore"):
        ivar = 1/spec2d_err**2
        ivar[~np.isfinite(ivar) | ~np.isfinite(spec2d)] = 0.
        num = np.nansum(np.where(ivar > 0, spec2d, 0.)*ivar, axis=1)
        den = np.sum(ivar, axis=1)
        snr = num/np.sqrt(den)
        prof = num/den

    ny = len(snr)
    lo = max(int(np.ceil(y_guess - y_search)), 0)
    hi = min(int(np.floor(y_guess + y_search)) + 1, ny)
    if hi <= lo or not np.isfinite(snr[lo:hi]).any():
        return y_guess

    k = lo + np.nanargmax(snr[lo:hi])
    if not snr[k] >= min_snr:
        return y_guess

    # Peak must be a local maximum, not the edge of a brighter trace
    # outside the search window
    if (k > 0 and snr[k - 1] > snr[k]) or (k < ny - 1 and snr[k + 1] > snr[k]):
        return y_guess

    sl = slice(max(k - 1, 0), min(k + 2, ny))
    w = np.clip(np.nan_to_num(prof[sl]), 0, None)
    if not w.sum() > 0:
        return float(k)
    return float(np.sum(w*np.arange(ny)[sl])/w.sum())


def extract_1d(s2d_file, y_centroid=None, y_tolerance=1, y_max_width=2,
               rolling_width_pix=51, out_dir="x1d_files", y_search=3,
               y_search_snr=10):
    """ Optimal extraction of a 1D spectrum from an s2d file.

    Parameters
    ----------
    s2d_file : str
        Path to the s2d file.

    y_centroid : float, optional
        Initial guess for the spatial centroid in pixels, defaults to the
        peak of the collapsed spatial profile.

    y_tolerance : float, optional
        Maximum distance in pixels the fitted centroid can move from the
        initial guess. Defaults to 1 pixel.

    y_search : float, optional
        If y_centroid is given, a significant trace (see y_search_snr)
        within this many pixels of it is taken as the initial guess
        instead, as bright sources aren't always where the MSA file
        planned them (e.g. clumpy morphologies). Set to 0 to disable.

    y_search_snr : float, optional
        Minimum signal to noise of the wavelength-collapsed spatial
        profile for a trace to be taken as the initial guess.

    y_max_width : float, optional
        Maximum Gaussian sigma of the extraction profile in pixels.

    rolling_width_pix : int, optional
        Width in pixels of the rolling window used to build the spatial
        profile at each wavelength.

    out_dir : str, optional
        Directory the 1D spectrum is saved to as a text file.
    """

    with datamodels.open(s2d_file) as reduced:
        photmjsr = reduced.meta.photometry.conversion_megajanskys
        wavs = get_wavs(reduced)*10000
        data = reduced.data.copy()
        err = reduced.err.copy()

    # Units are inconsistent between output files, fix to cgs
    spec2d = data*10**-17*2.9979*10**18/wavs**2/photmjsr
    spec2d_err = err*10**-17*2.9979*10**18/wavs**2/photmjsr

    # Weirdly in some cases all the errors are zero, not sure why
    if np.nansum(spec2d_err) == 0:
        warnings.warn(f"All errors are zero in {s2d_file}, setting them to "
                      "1, so the 1D errors for this spectrum are meaningless.")
        spec2d_err += 1.
    else:
        spec2d_err[spec2d_err == 0] = np.nan

    x = np.arange(spec2d.shape[0])

    # Fit the full profile to get centroids
    profile = 10**20*np.nanmedian(spec2d, axis=1)
    profile[profile < 0] = 0.

    # This is where you specify the y centroid for the 1D extraction
    if y_centroid is None:
        y_start = np.nanargmax(profile[5:-5]) + 5
    else:
        y_start = find_trace(spec2d, spec2d_err, y_centroid, y_search,
                             y_search_snr)

    """
    # Attempt to figure out y centroids from msa metafile
    msametfl = reduced.meta.instrument.msa_metadata_file
    msametid = reduced.meta.instrument.msa_metadata_id
    shut = Table.read("rate_files/" + msametfl, hdu=2).to_pandas()
    shut = shut.groupby(shut["dither_point_index"] == 1).get_group(True)
    shut = shut.groupby(shut["msa_metadata_id"] == msametid).get_group(True)
    print(shut["primary_source"].values)
    filebase = s2d_file.split("_")[2] + "_" + s2d_file.split("_")[3]
    mask = self.matched["fileSetName"].str.contains(filebase)
    mask2 = shut["source_id"] == self.matched["source_id"][mask].values[0]
    source_shut = shut.groupby(mask2).get_group(True)
    if len(source_shut) > 1:
        primary_mask = (source_shut["primary_source"] == "Y")
        source_shut = source_shut.groupby(primary_mask).get_group(True)

    obj_shut_col = source_shut["shutter_column"].values[0]
    shut_col_min = np.min(shut["shutter_column"].values)

    shutter_height_pix = (0.46+0.07)/0.1

    n_shut = (obj_shut_col - shut_col_min)

    if len(shut) < 3:
        n_shut += 3 - len(shut)

    #          + source_shut["estimated_source_in_shutter_y"].values[0]
    print(n_shut, source_shut["estimated_source_in_shutter_y"].values[0])
    y_start = (spec2d.shape[0] - 2 - (n_shut*shutter_height_pix + 0.7
                + source_shut["estimated_source_in_shutter_y"].values[0]*4.6)
    print("Initial guess for y centroid:", y_start)
    input()
    """

    # Fit the 1D extraction profile
    # Bounds on the centroid control how far it can stray from y_start
    y_bounds = (max(y_start - y_tolerance, 0),
                min(y_start + y_tolerance, spec2d.shape[0] - 1))

    result = minimize(chisq, [1., y_start, min(1., y_max_width)],
                      args=(x, profile),
                      bounds=[(None, None), y_bounds,
                              (1e-3, y_max_width)])

    y_mod = model(result["x"], x)
    weights_collapsed = y_mod/np.sum(y_mod)
    spec1d = rolling_extraction(wavs, spec2d, spec2d_err, result,
                                int((rolling_width_pix-1)/2),
                                weights_collapsed)
    spec1d_mask = np.invert(np.isnan(spec1d[:, 1]))
    spec1d = spec1d[spec1d_mask, :]

    """
    # Simplest 1D extraction from Adam's old code
    weights = np.expand_dims(y_mod/np.sum(y_mod), axis=1)
    extr = np.nansum(weights*spec2d/spec2d_err**2, axis=0)
    extr /= np.nansum(weights**2/spec2d_err**2, axis=0)
    extr_err = np.sqrt(1./np.nansum(weights**2/spec2d_err**2, axis=0))
    mask = (extr != 0.)
    spec1d = np.c_[wavs, extr, extr_err]
    spec1d = spec1d[mask, :]
    """
    os.makedirs(out_dir, exist_ok=True)
    out_name = os.path.basename(s2d_file).replace("s2d.fits", "x1d.txt")
    np.savetxt(os.path.join(out_dir, out_name), spec1d)

    return spec1d, result, profile
