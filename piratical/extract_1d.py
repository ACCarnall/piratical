import os
import numpy as np
import warnings

from scipy.optimize import minimize
from jwst import datamodels


def get_wavs(reduced):
    reducedsci = reduced.data
    wcsobj = reduced.meta.wcs
    y, x = np.mgrid[:reducedsci.shape[0], : reducedsci.shape[1]]
    det2sky = wcsobj.get_transform('detector', 'world')
    reducedra, reduceddec, reducedwave = det2sky(x, y)
    return reducedwave[0, :]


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


def extract_1d(s2d_file, y_centroid=None, y_tolerance=2, y_max_width=2,
               rolling_width_pix=51, out_dir="x1d_files"):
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
        initial guess.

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
        y_start = y_centroid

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
