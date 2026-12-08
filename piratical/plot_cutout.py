import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
import astropy.units as u

from .msa_geometry import (OPEN_FRACTION_ROW, OPEN_FRACTION_COL,
                           _open_shutter_table, fit_exposure_transforms,
                           load_default_shape_model, shutter_to_sky)

COLORS = ["cyan", "magenta", "yellow", "lime", "orange", "red", "blue",
          "purple", "green", "pink", "brown"]

# Corners of the open area of a shutter, as offsets from its centre in
# shutter rows and columns (closed loop for plotting)
_ROW_OFFSETS = OPEN_FRACTION_ROW/2*np.array([-1, 1, 1, -1, -1])
_COL_OFFSETS = OPEN_FRACTION_COL/2*np.array([-1, -1, 1, 1, -1])


def _exposure_transform(msa_path, msa_metadata_id, dithers, transforms,
                        fitted, model):
    """ Sky transform of the first dither position of an MSA configuration
    with a good transform, from the transforms table if it has one, or
    otherwise fitted to the MSA file's planned source positions. """
    msa_file = os.path.basename(msa_path)

    for table in (transforms, None):
        if table is None:
            if msa_path not in fitted:
                fitted[msa_path] = fit_exposure_transforms([msa_path], model)
            table = fitted[msa_path]

        if len(table) == 0:
            continue

        ok = table[(table["msa_file"] == msa_file)
                   & (table["msa_metadata_id"] == msa_metadata_id)
                   & table["dither_point_index"].isin(dithers)
                   & table["fit_ok"].astype(bool)]

        if len(ok):
            return ok.sort_values("dither_point_index").iloc[0]

    return None


def plot_cutout(ID, cat, mos_file, msa_paths, msa_metadata_ids, size=2.,
                transforms=None, model=None):
    """ Plot an image cutout around a source with the open areas of the
    MSA shutters it was observed through overlaid.

    Shutters are drawn for the first dither position of each MSA
    configuration, using the exposure's sky transform from transforms (the
    output of get_nirspec_msa_transforms or fit_exposure_transforms) if it
    has one, otherwise fitting one to the MSA file. Configurations without
    a good transform are left out. Saves cutouts/cutout_<ID>.pdf.
    """

    if model is None:
        model = load_default_shape_model()

    mask = np.asarray(cat["ID"] == ID)
    ra, dec = (float(np.asarray(cat["RA"])[mask][0]),
               float(np.asarray(cat["DEC"])[mask][0]))
    coord = SkyCoord(ra*u.degree, dec*u.degree)

    with fits.open(mos_file) as mos:
        ext = 1 if mos[0].data is None else 0
        cut = Cutout2D(mos[ext].data, coord, size*u.arcsec,
                       wcs=WCS(mos[ext].header), copy=True)
        wcs = cut.wcs

    fig = plt.figure(figsize=(2, 2))
    ax = plt.subplot()

    ax.imshow(cut.data, cmap="binary_r", origin="lower",
              norm=Normalize(vmin=np.nanpercentile(cut.data, 5),
                             vmax=np.nanpercentile(cut.data, 98)), zorder=1)

    # Shutters with any part of their open area in the cutout
    max_sep = size/np.sqrt(2) + 0.5

    configs = list(dict.fromkeys(zip(msa_paths, msa_metadata_ids)))
    fitted = {}

    for i, (msa_path, msa_metadata_id) in enumerate(configs):
        shutters = _open_shutter_table(msa_path)
        shutters = shutters[shutters["msa_metadata_id"] == msa_metadata_id]

        t = _exposure_transform(msa_path, msa_metadata_id,
                                shutters["dither_point_index"].unique(),
                                transforms, fitted, model)
        if t is None:
            print(f"Piratical: no sky transform for {msa_path} "
                  f"msa_metadata_id {msa_metadata_id}, so its shutters "
                  f"aren't shown on the cutout of object {ID}.")
            continue

        sh = shutters[shutters["dither_point_index"]
                      == t["dither_point_index"]]

        q = sh["shutter_quadrant"].values
        row = sh["shutter_row"].values.astype(float)
        col = sh["shutter_column"].values.astype(float)

        sra, sdec = shutter_to_sky(q, row, col, t, model)
        near = (SkyCoord(sra*u.degree, sdec*u.degree)
                .separation(coord).arcsec < max_sep)

        label = f"{os.path.basename(msa_path)}_{msa_metadata_id}"
        for k in np.flatnonzero(near):
            cra, cdec = shutter_to_sky(np.full(5, q[k]),
                                       row[k] + _ROW_OFFSETS,
                                       col[k] + _COL_OFFSETS, t, model)
            x, y = wcs.world_to_pixel(SkyCoord(cra*u.degree, cdec*u.degree))
            ax.plot(x, y, lw=0.75, zorder=15, color=COLORS[i % len(COLORS)],
                    label=label)
            label = None

    # Keep the axes on the cutout when shutters extend past its edges
    ax.set_xlim(-0.5, cut.data.shape[1] - 0.5)
    ax.set_ylim(-0.5, cut.data.shape[0] - 0.5)

    ax.legend(bbox_to_anchor=(1.05, 1), fontsize=12, frameon=False)

    plt.savefig(f"cutouts/cutout_{ID}.pdf", bbox_inches="tight")
    plt.close(fig)
