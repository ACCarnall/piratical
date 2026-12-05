import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import Normalize

from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
import astropy.units as u

try:
    from msaexp.msa import MSAMetafile
    # pip install --no-deps msaexp grizli unik
except ImportError:
    MSAMetafile = None


def plot_cutout(ID, cat, mos_file, msa_paths, msa_metadata_ids, size=2.):
    if MSAMetafile is None:
        raise ImportError("make_cutouts=True requires msaexp, install with "
                          "pip install --no-deps msaexp grizli unik")

    mask = np.asarray(cat["ID"] == ID)
    cat = cat.to_pandas()[mask]

    fig = plt.figure(figsize=(2, 2))
    ax = plt.subplot()

    # Start making the plot
    coord = SkyCoord(cat["RA"].values[0]*u.degree,
                     cat["DEC"].values[0]*u.degree)

    with fits.open(mos_file) as mos:
        if mos[0].data is None:
            ext = 1
        else:
            ext = 0

        wcs = WCS(mos[ext].header)
        cut = Cutout2D(mos[ext].data, coord, size*u.arcsec, wcs=wcs,
                       copy=True)
        wcs = cut.wcs

    ax.imshow(cut.data, cmap="binary_r",
              norm=Normalize(vmin=np.percentile(cut.data, 5),
                             vmax=np.percentile(cut.data, 98)), zorder=1)

    colors = ["cyan", "magenta", "yellow", "lime", "orange", "red",
              "blue", "purple", "green", "pink", "brown"]

    for i in range(len(msa_paths)):
        msa_path = msa_paths[i]
        msametid = msa_metadata_ids[i]
        # Load up the MSA file and restrict to shutters open for this grating
        msam = MSAMetafile(msa_path)

        obj_shutters = msam.regions_from_metafile(dither_point_index=1,
                                                  as_string=False,
                                                  msa_metadata_id=msametid)
        n_slits = len(obj_shutters)

        # Pull the shutter edge location from the msa file with msaexp
        polygons = []
        leg = True

        for slit_index in range(n_slits):
            ra_ind = np.array([2, 4, 6, 8, 2])
            ra_slit = np.array([obj_shutters[slit_index].s_region.split()[ind]
                                for ind in ra_ind]).astype(float)

            dec_ind = ra_ind + 1
            dec_slit = np.array([obj_shutters[slit_index].s_region.split()[ind]
                                 for ind in dec_ind]).astype(float)

            ra_slit_pix = np.copy(ra_slit)
            dec_slit_pix = np.copy(dec_slit)

            if ((np.abs(np.mean(ra_slit) - cat["RA"].values[0]) < 1./3600)
                and (np.abs(np.mean(dec_slit)
                            - cat["DEC"].values[0]) < 1./3600)):

                for e in range(5):
                    coord = wcs.world_to_pixel(SkyCoord(ra_slit[e]*u.degree,
                                                        dec_slit[e]*u.degree))
                    ra_slit_pix[e], dec_slit_pix[e] = coord
                if leg:
                    label = (msa_path.split("/")[-1] + "_"
                             + str(msametid))
                    leg = False
                else:
                    label = None
                ax.plot(ra_slit_pix, dec_slit_pix, lw=0.75, zorder=15,
                        color=colors[i % len(colors)], label=label)

            polygons.append(mpl.patches.Polygon(np.c_[ra_slit_pix,
                                                      dec_slit_pix]))

    ax.legend(bbox_to_anchor=(1.05, 1), fontsize=12, frameon=False)

    plt.savefig("cutouts/cutout_" + str(ID) + ".pdf", bbox_inches="tight")
    plt.close(fig)
