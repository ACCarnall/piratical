import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from jwst import datamodels
from scipy.stats import median_abs_deviation

from .extract_1d import get_wavs


def plot_spectrum(s2d_file, spec1d, result, profile, out_dir="plots"):

    with datamodels.open(s2d_file) as reduced:
        wavs = get_wavs(reduced)*10000
        photmjsr = reduced.meta.photometry.conversion_megajanskys
        data = reduced.data.copy()
        err = reduced.err.copy()


    # Units are inconsistent between output files, fix to cgs
    spec2d = data*10**-17*2.9979*10**18/wavs**2/photmjsr
    spec2d_err = err*10**-17*2.9979*10**18/wavs**2/photmjsr
    spec2d_err[spec2d_err == 0] = np.nan

    x = np.arange(spec2d.shape[0])

    fig = plt.figure(figsize=(12, 5))
    gs = mpl.gridspec.GridSpec(3, 7, hspace=0.1, wspace=0.1)

    # profile plot in bottom right

    profile = np.nan_to_num(profile)
    ax_profile = plt.subplot(gs[-1, 6])
    ax_profile.stairs(profile, edges=[0.5]+list(x+0.5), color='k',
                      orientation='horizontal')
    ax_profile.axhline(result["x"][1], color="blue", lw=0.5, ls="--",
                       label="actual extraction centroid")
    # Extraction profile width (+/- 1 sigma of the fitted Gaussian)
    y_sigma = result["x"][1] + np.array([-1, 1])*result["x"][2]
    for y in y_sigma:
        ax_profile.axhline(y, color="blue", lw=0.5, ls=":")
    ax_profile.set_yticklabels([])

    # Plot 1D spectrum

    ax = plt.subplot(gs[:-1, :6])
    ax.plot(spec1d[:, 0], spec1d[:, 1]*10**19,
            color="dodgerblue")
    ax.axhline(0, color='gray', ls='--', zorder=-1)
    ax.fill_between(spec1d[:, 0], 0, spec1d[:, 2]*10**19,
                    color='lightgray', zorder=-2)

    ax.set_ylabel("$f_\\lambda\\ /\\ \\mathrm{10^{-19}"
                  + "\\ erg\\ s^{-1}\\ cm^{-2}\\ \\AA^{-1}}$")

    ax.set_xlim(spec1d[0, 0]-(spec1d[-1, 0]-spec1d[0, 0])*0.02,
                spec1d[-1, 0]+(spec1d[-1, 0]-spec1d[0, 0])*0.02)

    mask = ((spec1d[:, 1] < np.nanmedian(spec1d[:, 1])
             + 1.426*5*median_abs_deviation(spec1d[:, 1],
                                            nan_policy="omit"))
            & (spec1d[:, 1] > np.nanmedian(spec1d[:, 1])
               - 1.426*5*median_abs_deviation(spec1d[:, 1],
                                              nan_policy="omit")))

    ymax = 1.2*10**19*np.nanmax(spec1d[mask, 1])

    ax.set_ylim(-0.1*ymax, ymax)
    ax.set_title(s2d_file.split('/')[-1])
    ax.set_xticklabels([])

    # 2D plot panel
    ax2 = plt.subplot(gs[-1, :6])
    vmin = -1.426*median_abs_deviation(spec2d.flatten(),
                                       nan_policy="omit")
    vmax = 1.426*3*median_abs_deviation(spec2d.flatten(),
                                        nan_policy="omit")
    ax2.pcolor(np.tile(wavs, (spec2d.shape[0], 1)),
               np.tile(np.arange(spec2d.shape[0]),
               (spec2d.shape[1], 1)).T, spec2d,
               vmin=vmin, vmax=vmax, cmap='hot')

    ax2.set_xlabel("Wavelength / \\AA")
    ax2.set_xlim(ax.get_xlim())

    ax2.axhline(result["x"][1], color="blue", lw=0.5, ls="--",
                label="actual extraction centroid")
    for y in y_sigma:
        ax2.axhline(y, color="blue", lw=0.5, ls=":")

    ax2.set_facecolor('lightgray')
    ax_profile.set_ylim(ax2.get_ylim())

    os.makedirs(out_dir, exist_ok=True)
    out_name = os.path.basename(s2d_file).replace("_s2d.fits", ".pdf")
    plt.savefig(os.path.join(out_dir, out_name), bbox_inches="tight")
    plt.close(fig)
