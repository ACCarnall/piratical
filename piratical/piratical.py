import numpy as np
import glob
import os
import pandas as pd
import warnings

from astropy.table import Table
from .plot_spectrum import plot_spectrum
from .extract_1d import (extract_1d, predict_y_centroid,
                         predict_fixed_slit_mode_y)
from . import cache
from .common import (MATCH_METHODS, SOURCE_ID_METHODS, SLIT_METHODS,
                     SHUTTER_SOURCE_ID_OFFSET, OBSERVATION_COLUMNS,
                     cal_slit_id, fs_mode_source_name, fixed_slit_mode_config,
                     S2D_SOURCES_FILE, DEFAULT_FILTERS, grating_label,
                     quiet_pipeline_logs, remove_files)
from .matching import MatchingMixin
from .msa_files import MSAFilesMixin
from .reduction import ReductionMixin
from .observations_table import ObservationsTableMixin


class piratical_pipeline(MatchingMixin, MSAFilesMixin, ReductionMixin,
                         ObservationsTableMixin):
    """
    Code to return reduced version of all NIRSpec MSA data for an input
    source catalogue.

    Parameters
    ----------
    catalogue : str or astropy Table or pandas DataFrame
        Catalogue of sources to search for NIRSpec MSA data on. Must have
        columns ID, RA, DEC at minimum. If a Table or DataFrame is passed the
        output table is saved as input_catalogue_nirspec_observations.fits.

    force_mast_update : bool, optional
        Re-query MAST and rebuild the cached tables of exposures, MSA
        sources and MSA astrometry from scratch (see cache_dir), rather
        than only adding what's new. MSA files already in the cache aren't
        downloaded again.

    skip_l1_pipeline : bool, optional
        Whether to skip the Level 1 pipeline processing and just download
        the rate files from MAST. Much faster and uses less disk space
        but the MAST rate files don't have the flicker noise correction
        applied. I'd recommend skipping L1 for a first look at the data,
        then re-running with the L1 pipeline to get science spectra.

    gratings : list or "all", optional
        Can be used to restrict which optical elements to pull data for.
        Defaults to all, but can be set to a list of gratings, e.g.,
        ["PRISM", "G140M"] - note the required use of capital letters.

    programs : list or "all", optional
        Can be used to restrict which JWST programs to pull data for.
        Defaults to all, but can be set to a list of program numbers, e.g.,
        ["3543", "4233"].

    match_method : str, optional
        How to decide which input sources were observed. "catalogue"
        matches input sources to the sources listed in the MSA files of
        each program within match_radius. "shutters" instead tests whether
        input sources fell on open shutters (and fixed slits, see
        fixed_slits) in each exposure, whether or not they were listed in
        the MSA file, so also finds sources observed serendipitously (e.g.
        in background shutters or next to the intended target). "both"
        (default) combines the two, preferring the catalogue match where a
        source is found by both methods. See
        piratical.msa_geometry for how shutter positions are computed.

    match_radius : float, optional
        Radius within which to match input catalogue sources to NIRSpec
        sources in arcseconds. Default value is 0.2 arcsec. Only used if
        match_method is "catalogue" or "both".

    shutter_margin : float, optional
        For match_method "shutters" or "both", how far (in arcsec) inside
        the open area of a shutter a source must be to count as observed.
        Defaults to 0: any position inside the best estimate of the open
        area matches. Positive values are stricter, negative values also
        accept sources just behind the shutter bars (e.g. -0.03 to allow
        for extended sources or catalogue offsets). Input catalogue
        astrometry should be on the same frame as the MSA design
        catalogues, offsets of ~0.05 arcsec are common between catalogues.

    shutter_error_margin : float, optional
        Number of position errors added to shutter_margin. Shutter
        positions are known to ~3 mas for exposures with listed sources to
        calibrate against, ~25 mas if another exposure in the same visit
        is calibrated and ~175 mas from header pointing alone. Defaults to
        0, which ignores this uncertainty. Positive values (e.g. 1) are
        stricter, mainly rejecting less certain matches in exposures
        without calibrators; negative values are more lenient. How many
        sources were matched with each kind of astrometry is printed when
        the pipeline is set up.

    fixed_slits : bool, optional
        For match_method "shutters" or "both", also look for input sources
        in the S200A1, S200A2, S400A1 and S200B1 fixed slits, which are
        open in every MSA exposure. Sources found there are added to the
        MSA file as fixed slit targets and processed like other matched
        sources. Uses shutter_margin and shutter_error_margin in the same
        way as for shutters. Defaults to True.

    fixed_slit_mode : bool, optional
        Also look for input sources in the fixed slits (S200A1, S200A2,
        S400A1 and S200B1, where read out) of fixed slit mode
        observations, which are found from the slit positions and
        processed like shutter matches. The slits are placed on the sky
        assuming the planned target is at its planned position in its
        slit, as the jwst pipeline does, which a target acquisition
        achieves to ~20 mas; otherwise the header pointing is good to a
        few tenths of an arcsec. Uses shutter_margin and
        shutter_error_margin as for shutters. Defaults to True.

    combine_observations : bool, optional
        Combine observations of the same sources in the same
        grating/filter into one 2D spectrum where possible, e.g. where a
        program split one pointing across several observations. The level
        3 pipeline combines exposures by source, so this is only done for
        observations from the same program with the same roll angle (to
        within 1 degree), where source IDs they share refer to the same
        objects and background slitlet numbers don't clash. Other
        observations are processed separately, as before. Defaults to
        True.

    skip_empty_detectors : bool, optional
        Only download and reduce the detectors (NRS1/NRS2) of each MSA
        exposure on which the spectra of its slits (in the cut down MSA
        files) fall, predicted with the jwst pipeline's models of the
        spectrograph (as the jwst pipeline would skip the others). Uses
        both detectors where this can't be predicted (e.g. the reference
        files aren't available) and for fixed slit mode exposures.
        Defaults to True.

    remove_contaminated_backgrounds : bool, optional
        The background of a source in an MSA slitlet is subtracted using
        its shutter in the other dithers (nods). A nod is potentially
        contaminated if another source is on that shutter, or within
        contaminated_background_clearance of the source's position along
        the slitlet, in it. Such sources are flagged (background_potentially_contaminated
        in the observations table) either way. If True, potentially
        contaminated nods are also left out of their background (in an
        extra level 2 pass), and dithers with no uncontaminated nods are
        left out of their spectrum. Defaults to False, using all nods.

    contaminated_background_clearance : float, optional
        Distance along the slitlet in shutter pitches (about 0.53 arcsec)
        within which another source makes a background nod potentially
        contaminated, e.g. just across the bar in the next shutter (see
        remove_contaminated_backgrounds). Set to 0 to only check the
        shutter. Defaults to 0.5.

    keep_bad_visits : bool, optional
        Visits which didn't execute correctly, i.e. whose visit status
        (VISITSTA header keyword) isn't SUCCESSFUL or which weren't taken
        while fine guiding (PCS_MODE isn't FINEGUIDE, e.g. after a failed
        guide star acquisition, so the slits may be off their targets),
        are left out of the observations table and aren't downloaded or
        reduced, unless this is True. They are then kept and flagged
        (bad_visit column of the observations table). Defaults to False.

    cache_dir : str, optional
        Folder for the MSA files and the tables of all NIRSpec exposures,
        MSA sources and MSA astrometry, which are shared between runs in
        different directories. Defaults to the PIRATICAL_CACHE environment
        variable if set, otherwise ~/.cache/piratical. When the cache was
        last updated from MAST is printed when the pipeline is set up.

    cache_update_days : float or None, optional
        Update the cache from MAST (only adding what's new) when it's older
        than this many days. If the update fails (e.g. with no internet
        connection) the cached tables are used. None never updates it
        unless force_mast_update is True, or the cached exposure tables
        were made by an older version of piratical without the columns
        this one needs. Defaults to 3.

    make_cutouts : bool, optional
        Option to make cutouts showing slit locations for each source.

    cutout_bg_path : str, optional
        Path to background image to use for cutouts if make_cutouts=True.
        Must be defined if make_cutouts=True. Should be a FITS mosaic
        with the image in the first (zero index) HDU extension.

    cutout_programs : list or "all", optional
        Option to restrict which programs to make cutouts for if
        make_cutouts=True. Defaults to all, but can be set to a list of
        program numbers, e.g., ["3543", "4233"].

    force_rerun_l1 : bool, optional
        Do not use any existing level 2a products (rate files), always
        re-run level 1 pipeline on all uncal files to make new rate files
        Defaults to False as the L1 pipeline takes forever.

    force_rerun_l2 : bool, optional
        Do not use any existing level 2b products (cal files), always
        re-run level 2 pipeline on all level 2 association files (i.e.
        rate files) to make new cal files. Defaults to True and False
        isn't yet connected up so won't do anything.

    force_rerun_l3 : bool, optional
        Do not use any existing level 3 products (s2d files), always
        re-run level 3 pipeline on all level 3 association files to make
        new s2d files. Defaults to True and False isn't yet connected up
        so won't do anything.
    """

    def __init__(self, catalogue, force_mast_update=False,
                 skip_l1_pipeline=False, gratings="all", programs="all",
                 match_radius=0.2, make_cutouts=False, cutout_bg_path=None,
                 cutout_programs="all", force_rerun_l1=False,
                 force_rerun_l2=True, force_rerun_l3=True,
                 match_method="both", shutter_margin=0.,
                 shutter_error_margin=0., combine_observations=True,
                 fixed_slits=True, fixed_slit_mode=True,
                 skip_empty_detectors=True,
                 remove_contaminated_backgrounds=False,
                 contaminated_background_clearance=0.5,
                 keep_bad_visits=False, cache_dir=None,
                 cache_update_days=3):

        if match_method not in MATCH_METHODS:
            raise ValueError(f"match_method must be one of {MATCH_METHODS}")

        self.match_method = match_method
        self.shutter_margin = shutter_margin
        self.shutter_error_margin = shutter_error_margin
        self.combine_observations = combine_observations
        self.fixed_slits = fixed_slits
        self.fixed_slit_mode = fixed_slit_mode
        self.skip_empty_detectors = skip_empty_detectors
        self.remove_contaminated_backgrounds = \
            remove_contaminated_backgrounds
        self.contaminated_background_clearance = \
            contaminated_background_clearance
        self.keep_bad_visits = keep_bad_visits
        self.skip_l1_pipeline = skip_l1_pipeline
        self.force_mast_update = force_mast_update
        self.gratings = gratings
        self.programs = programs
        self.match_radius = match_radius
        self.make_cutouts = make_cutouts
        self.cutout_bg_path = cutout_bg_path
        self.cutout_programs = cutout_programs
        self.force_rerun_l1 = force_rerun_l1
        self.force_rerun_l2 = force_rerun_l2
        self.force_rerun_l3 = force_rerun_l3

        if isinstance(catalogue, str):
            self.catalogue_name = catalogue
            self.catalogue = Table.read(catalogue)
        elif isinstance(catalogue, pd.DataFrame):
            self.catalogue_name = "input_catalogue.fits"
            self.catalogue = Table.from_pandas(catalogue)
        else:
            self.catalogue_name = "input_catalogue.fits"
            self.catalogue = Table(catalogue, copy=True)

        lowercase_cols = [c.lower() for c in self.catalogue.colnames]

        key_cols = ["id", "ra", "dec"]
        if not np.all([k in lowercase_cols for k in key_cols]):
            raise ValueError("Input catalogue must have ID, RA, DEC columns")

        # Change id col to ID for later matching, same for ra and dec
        for col in ["id", "ra", "dec"]:
            if (col in self.catalogue.colnames
                    and col.upper() not in self.catalogue.colnames):
                self.catalogue.rename_column(col, col.upper())

        folders = ["uncal_files", "rate_files", "cal_files",
                   "s2d_files", "x1d_files", "plots"]

        for folder in folders:
            os.makedirs(folder, exist_ok=True)

        self.cache_update_days = cache_update_days
        with cache.lock():
            self.load_archive_tables(cache_dir, force_mast_update,
                                     cache_update_days)

        self.get_input_catalogue_matches()
        self.remove_bad_visits()

        # Figure out what uncal/rate, msa and l2_asn files are needed
        mask = np.isin(self.all_exp["msa_file_met_id"].str.strip().values,
                       self.matched["msa_file_met_id"].str.strip().values)

        req_exp = self.all_exp[mask]

        self.uncal_files = []
        for fileset in req_exp["fileSetName"].str.strip().values:
            self.uncal_files.append(fileset + "_nrs1_uncal.fits")
            self.uncal_files.append(fileset + "_nrs2_uncal.fits")

        # Drop duplicates
        self.uncal_files = list(dict.fromkeys(self.uncal_files))
        self.req_msa_files = list(dict.fromkeys(
            m for m in req_exp["msametfl"].values if str(m).strip()))
        self.req_l2_asn_files = list(dict.fromkeys(req_exp["asntable"].values))

        self.cut_down_msa_files()

        # Which observations level 3 will combine, decided now (from the
        # cut down MSA files) so the observations table can list them
        self.observation_groups = {}
        if self.combine_observations:
            self.observation_groups = self.find_observation_groups(req_exp)

        self.write_observations_table()

        if self.skip_empty_detectors:
            self.drop_empty_detectors(req_exp)

    def post_pipeline_analysis(self):

        # load list of s2d products
        existing_s2d_files = glob.glob("s2d_files/*_s2d*.fits")

        if not hasattr(self, "l3_output_s2d_files"):
            print("\nPiratical: L3 pipeline not run, so redoing 1D extraction"
                  + " and plotting for all files in s2d_files directory.\n")
            s2d_file_list = existing_s2d_files

        else:
            s2d_file_list = list(set(self.l3_output_s2d_files)
                                 & set(existing_s2d_files))

        print("\nPiratical: extracting 1D spectra and making plots...\n")

        for s2d_file in sorted(s2d_file_list):
            with warnings.catch_warnings(), quiet_pipeline_logs():
                warnings.simplefilter("ignore")
                self.extract_1d(s2d_file, **self.extraction_guess(s2d_file))
                self.make_plot(s2d_file)

    def extraction_guess(self, s2d_file):
        """ Initial guess for the 1D extraction of an s2d file: the
        expected spatial position of the source, rather than the brightest
        row, which picks up noise or neighbours when the source is faint.

        Sources matched to the MSA catalogue use their MSA catalogue
        position, sources matched by shutter position their input catalogue
        position, relative to the slit's planned source (see
        piratical.extract_1d.predict_y_centroid). Sources in fixed slit
        mode data use their input catalogue position in the s2d WCS,
        corrected for the header pointing offset (see
        piratical.extract_1d.predict_fixed_slit_mode_y).
        The fit can still move the centroid by up to y_tolerance pixels,
        as sources aren't always where the MSA file planned them. Falls
        back on the brightest row if no prediction can be made. """

        src = None
        if os.path.exists(S2D_SOURCES_FILE):
            sources = pd.read_csv(S2D_SOURCES_FILE)
            src = sources[sources["s2d_file"] == os.path.basename(s2d_file)]
            src = src.iloc[0] if len(src) else None

        # Shutter matches use their input catalogue position, catalogue
        # matches the position of their MSA source, which may not be the
        # s2d's own source (e.g. it shares a slitlet with another matched
        # source), relative to the slit's planned source position
        ra, dec = None, None
        if src is not None and src["match_method"] == "shutters":
            ra, dec = src["ra"], src["dec"]
        elif src is not None and np.isfinite(src.get("msa_ra", np.nan)):
            ra, dec = src["msa_ra"], src["msa_dec"]

        if not hasattr(self, "_extraction_transforms"):
            self._extraction_transforms = {}

        if src is not None and src["match_method"] == "fixed_slit_mode":
            # Fixed slit mode: from the s2d WCS, corrected for the header
            # pointing offset after target acquisition
            y = np.nan
            if hasattr(self, "fs_transforms"):
                y = predict_fixed_slit_mode_y(s2d_file, src["ra"],
                                              src["dec"], self.fs_transforms)
            return {"y_centroid": y} if np.isfinite(y) else {}

        y = predict_y_centroid(s2d_file, ra, dec,
                               transforms=self._extraction_transforms)
        if not np.isfinite(y):
            return {}

        return {"y_centroid": y}

    def extract_1d(self, s2d_file, **kwargs):
        """ Redo the 1D extraction for one s2d file, keyword arguments
        (e.g. y_centroid, y_tolerance, y_max_width) are passed to
        piratical.extract_1d. """

        result = extract_1d(s2d_file, **kwargs)
        self.spec1d, self.result, self.profile = result
        return result

    def plot_spectrum(self, s2d_file, spec1d, result, profile):
        plot_spectrum(s2d_file, spec1d, result, profile)

    def make_plot(self, s2d_file):
        """ Plot the most recent 1D extraction made with extract_1d. """
        plot_spectrum(s2d_file, self.spec1d, self.result, self.profile)
