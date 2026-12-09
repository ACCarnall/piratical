import numpy as np
import glob
import json
import os
import shutil
import logging
import contextlib
import re
import pandas as pd
import warnings

from astropy.io import fits
from astropy.table import Table
import astropy.units as u
from astropy.coordinates import SkyCoord

import jwst.assign_wcs.util
from jwst.pipeline import Detector1Pipeline
from jwst.pipeline import Spec2Pipeline
from jwst.pipeline import Spec3Pipeline
from stdatamodels.jwst import datamodels

from .plot_cutout import plot_cutout
from .plot_spectrum import plot_spectrum
from .extract_1d import (extract_1d, predict_y_centroid,
                         predict_fixed_slit_mode_y)
from .msa_geometry import (match_to_open_shutters,
                           combinable_observation_groups,
                           assign_primary_sources, restrict_backgrounds,
                           unify_slit_sources, read_msa_tables, _flag)
from .fixed_slits import (match_to_fixed_slits, fixed_slit_id,
                          msa_slit_ids, fixed_slit_passes,
                          fixed_slit_shutter_rows, append_table_rows,
                          FS_SOURCE_ID_OFFSET, FIXED_SLITS,
                          FIXED_SLIT_NUMS, fixed_slit_mode_transforms)
from .query_nirspec_archive import (get_nirspec_archival_exposures,
                                    get_nirspec_archival_objects,
                                    get_nirspec_msa_transforms,
                                    get_nirspec_fixed_slit_exposures,
                                    download_mast_file, decode_bytes,
                                    positive_source_ids, VIRTUAL_ID_OFFSET,
                                    get_current_l2_asn_files, bad_visits,
                                    VISIT_STATUS_COLUMNS)
from .detector_coverage import predict_detectors, DETECTORS
from . import cache

MATCH_METHODS = ["catalogue", "shutters", "both"]

# Match methods whose sources are identified by their (MSA file) source ID
SOURCE_ID_METHODS = ["catalogue", "fixed_slit", "shutters"]

# Match methods whose sources are identified by the slit they're in
SLIT_METHODS = ["fixed_slit_mode"]

# Input sources found on open MSA shutters are added to the MSA files as
# sources of their own, with this plus their row in the input catalogue as
# their source ID
SHUTTER_SOURCE_ID_OFFSET = 800000000

# Columns of the observations table after the input catalogue's columns, in
# order (the input ID and position come first, then the catalogue's other
# columns in their own order)
OBSERVATION_COLUMNS = [
    "program", "title", "proposal_pi", "RA_2", "DEC_2", "separation",
    "grating", "filter-pupil", "exptime", "match_method", "slitlet_id",
    "filebase", "msa", "fixed_slit", "fixed_slit_name", "n_nods",
    "shared_shutter", "background_potentially_contaminated",
    "no_sky_subtraction", "bad_visit"]


def cal_slit_id(h):
    """ Slit ID of a cal or s2d slit (a SCI extension header or a
    SlitModel): jwst's fixed slit ID for fixed slits, found from the slit
    name (SLITID isn't set for fixed slit mode data, and in MSA data jwst
    gives fixed slits small positive SLITIDs which aren't their fixed slit
    numbers), otherwise SLITID. """
    if isinstance(h, fits.Header):
        slit_id, slit_name = h.get("SLITID"), h.get("SLTNAME")
    else:
        slit_id, slit_name = h.slitlet_id, h.name
    if str(slit_name).strip().upper() in FIXED_SLIT_NUMS:
        return fixed_slit_id(slit_name)
    if slit_id is not None:
        return int(slit_id)
    return None


def fs_mode_source_name(h):
    """ Name identifying the source of a fixed slit mode cal or s2d slit
    (SCI extension header) for unify_cal_sources: jwst gives each slit its
    own source ID (see get_fixed_slit_mode_matches). """
    return "FS_" + str(h.get("SOURCEID", -1))


def fixed_slit_mode_config(file_set_name):
    """ Stand-in for the MSA configuration (msa_file_met_id) of a fixed
    slit mode exposure: its visit and exposure sequence, e.g.
    FS_jw02285002001_03102 for jw02285002001_03102_00001, shared by the
    dithers (nods) of one grating setting. """
    return "FS_" + "_".join(str(file_set_name).strip().split("_")[:2])

# Table mapping each output s2d file to its input catalogue source
S2D_SOURCES_FILE = "s2d_files/s2d_sources.csv"

# Default filter for each grating. Data taken with any other filter (i.e.
# G140M/H + F070LP) gets the filter added to its grating label so it is kept
# separate from the default filter data in the level 3 pipeline.
DEFAULT_FILTERS = {"PRISM": "CLEAR", "G140M": "F100LP", "G140H": "F100LP",
                   "G235M": "F170LP", "G235H": "F170LP",
                   "G395M": "F290LP", "G395H": "F290LP"}


def grating_label(grating, filt):
    """ Label used in output file names, e.g. "PRISM" or "G140M-F070LP". """
    grating = str(grating).strip()
    filt = str(filt).strip()
    if DEFAULT_FILTERS.get(grating, filt) == filt:
        return grating
    return grating + "-" + filt


@contextlib.contextmanager
def quiet_pipeline_logs():
    """ Suppress INFO level JWST pipeline logs, but only whilst the pipeline
    is running, rather than for the user's whole python session. """
    previous = logging.root.manager.disable
    logging.disable(logging.INFO)
    try:
        yield
    finally:
        logging.disable(previous)


def remove_files(pattern):
    for path in glob.glob(pattern):
        os.remove(path)


class piratical_pipeline:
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

    def get_input_catalogue_matches(self):

        cat = self.catalogue.to_pandas()
        cat = cat.rename(columns={"ID": "ID_1", "RA": "RA_1", "DEC": "DEC_1"})

        tables = []
        if self.match_method in ["catalogue", "both"]:
            tables.append(self.get_source_catalogue_matches(cat))

        if self.match_method in ["shutters", "both"]:
            shutter_matched = self.get_shutter_matches(cat)

            # Where a source is matched by both methods in the same MSA
            # configuration, keep the catalogue match
            if tables:
                done = set(zip(tables[0]["ID_1"],
                               tables[0]["msa_file_met_id"].str.strip()))
                keep = [k not in done for k in
                        zip(shutter_matched["ID_1"],
                            shutter_matched["msa_file_met_id"])]
                shutter_matched = shutter_matched[keep]

            tables.append(shutter_matched)

        if self.match_method != "catalogue" and self.fixed_slits:
            fs_matched = self.get_fixed_slit_matches(cat)

            # As above, keep catalogue matches (e.g. planned fixed slit
            # targets) in preference
            if self.match_method == "both" and len(tables[0]):
                done = set(zip(tables[0]["ID_1"],
                               tables[0]["msa_file_met_id"].str.strip()))
                keep = [k not in done for k in
                        zip(fs_matched["ID_1"],
                            fs_matched["msa_file_met_id"])]
                fs_matched = fs_matched[keep]

            tables.append(fs_matched)

        if self.fixed_slit_mode:
            tables.append(self.get_fixed_slit_mode_matches(cat))

        matched = pd.concat(tables, ignore_index=True)

        if len(matched) == 0:
            if self.match_method == "catalogue":
                raise Exception("No NIRSpec MSA observations found within "
                                + f"{self.match_radius} arcsec of any input "
                                + "catalogue source.")
            raise Exception("No NIRSpec MSA observations found for any "
                            "input catalogue source.")

        if self.gratings != "all":
            grating_mask = np.isin(matched["grating"].astype('str'),
                                   self.gratings)
            if not np.any(grating_mask):
                raise Exception("No observations found for the desired "
                                + f"grating(s): {self.gratings}")
            matched = matched[grating_mask]

        if self.programs != "all":
            program_mask = np.isin(matched["program"].astype('str'),
                                   self.programs)
            if not np.any(program_mask):
                raise Exception("No observations found for the desired "
                                + f"program(s): {self.programs}")
            matched = matched[program_mask]

        # Change virtual sources (negative id) to positive
        matched = matched.reset_index(drop=True)
        matched["source_id"] = positive_source_ids(matched["source_id"])

        matched = decode_bytes(matched)
        matched["slitlet_id"] = self.catalogue_slitlet_ids(matched)
        self.matched = matched

    def remove_bad_visits(self):
        """ Flag the matches (rows of self.matched) whose MSA
        configuration (or fixed slit mode exposure sequence) has exposures
        from visits that didn't execute correctly (see
        query_nirspec_archive.bad_visits) in a bad_visit column. Unless
        keep_bad_visits is True, those exposures are then removed from the
        exposure table, so they aren't downloaded or reduced, and matches
        left with no exposures are removed. """

        exp = self.all_exp
        if "bad_visit" not in exp:
            exp["bad_visit"], exp["bad_visit_reason"] = bad_visits(exp)
        bad = exp["bad_visit"].astype(bool).values
        configs = exp["msa_file_met_id"].astype(str).str.strip()
        matched_configs = self.matched["msa_file_met_id"].astype(str)\
            .str.strip()

        if not any(c in exp for c in VISIT_STATUS_COLUMNS):
            print("\nPiratical: the cached exposure table doesn't say which "
                  "visits executed correctly (it was made by an older "
                  "version of piratical and couldn't be updated from MAST), "
                  "so no visits are checked.")

        self.matched["bad_visit"] = matched_configs.isin(
            set(configs[bad])).values
        if not self.matched["bad_visit"].any():
            return

        # The bad exposures in the matched configurations, by visit
        in_matched = bad & configs.isin(set(matched_configs)).values
        visits = exp[in_matched].assign(
            visit=exp["fileSetName"].astype(str).str.strip().str[:13])
        visits = visits.drop_duplicates("visit")
        summary = "; ".join(f"{v} ({r})" for v, r in
                            zip(visits["visit"], visits["bad_visit_reason"]))
        n_src = self.matched.loc[self.matched["bad_visit"], "ID_1"].nunique()

        if self.keep_bad_visits:
            print(f"\nPiratical: {n_src} input sources were observed in "
                  f"{len(visits)} visits which didn't execute correctly, "
                  "which are kept (keep_bad_visits=True) and flagged in the "
                  f"bad_visit column of the observations table: {summary}")
            return

        # Keep matches in configurations with some good exposures, giving
        # them the name of a good exposure (fileSetName gives the visit)
        good_exp = exp[~bad].drop_duplicates("msa_file_met_id")
        first_good = dict(zip(good_exp["msa_file_met_id"].astype(str)
                              .str.strip(),
                              good_exp["fileSetName"]))
        keep = matched_configs.isin(set(first_good)).values
        bad_names = set(exp.loc[bad, "fileSetName"].astype(str).str.strip())
        rename = (self.matched["fileSetName"].astype(str).str.strip()
                  .isin(bad_names).values & keep)
        self.matched.loc[rename, "fileSetName"] = \
            matched_configs[rename].map(first_good).values

        print(f"\nPiratical: {n_src} input sources were observed in "
              f"{len(visits)} visits which didn't execute correctly, whose "
              "exposures are left out (set keep_bad_visits=True to keep "
              f"them, flagged in the bad_visit column): {summary}.")

        self.matched = self.matched[keep].reset_index(drop=True)
        self.matched["bad_visit"] = False
        self.all_exp = exp[~bad].reset_index(drop=True)

        if len(self.matched) == 0:
            raise Exception("All the NIRSpec observations found for the "
                            "input catalogue sources are from visits which "
                            "didn't execute correctly, set "
                            "keep_bad_visits=True to use them anyway.")

    def catalogue_slitlet_ids(self, matched):
        """ Slitlet IDs of the catalogue matches (rows of matched), from
        the SHUTTER_INFO tables of their MSA files: the slitlet the MSA
        source is in (and primary in, if it's in more than one) in most
        dithers, with jwst's fixed slit IDs for fixed slit targets. Other
        rows keep their slitlet_id, and catalogue matches not found in a
        slitlet get -1. """

        ids = matched["slitlet_id"].to_numpy(copy=True)
        is_cat = (matched["match_method"] == "catalogue").to_numpy()
        msa_files = matched["msa_file"].astype(str).str.strip()
        for msa_file in np.unique(msa_files[is_cat]):
            path = os.path.join(cache.msa_dir(), msa_file)
            if not os.path.exists(path):
                continue
            shut = fits.getdata(path, "SHUTTER_INFO")
            slit = pd.DataFrame({
                "m": np.asarray(shut["msa_metadata_id"]).astype(np.int64),
                "s": positive_source_ids(shut["source_id"]),
                "slit": msa_slit_ids(shut),
                "d": np.asarray(shut["dither_point_index"]).astype(int),
                "primary": _flag(shut["primary_source"]) == "Y",
                "bkg": _flag(shut["background"]) == "Y"})
            slit = slit[~slit["bkg"]]
            slit = slit.groupby(["m", "s", "slit"], as_index=False).agg(
                primary=("primary", "any"), n=("d", "nunique"))
            slit = slit.sort_values(["primary", "n"], ascending=False)
            best = slit.drop_duplicates(["m", "s"]).set_index(
                ["m", "s"])["slit"]

            rows = np.flatnonzero(is_cat & (msa_files == msa_file).to_numpy())
            keys = zip(matched["msa_metadata_id"].to_numpy()[rows]
                       .astype(np.int64),
                       matched["source_id"].to_numpy()[rows].astype(np.int64))
            ids[rows] = [best.get(k, -1) for k in keys]
        return ids

    def write_observations_table(self):
        """ Save the table of NIRSpec observations of the input sources,
        one row per source per 2D spectrum to be made: observations which
        level 3 will combine (see find_observation_groups) are merged into
        one row, with the exposure time summed over the observations the
        source is in. """

        matched = self.matched.copy()

        out_cat_name = (os.path.basename(self.catalogue_name)
                        .replace(".fits", "") + "_nirspec_observations.fits")

        # Visit (e.g. jw01234001001) and grating/filter of each row, which
        # together identify an observation (as in run_l3_pipeline)
        matched["filebase"] = matched["fileSetName"].astype(str).str.split(
            "_").str[0]
        labels = [grating_label(g, f) for g, f in
                  zip(matched["grating"], matched["filter-pupil"])]
        obs_keys = matched["filebase"].values + "_" + np.array(labels)

        # Exposure time of each source in each observation, summed over
        # the MSA configurations (or fixed slit mode exposure sequences) of
        # the observation it's in
        matched["obs_key"] = obs_keys

        # Leave out sources not reduced in any dither of a configuration,
        # e.g. with remove_contaminated_backgrounds, if every dither's
        # background nods are potentially contaminated
        flags, reduced = self.source_dither_flags(matched)
        flags["no_sky_subtraction"] = self.no_sky_subtraction(matched)
        flags["bad_visit"] = (matched["bad_visit"].astype(bool).values
                              if "bad_visit" in matched
                              else np.zeros(len(matched), dtype=bool))
        for k, v in flags.items():
            matched[k] = v
        if not np.all(reduced):
            gone = matched.loc[~reduced]
            n_gone = len(gone.drop_duplicates(["ID_1", "msa_file_met_id"]))
            print(f"\nPiratical: {gone['ID_1'].nunique()} input sources "
                  f"are left out of {n_gone} MSA configurations they were "
                  "matched in, as in every dither another source is on or "
                  "near their shutter in all their background nods: "
                  f"{sorted(set(gone['ID_1'].astype(str)))}")
            matched = matched[reduced].reset_index(drop=True)

        # Exposure time and number of dither points (nods) the source's
        # spectrum is made from, summed over the configurations of each
        # observation
        matched["exptime"], matched["n_nods"] = \
            self.config_exptimes(matched)
        obs_index = pd.MultiIndex.from_arrays(
            [matched["ID_1"], matched["obs_key"]])
        for k in ["exptime", "n_nods"]:
            per_config = matched.groupby(
                ["ID_1", "obs_key", "msa_file_met_id"])[k].max()
            per_obs = per_config.groupby(level=[0, 1]).sum(min_count=1)
            matched[k] = per_obs.reindex(obs_index).values

        # Get rid of duplicate rows when multiple msa file sources match
        # the same input catalogue source in the same observation
        flag_cols = list(flags)
        for k in flag_cols:
            matched[k] = matched.groupby(["ID_1", "obs_key"])[k].transform(
                "any").values
        matched = matched.drop_duplicates(["ID_1", "obs_key"])

        # Merge the rows of observations level 3 will combine, naming them
        # by the visits of the combined product (as its 2D spectrum is)
        groups = getattr(self, "observation_groups", {}) or {}

        def product_key(key):
            group = groups.get(key, [key])
            return ("+".join(k.split("_", 1)[0] for k in group) + "_"
                    + key.split("_", 1)[1])

        matched["product_key"] = [product_key(k) for k in matched["obs_key"]]
        merged = matched.groupby(["ID_1", "product_key"], sort=False)
        for k in flag_cols:
            matched[k] = merged[k].transform("any").values
        exptime = merged["exptime"].transform("sum")
        n_nods = merged["n_nods"].transform(
            lambda x: x.sum(min_count=1))
        matched["exptime"] = exptime.values
        matched["n_nods"] = n_nods.values
        matched = matched.drop_duplicates(["ID_1", "product_key"])
        matched["filebase"] = matched["product_key"].str.split("_").str[0]

        cols_to_remove = ["msametfl", "asntable", "msa_file_met_id",
                          "msa_metadata_id", "msa_file", "fileSetName",
                          "source_id", "obs_key", "product_key",
                          "id_msam_msafile", "input_index", "n_dithers",
                          "edge_distance_mas", "position_error_mas"]
        cols_to_remove = [c for c in cols_to_remove if c in matched]

        matched = matched.drop(columns=cols_to_remove)

        # Name of the fixed slit for fixed slit spectra, plus flags saying
        # whether each spectrum comes from a fixed slit or the MSA
        fs_name = matched.pop("fixed_slit") if "fixed_slit" in matched \
            else pd.Series("", index=matched.index)
        is_fs = matched["match_method"].isin(["fixed_slit", "fixed_slit_mode"])
        matched["fixed_slit_name"] = np.where(is_fs, fs_name.astype(str), "")
        matched["fixed_slit"] = is_fs.values
        matched["msa"] = ~is_fs.values

        first = ["ID_1", "RA_1", "DEC_1"]
        last = [c for c in OBSERVATION_COLUMNS if c in matched]
        middle = [c for c in matched if c not in first + last]
        matched = matched[first + middle + last]

        # Sort by input ID (numerically where the IDs are numbers), then
        # program, visits and grating
        def sort_key(col):
            num = pd.to_numeric(matched[col], errors="coerce")
            return (num if num.notna().all()
                    else matched[col].astype(str)).values

        cols = ["ID_1", "program", "filebase", "grating"]
        order = pd.DataFrame({c: sort_key(c) for c in cols})
        order = order.sort_values(cols, kind="stable").index
        matched = matched.iloc[order].reset_index(drop=True)
        Table.from_pandas(matched).write(out_cat_name, overwrite=True)

        n_no_sky = int(matched["no_sky_subtraction"].sum())
        if n_no_sky:
            print(f"\nPiratical: {n_no_sky} of the {len(matched)} spectra "
                  "include exposures with no other nods to subtract their "
                  "background with, so aren't (fully) sky subtracted "
                  "(no_sky_subtraction column).")

        # Code to make cutouts showing slit locations
        if self.make_cutouts:
            object_list = np.unique(matched["ID_1"].values)

            if self.cutout_bg_path is None:
                raise ValueError("Must provide cutout_bg_path if "
                                 + "make_cutouts=True")

            os.makedirs("cutouts", exist_ok=True)

            for ID in object_list:
                # Cutouts show MSA slitlets, so skip fixed slit mode data
                obj_match = self.matched[
                    (self.matched["ID_1"] == ID)
                    & (self.matched["match_method"] != "fixed_slit_mode")]

                if len(obj_match) == 0:
                    continue

                if self.cutout_programs != "all":
                    program_mask = np.isin(obj_match["program"].astype('str'),
                                           self.cutout_programs)
                    if np.any(program_mask):
                        obj_match = obj_match[program_mask]
                    else:
                        print(f"No observations found for object {ID} in the "
                              + f"desired program(s): {self.cutout_programs},"
                              + " skipping cutout.")
                        continue

                msa_paths = [os.path.join(cache.msa_dir(), path)
                             for path in obj_match["msa_file"].tolist()]
                msa_metadata_ids = obj_match["msa_metadata_id"].tolist()
                plot_cutout(ID, self.catalogue, self.cutout_bg_path, msa_paths,
                            msa_metadata_ids,
                            transforms=getattr(self, "transforms", None))

        print("\nPiratical: table of NIRSpec observations for input catalogue "
              + "has been saved to", out_cat_name, "To download and reduce "
              + "the corresponding data, execute the run_pipeline() method.\n")

    def get_source_catalogue_matches(self, cat):
        """ Match input sources to sources listed in the MSA files. """

        all_obj = self.all_obj.rename(columns={"ra": "RA_2", "dec": "DEC_2"})

        pos_cat = SkyCoord(ra=np.array(cat['RA_1'])*u.degree,
                           dec=np.array(cat['DEC_1'])*u.degree)

        pos_all_obj = SkyCoord(ra=np.array(all_obj['RA_2'])*u.degree,
                               dec=np.array(all_obj['DEC_2'])*u.degree)

        search = pos_all_obj.search_around_sky(pos_cat,
                                               self.match_radius*u.arcsec)
        idx_cat, idx_obj, d2d, d3d = search

        # tile input catalogue according to its repeating indices in idx_cat
        cat_dupe = cat.iloc[idx_cat, :]

        # select from the all obj catalogue according to the idx_obj order
        all_obj_dupe = all_obj.iloc[idx_obj, :]

        # merge the two
        matched = pd.concat([cat_dupe.reset_index(drop=True),
                             all_obj_dupe.reset_index(drop=True)], axis=1)

        matched["separation"] = d2d.arcsec
        matched["match_method"] = "catalogue"
        matched["slitlet_id"] = -1
        matched["input_index"] = idx_cat

        return matched

    def get_shutter_matches(self, cat):
        """ Find input sources which fell on open MSA shutters. Each is
        given the source ID SHUTTER_SOURCE_ID_OFFSET plus its row in the
        input catalogue, under which it is added to the MSA files in
        cut_down_msa_files, in the dithers in which it's on an open
        shutter. """

        hits = match_to_open_shutters(
            cat["RA_1"].values, cat["DEC_1"].values, self.transforms,
            margin_mas=1000.*self.shutter_margin,
            error_margin=self.shutter_error_margin,
            ids=np.arange(len(cat)))

        tr = self.transforms
        ok = tr["fit_ok"].astype(bool)
        configs = tr["msa_file"].astype(str) + "_" + tr["msa_metadata_id"].astype(str)
        n_failed = int((~ok & ~configs.isin(set(configs[ok]))).sum())
        counts = hits.drop_duplicates(["input_index", "astrometry"])
        counts = counts.groupby("astrometry")["input_index"].nunique()
        print(f"\nPiratical: {hits['input_index'].nunique()} input sources "
              f"fall on open shutters (by astrometry: "
              f"{counts.to_dict()}). {n_failed} of {len(tr)} archival "
              "exposures have no astrometry and could not be tested.")

        hits = hits.drop_duplicates(["input_index", "msa_file",
                                     "msa_metadata_id",
                                     "dither_point_index"])
        for c in ["input_index", "msa_metadata_id", "dither_point_index",
                  "shutter_quadrant", "shutter_row", "shutter_column",
                  "slitlet_id"]:
            hits[c] = hits[c].astype(np.int64)
        hits["msa_file"] = hits["msa_file"].str.strip()
        hits["source_id"] = SHUTTER_SOURCE_ID_OFFSET + hits["input_index"]

        # Kept per dither for adding the sources to the MSA files, and
        # checking the shutters used for background subtraction
        self.shutter_hits = hits.reset_index(drop=True)

        # One row per input source per slitlet per MSA configuration
        keys = ["input_index", "msa_file", "msa_metadata_id", "slitlet_id"]
        hits = hits.groupby(keys, as_index=False).agg(
            n_dithers=("dither_point_index", "nunique"),
            edge_distance_mas=("edge_distance_mas", "max"),
            position_error_mas=("position_error_mas", "min"),
            source_id=("source_id", "first"))

        hits["msa_file_met_id"] = (hits["msa_file"].str.strip() + "_"
                                   + hits["msa_metadata_id"].astype(str))

        exp_cols = ["fileSetName", "grating", "title", "proposal_pi",
                    "filter-pupil", "msa_file_met_id", "msametfl",
                    "asntable"]
        exp = self.all_exp[exp_cols].copy()
        exp["msa_file_met_id"] = exp["msa_file_met_id"].str.strip()

        matched = hits.merge(exp, on="msa_file_met_id", how="inner")

        cat_rows = cat.iloc[matched["input_index"].values]
        matched = pd.concat([cat_rows.reset_index(drop=True),
                             matched.reset_index(drop=True)], axis=1)

        matched["program"] = matched["msa_file"].str[2:7].astype(int)
        # The source is added to the MSA file at its input position
        matched["RA_2"] = matched["RA_1"]
        matched["DEC_2"] = matched["DEC_1"]
        matched["separation"] = 0.
        matched["match_method"] = "shutters"

        return matched.drop(columns=["input_index"])

    def get_fixed_slit_matches(self, cat):
        """ Find input sources which fell in the fixed slits of MSA
        exposures (see piratical.fixed_slits). Each is given the source ID
        FS_SOURCE_ID_OFFSET plus its row in the input catalogue, under
        which it is added to the MSA files in cut_down_msa_files. """

        hits = match_to_fixed_slits(
            cat["RA_1"].values, cat["DEC_1"].values, self.transforms,
            margin_mas=1000.*self.shutter_margin,
            error_margin=self.shutter_error_margin,
            ids=np.arange(len(cat)))

        hits = hits.drop_duplicates(["input_index", "msa_file",
                                     "msa_metadata_id", "dither_point_index",
                                     "fixed_slit"]).reset_index(drop=True)
        hits["input_index"] = hits["input_index"].astype(np.int64)
        hits["msa_metadata_id"] = hits["msa_metadata_id"].astype(np.int64)
        hits["dither_point_index"] = hits["dither_point_index"].astype(
            np.int64)
        hits["source_id"] = FS_SOURCE_ID_OFFSET + hits["input_index"]
        hits["msa_file"] = hits["msa_file"].str.strip()

        print(f"\nPiratical: {hits['input_index'].nunique()} input sources "
              f"fall in the fixed slits of MSA exposures.")

        # Kept per dither for adding the sources to the MSA files
        self.fixed_slit_hits = hits
        if len(hits) == 0:
            return pd.DataFrame(columns=list(cat.columns) + [
                "msa_file", "msa_metadata_id", "fixed_slit", "slitlet_id",
                "source_id", "msa_file_met_id", "fileSetName", "grating",
                "msametfl", "asntable", "program", "RA_2", "DEC_2",
                "separation", "match_method"])

        keys = ["input_index", "msa_file", "msa_metadata_id", "fixed_slit"]
        hits = hits.groupby(keys, as_index=False).agg(
            n_dithers=("dither_point_index", "nunique"),
            edge_distance_mas=("edge_distance_mas", "max"),
            position_error_mas=("position_error_mas", "min"),
            source_id=("source_id", "first"))

        hits["slitlet_id"] = [fixed_slit_id(s) for s in hits["fixed_slit"]]
        hits["msa_file_met_id"] = (hits["msa_file"] + "_"
                                   + hits["msa_metadata_id"].astype(str))

        exp_cols = ["fileSetName", "grating", "title", "proposal_pi",
                    "filter-pupil", "msa_file_met_id", "msametfl",
                    "asntable"]
        exp = self.all_exp[exp_cols].copy()
        exp["msa_file_met_id"] = exp["msa_file_met_id"].str.strip()

        matched = hits.merge(exp, on="msa_file_met_id", how="inner")

        cat_rows = cat.iloc[matched["input_index"].values]
        matched = pd.concat([cat_rows.reset_index(drop=True),
                             matched.reset_index(drop=True)], axis=1)

        matched["program"] = matched["msa_file"].str[2:7].astype(int)
        # The source is added to the MSA file at its input position
        matched["RA_2"] = matched["RA_1"]
        matched["DEC_2"] = matched["DEC_1"]
        matched["separation"] = 0.
        matched["match_method"] = "fixed_slit"

        return matched.drop(columns=["input_index"])

    def load_archive_tables(self, cache_dir, force_mast_update,
                            max_age_days):
        """ Load the tables of all public NIRSpec exposures, MSA sources,
        MSA astrometry and fixed slit mode exposures from the cache (see
        piratical.cache), updating them from MAST first if they're older
        than max_age_days (only bringing in what's new) or rebuilding them
        if force_mast_update is True. A scheduled update that fails (e.g.
        with no internet connection) falls back on the cached tables. """

        cache.set_cache_dir(cache_dir)
        n_seeded = cache.seed_from_directory(".")
        if n_seeded:
            print(f"\nPiratical: added {n_seeded} MSA files and tables from "
                  f"this directory to the cache at {cache.cache_dir()}, which "
                  "piratical now uses instead.")

        print("\n" + cache.describe(max_age_days))

        def stale(name):
            return force_mast_update or cache.needs_update(name,
                                                           max_age_days)

        update = stale(cache.EXPOSURES)
        old_exp = None
        if update and os.path.exists(cache.path(cache.EXPOSURES)):
            old_exp = Table.read(cache.path(cache.EXPOSURES)).to_pandas()
            old_exp = set(old_exp["fileSetName"].astype(str).str.strip())

        if update:
            print("Piratical: updating the cache from MAST...")
        try:
            self.all_exp = get_nirspec_archival_exposures(
                force_mast_update=update)
        except Exception as err:
            if force_mast_update or old_exp is None:
                raise
            print(f"Piratical: couldn't update the cache from MAST "
                  f"({type(err).__name__}: {err}), using the cached tables.")
            update = False
            self.all_exp = get_nirspec_archival_exposures()

        # MSA files with new exposures need their sources merging again
        changed = []
        if update and old_exp is not None:
            new = ~self.all_exp["fileSetName"].str.strip().isin(old_exp)
            changed = self.all_exp.loc[new, "msametfl"].str.strip().unique()

        self.all_obj = get_nirspec_archival_objects(
            force_mast_update=force_mast_update, all_exp=self.all_exp,
            update=update, changed_msa_files=changed)

        if self.match_method != "catalogue":
            self.transforms = get_nirspec_msa_transforms(
                self.all_exp, force_update=force_mast_update)

        if self.fixed_slit_mode:
            fs_update = stale(cache.FIXED_SLIT_EXPOSURES)
            try:
                self.add_fixed_slit_mode_exposures(fs_update)
            except Exception as err:
                if (force_mast_update or not os.path.exists(
                        cache.path(cache.FIXED_SLIT_EXPOSURES))):
                    raise
                print("Piratical: couldn't update the fixed slit exposures "
                      f"from MAST ({type(err).__name__}: {err}), using the "
                      "cached table.")
                self.add_fixed_slit_mode_exposures(False)

        self.all_exp["bad_visit"], self.all_exp["bad_visit_reason"] = \
            bad_visits(self.all_exp)

    def add_fixed_slit_mode_exposures(self, force_mast_update=False):
        """ Load the fixed slit mode exposures and their sky transforms,
        and add them to the exposure table (all_exp), with their exposure
        sequence standing in for an MSA configuration (see
        fixed_slit_mode_config) and no MSA file. """

        fs = get_nirspec_fixed_slit_exposures(
            force_mast_update=force_mast_update)
        fs = fs[fs["fxd_slit"].str.strip().isin(FIXED_SLITS)]
        self.fs_exp = fs.reset_index(drop=True)
        self.fs_transforms = fixed_slit_mode_transforms(self.fs_exp)

        exp = self.fs_exp.drop_duplicates("fileSetName")
        exp = pd.DataFrame({
            "fileSetName": exp["fileSetName"].str.strip(),
            "msametfl": "", "msametid": 0,
            "grating": exp["grating"].str.strip(),
            "title": exp["title"], "proposal_pi": exp["proposal_pi"],
            "filter-pupil": exp["filter"].str.strip(),
            "asntable": exp["asntable"].str.strip(),
            "exptime": exp["exptime"],
            "msa_file_met_id": [fixed_slit_mode_config(f)
                                for f in exp["fileSetName"]]})
        for c in VISIT_STATUS_COLUMNS:
            if c in self.fs_exp:
                exp[c] = self.fs_exp.drop_duplicates("fileSetName")[c].values

        self.all_exp = pd.concat([self.all_exp, exp], ignore_index=True)

    def get_fixed_slit_mode_matches(self, cat):
        """ Find input sources which fell in the fixed slits of fixed slit
        mode exposures (see fixed_slits.fixed_slit_mode_transform). Their
        source_id is the one jwst gives the slit: 1 for the primary slit,
        10*primary + slit number for the others. """

        hits = match_to_fixed_slits(
            cat["RA_1"].values, cat["DEC_1"].values, self.fs_transforms,
            margin_mas=1000.*self.shutter_margin,
            error_margin=self.shutter_error_margin,
            ids=np.arange(len(cat)))
        hits["input_index"] = hits["input_index"].astype(np.int64)
        hits["msa_file_met_id"] = [fixed_slit_mode_config(f)
                                   for f in hits["fileSetName"]]

        counts = hits.drop_duplicates(["input_index", "astrometry"])
        counts = counts.groupby("astrometry")["input_index"].nunique()
        print(f"\nPiratical: {hits['input_index'].nunique()} input sources "
              "fall in the fixed slits of fixed slit mode exposures"
              + (f" (by astrometry: {counts.to_dict()})." if len(hits)
                 else "."))

        columns = list(cat.columns) + [
            "msa_file", "msa_metadata_id", "fixed_slit", "slitlet_id",
            "source_id", "msa_file_met_id", "fileSetName", "grating",
            "msametfl", "asntable", "program", "RA_2", "DEC_2",
            "separation", "match_method"]
        if len(hits) == 0:
            return pd.DataFrame(columns=columns)

        keys = ["input_index", "msa_file_met_id", "fixed_slit"]
        hits = hits.groupby(keys, as_index=False).agg(
            n_dithers=("dither_point_index", "nunique"),
            edge_distance_mas=("edge_distance_mas", "max"),
            position_error_mas=("position_error_mas", "min"))

        exp_cols = ["fileSetName", "grating", "title", "proposal_pi",
                    "filter-pupil", "msa_file_met_id", "msametfl",
                    "asntable"]
        exp = self.all_exp[exp_cols].copy()
        exp["msa_file_met_id"] = exp["msa_file_met_id"].str.strip()
        matched = hits.merge(exp, on="msa_file_met_id", how="inner")

        primary = self.fs_exp.drop_duplicates("fileSetName")
        primary = dict(zip(primary["fileSetName"].str.strip(),
                           primary["fxd_slit"].str.strip()))
        prim = matched["fileSetName"].map(primary)
        num = matched["fixed_slit"].map(FIXED_SLIT_NUMS)
        matched["source_id"] = np.where(
            matched["fixed_slit"] == prim, 1,
            10*prim.map(FIXED_SLIT_NUMS) + num).astype(np.int64)
        matched["slitlet_id"] = [fixed_slit_id(s)
                                 for s in matched["fixed_slit"]]
        matched["msa_file"] = matched["msa_file_met_id"]
        matched["msa_metadata_id"] = 0

        cat_rows = cat.iloc[matched["input_index"].values]
        matched = pd.concat([cat_rows.reset_index(drop=True),
                             matched.reset_index(drop=True)], axis=1)

        matched["program"] = matched["fileSetName"].str[2:7].astype(int)
        matched["RA_2"] = matched["RA_1"]
        matched["DEC_2"] = matched["DEC_1"]
        matched["separation"] = 0.
        matched["match_method"] = "fixed_slit_mode"

        return matched.drop(columns=["input_index"])

    def cut_down_msa_files(self):
        """ Removes unnecessary slits from MSA files and copies them over to
        the rate_files directory. Also generates the slit_cat which gives the
        input catalogue ID corresponding to each slit in the MSA files. """

        self.matched["id_msam_msafile"] = (
            self.matched["source_id"].astype(str).values + "_"
            + self.matched["msa_metadata_id"].astype(str).values
            + "_" + self.matched["msametfl"].str.strip().values)

        cat_rows = self.matched["match_method"] == "catalogue"
        msametfl = self.matched["msametfl"].str.strip()

        # MSA files (and metadata IDs) needing extra level 2 passes, by
        # pass, with the (metadata ID, dither) exposures in each pass and
        # the background dithers of passes with restricted backgrounds
        self.extra_l2_passes = {}
        self.pass_dithers = {}
        self.pass_backgrounds = {}

        # Dithers each matched source (by MSA file, metadata ID and source
        # ID) is reduced in, and those it isn't or has a restricted
        # background in, and why (see source_dither_flags)
        self.source_dithers = {}
        for old_pass in glob.glob("rate_files/pass*/*_msa.fits"):
            os.remove(old_pass)

        slit_cats = []
        for msa_file in self.req_msa_files:
            msa_file = msa_file.strip()

            with fits.open(os.path.join(cache.msa_dir(), msa_file)) as msam:
                shut = msam[2].data

                source_ids = positive_source_ids(shut["source_id"])

                unique = (source_ids.astype(str).astype(object) + "_"
                          + shut["msa_metadata_id"].astype(str).astype(object)
                          + "_" + msa_file)

                # Fixed slit rows get jwst's fixed slit IDs (SLITID)
                shut_df = pd.DataFrame({
                    "id_msam_msafile": unique.astype(str),
                    "msa_meta_id": shut["msa_metadata_id"].astype(np.int64),
                    "slit_id": msa_slit_ids(shut)})

                # Slitlets containing sources matched to the MSA catalogue
                m = self.matched[cat_rows & (msametfl == msa_file)]
                targets = set(zip(m["msa_metadata_id"].astype(np.int64),
                                  positive_source_ids(m["source_id"])))
                wanted = [m[["ID_1", "RA_1", "DEC_1", "match_method",
                             "id_msam_msafile", "source_id", "RA_2",
                             "DEC_2"]].merge(
                    shut_df.drop_duplicates(), on="id_msam_msafile")]

                cat_m = m

                # Slitlets with input sources on their open shutters, added
                # to the MSA file as sources of their own
                shutter_rows = self.matched["match_method"] == "shutters"
                m = self.matched[shutter_rows & (msametfl == msa_file)]
                m = m.rename(columns={"msa_metadata_id": "msa_meta_id",
                                      "slitlet_id": "slit_id"})
                wanted.append(m[["ID_1", "RA_1", "DEC_1", "match_method",
                                 "msa_meta_id", "slit_id", "source_id",
                                 "RA_2", "DEC_2"]])
                sh_hits = self.shutter_matches_to_add(msa_file, m)
                targets |= set(zip(m["msa_meta_id"].astype(np.int64),
                                   m["source_id"].astype(np.int64)))

                keys = set(zip(*[pd.concat(wanted)[c].astype(np.int64)
                                 for c in ["msa_meta_id", "slit_id"]]))

                # Input sources in the fixed slits, added to the MSA file
                fs_rows = self.matched["match_method"] == "fixed_slit"
                m = self.matched[fs_rows & (msametfl == msa_file)]
                m = m.rename(columns={"msa_metadata_id": "msa_meta_id",
                                      "slitlet_id": "slit_id"})
                wanted.append(m[["ID_1", "RA_1", "DEC_1", "match_method",
                                 "msa_meta_id", "slit_id", "source_id",
                                 "RA_2", "DEC_2"]])
                fs_hits = self.fixed_slit_matches_to_add(msa_file, m)

                wanted = pd.concat(wanted, ignore_index=True)
                wanted = wanted.drop_duplicates(["ID_1", "msa_meta_id",
                                                 "slit_id"])
                wanted["msa_file"] = msa_file

                newcol = fits.Column(name="id_msam_msafile", format="200A",
                                     array=unique.astype(str))

                msam[2] = fits.BinTableHDU.from_columns(
                    fits.ColDefs([newcol]) + msam[2].columns,
                    name="SHUTTER_INFO")

                mask = [k in keys for k in
                        zip(msam[2].data["msa_metadata_id"],
                            msa_slit_ids(msam[2].data))]
                msam[2].data = msam[2].data[np.array(mask, dtype=bool)]

                # Fix virtual object IDs
                msam[2].data["source_id"] = positive_source_ids(
                    msam[2].data["source_id"])

                # Add the input sources on open shutters (noting the
                # dithers in which another source is on their shutter)
                shared = self.add_shutter_sources(msam, sh_hits, msa_file)

                # Make the matched sources the primary source of their
                # slitlets wherever they're in them, with extra level 2
                # passes for slitlets containing several matched sources
                shut = msam[2].data
                passes = assign_primary_sources(
                    shut["msa_metadata_id"], msa_slit_ids(shut),
                    shut["dither_point_index"], shut["source_id"],
                    shut["background"], shut["primary_source"], targets)

                # Find the targets with other sources on or near their
                # shutter in background nods, and optionally leave those
                # nods out of their background, in passes of their own
                clean_passes, restricted, dropped = restrict_backgrounds(
                    passes, shut["msa_metadata_id"], msa_slit_ids(shut),
                    shut["dither_point_index"], shut["source_id"],
                    shut["shutter_quadrant"], shut["shutter_row"],
                    shut["shutter_column"], shut["background"], targets,
                    self.occupied_shutters(msa_file, cat_m),
                    y_in_shutter=shut["estimated_source_in_shutter_y"],
                    clearance=self.contaminated_background_clearance)
                contaminated = self.contaminated_targets(
                    shut, restricted, dropped, targets)
                if self.remove_contaminated_backgrounds:
                    passes = clean_passes
                else:
                    restricted, dropped = [], []

                # Add input sources in the fixed slits, in further passes
                # where they share a fixed slit in a dither
                full = msam[2].data.copy()
                fs_names = {fixed_slit_id(n): n for n in FIXED_SLITS}
                slit_ids = msa_slit_ids(full)
                occupied = {}
                for p, (rows, primary) in enumerate(passes, start=1):
                    fs = rows[(slit_ids[rows] < -100) & primary]
                    occupied[p] = set(zip(
                        full["msa_metadata_id"][fs].astype(int),
                        full["dither_point_index"][fs].astype(int),
                        [fs_names[i] for i in slit_ids[fs]]))

                fs_pass = fixed_slit_passes(fs_hits, occupied)
                fs_hits["pass"] = fs_hits["source_id"].map(fs_pass)
                n_pass = max([len(passes)] + list(fs_pass.values()))
                passes += [(np.array([], int), np.array([], bool))] * (
                    n_pass - len(passes))

                # Then the passes with restricted backgrounds
                backgrounds = {}
                for rows, primary, bkg in restricted:
                    passes.append((rows, primary))
                    backgrounds[len(passes)] = bkg

                self.record_source_dithers(msa_file, full, passes, targets,
                                           fs_hits, shared, contaminated)

                if len(fs_hits):
                    self.add_input_sources(msam, fs_hits, msa_file)

                for p, (rows, primary) in enumerate(passes, start=1):
                    data = full[rows]
                    data["primary_source"] = np.where(primary, "Y", "N")
                    msam[2].data = data

                    add = fs_hits[fs_hits["pass"] == p]
                    if len(add):
                        cols = list(dict.fromkeys(
                            list(data.columns.names) + ["fixed_slit"]))
                        msam[2] = append_table_rows(
                            msam[2], fixed_slit_shutter_rows(add, cols))
                        data = msam[2].data

                    if p == 1:
                        msam.writeto("rate_files/" + msa_file,
                                     overwrite=True)
                        continue

                    if len(data) == 0:
                        continue

                    pass_dir = f"rate_files/pass{p}"
                    os.makedirs(pass_dir, exist_ok=True)
                    msam.writeto(f"{pass_dir}/{msa_file}", overwrite=True)
                    self.extra_l2_passes.setdefault(p, {})[msa_file] = \
                        set(np.unique(data["msa_metadata_id"]).tolist())
                    self.pass_dithers.setdefault(p, {})[msa_file] = set(zip(
                        data["msa_metadata_id"].astype(int).tolist(),
                        data["dither_point_index"].astype(int).tolist()))
                    if p in backgrounds:
                        self.pass_backgrounds.setdefault(p, {})[
                            msa_file] = backgrounds[p]

            slit_cats.append(wanted)

        status = list(self.source_dithers.values())
        counts = {k: sum(bool(v[k]) for v in status)
                  for k in ["shared", "contaminated"]}
        if any(counts.values()):
            action = ("left out of their background subtraction (and "
                      "dithers with no other nods left out)"
                      if self.remove_contaminated_backgrounds else
                      "still used (set remove_contaminated_backgrounds=True "
                      "to leave them out)")
            print(f"\nPiratical: of the matched sources in MSA "
                  f"configurations, {counts['shared']} share their shutter "
                  "with another source in some dithers, and "
                  f"{counts['contaminated']} have other sources on or near "
                  "their shutter in some of their background nods, which "
                  f"are {action}. See the shared_shutter and "
                  "background_potentially_contaminated columns of the "
                  "observations table.")

        # Fixed slit mode exposures: the slits containing input sources in
        # each exposure sequence (see fixed_slit_mode_config)
        m = self.matched[self.matched["match_method"] == "fixed_slit_mode"]
        m = m.rename(columns={"msa_metadata_id": "msa_meta_id",
                              "slitlet_id": "slit_id"})
        m = m[["ID_1", "RA_1", "DEC_1", "match_method", "msa_file",
               "msa_meta_id", "slit_id", "source_id", "RA_2", "DEC_2"]]
        slit_cats.append(m.drop_duplicates(["ID_1", "msa_file", "slit_id"]))

        slit_cat = pd.concat(slit_cats, ignore_index=True)
        slit_cat = slit_cat.rename(columns={"ID_1": "id", "RA_1": "ra",
                                            "DEC_1": "dec"})

        slit_cat = slit_cat.rename(columns={"RA_2": "msa_ra",
                                            "DEC_2": "msa_dec"})

        self.slit_cat = slit_cat[["id", "msa_file", "msa_meta_id", "slit_id",
                                  "ra", "dec", "match_method", "source_id",
                                  "msa_ra", "msa_dec"]].copy()

        self.slit_cat.index = (self.slit_cat["slit_id"].astype(str) + "_"
                               + self.slit_cat["msa_meta_id"].astype(str)
                               + "_" + self.slit_cat["msa_file"].astype(str))
        self.slit_cat["ind"] = self.slit_cat.index.values

    def drop_empty_detectors(self, req_exp):
        """ Removes the detectors of MSA exposures on which none of the
        slits in their cut down MSA files (including those for extra
        level 2 passes) fall from self.uncal_files, so they aren't
        downloaded or reduced (see detector_coverage.predict_detectors).
        """

        passes = getattr(self, "extra_l2_passes", {})
        exp = req_exp.drop_duplicates("fileSetName")

        keep, predictions = set(), {}
        for fileset, msa_file, metid, grating, filt in zip(
                exp["fileSetName"].str.strip(), exp["msametfl"],
                exp["msametid"], exp["grating"], exp["filter-pupil"]):

            msa_file = str(msa_file).strip()
            detectors = None
            if msa_file:  # not fixed slit mode
                key = (msa_file, int(metid), str(grating).strip(),
                       str(filt).strip())
                if key not in predictions:
                    files = ["rate_files/" + msa_file] + [
                        f"rate_files/pass{p}/{msa_file}"
                        for p, configs in sorted(passes.items())
                        if key[1] in configs.get(msa_file, set())]
                    predictions[key] = predict_detectors(
                        files, key[1], key[2], key[3], int(msa_file[2:7]))
                detectors = predictions[key]

            if detectors is None:
                detectors = DETECTORS

            for detector in detectors:
                keep.add(f"{fileset}_{detector.lower()}_uncal.fits")

        n_all = len(self.uncal_files)
        self.uncal_files = [f for f in self.uncal_files if f in keep]
        print(f"\nPiratical: the spectra of the matched slits fall on "
              f"{len(self.uncal_files)} of the {n_all} detector exposures "
              f"(NRS1/NRS2), the others will be skipped. Set "
              f"skip_empty_detectors=False to use them all.\n")

    def fixed_slit_matches_to_add(self, msa_file, matched):
        """ Per dither positions of the input sources in the fixed slits
        of an MSA file to add to it, for the fixed slit matches (rows of
        self.matched, with msa_meta_id and slit_id columns) kept after
        the grating and program cuts. """

        hits = getattr(self, "fixed_slit_hits", None)
        if hits is None or len(matched) == 0:
            return pd.DataFrame(columns=["source_id", "msa_metadata_id",
                                         "dither_point_index", "fixed_slit",
                                         "x_slit", "y_slit", "ra", "dec",
                                         "input_index"])

        keep = set(zip(matched["source_id"].astype(np.int64),
                       matched["msa_meta_id"].astype(np.int64),
                       matched["slit_id"].astype(np.int64)))
        hits = hits[hits["msa_file"] == msa_file]
        mask = [k in keep for k in zip(
            hits["source_id"].astype(np.int64),
            hits["msa_metadata_id"].astype(np.int64),
            [fixed_slit_id(s) for s in hits["fixed_slit"]])]
        return hits[np.array(mask, dtype=bool)].reset_index(drop=True)

    def shutter_matches_to_add(self, msa_file, matched):
        """ Per dither positions of the input sources on open shutters of
        an MSA file to add to it, for the shutter matches (rows of
        self.matched, with msa_meta_id and slit_id columns) kept after
        the grating and program cuts. """

        hits = getattr(self, "shutter_hits", None)
        if hits is None or len(matched) == 0:
            return pd.DataFrame(columns=[
                "source_id", "input_index", "msa_metadata_id",
                "dither_point_index", "shutter_quadrant", "shutter_row",
                "shutter_column", "slitlet_id", "x_in_shutter",
                "y_in_shutter", "ra", "dec"])

        keep = set(zip(matched["source_id"].astype(np.int64),
                       matched["msa_meta_id"].astype(np.int64),
                       matched["slit_id"].astype(np.int64)))
        hits = hits[hits["msa_file"] == msa_file]
        mask = [k in keep for k in zip(hits["source_id"],
                                       hits["msa_metadata_id"],
                                       hits["slitlet_id"])]
        return hits[np.array(mask, dtype=bool)].reset_index(drop=True)

    def add_shutter_sources(self, msam, hits, msa_file):
        """ Add input sources found on open shutters (from
        shutter_matches_to_add) to the SHUTTER_INFO and SOURCE_INFO tables
        of an open (cut down) MSA file, in each dither they're found in: a
        SHUTTER_INFO row copied from the shutter's, with the source's ID
        and position in the shutter.

        Returns the (metadata ID, dither, source ID) of the hits whose
        shutter has another source on it in that dither. """

        if len(hits) == 0:
            return []

        data = msam[2].data
        key_cols = ["msa_metadata_id", "dither_point_index",
                    "shutter_quadrant", "shutter_row", "shutter_column"]
        rows_of = {}
        for i, k in enumerate(zip(*[np.asarray(data[c]).astype(np.int64)
                                    for c in key_cols])):
            rows_of.setdefault(k, []).append(i)

        sid = np.asarray(data["source_id"]).astype(np.int64)
        bkg = _flag(data["background"]) == "Y"

        hit_keys = list(zip(*[hits[c].astype(np.int64) for c in key_cols]))
        n_hits = pd.Series(hit_keys, dtype=object).value_counts().to_dict()

        add, shared = [], []
        for j, k in enumerate(hit_keys):
            idx = rows_of.get(k, [])
            if not idx:
                continue
            other = any(0 < sid[i] < VIRTUAL_ID_OFFSET and not bkg[i]
                        for i in idx)
            if other or n_hits[k] > 1:
                shared.append((int(k[0]), int(k[1]),
                               int(hits["source_id"].iloc[j])))
            add.append((idx[0], j))

        if not add:
            return shared

        h = hits.iloc[[j for _, j in add]]
        rows = {c: np.asarray(data[c])[[i for i, _ in add]].copy()
                for c in data.columns.names}
        rows["source_id"] = h["source_id"].values
        rows["background"] = np.full(len(h), "N")
        rows["primary_source"] = np.full(len(h), "N")
        rows["estimated_source_in_shutter_x"] = h["x_in_shutter"].values
        rows["estimated_source_in_shutter_y"] = h["y_in_shutter"].values
        if "id_msam_msafile" in rows:
            rows["id_msam_msafile"] = [
                f"{s}_{m}_{msa_file}" for s, m in
                zip(h["source_id"], h["msa_metadata_id"])]
        msam[2] = append_table_rows(msam[2], rows)

        self.add_input_sources(msam, h, msa_file)
        return shared

    def occupied_shutters(self, msa_file, cat_matched):
        """ Shutters of an MSA file input sources were found on, by
        (metadata ID, dither, quadrant, row, column), with the source IDs
        they have in the MSA file (their MSA source's for those matched to
        the MSA catalogue, cat_matched, rows of self.matched, otherwise
        their shutter match ID) and their positions in the shutter. """

        hits = getattr(self, "shutter_hits", None)
        if hits is None or len(hits) == 0:
            return {}

        msa_ids = {}
        if "input_index" in cat_matched:
            for i, m, s in zip(cat_matched["input_index"],
                               cat_matched["msa_metadata_id"],
                               cat_matched["source_id"]):
                msa_ids.setdefault((int(m), int(i)), set()).add(int(s))

        hits = hits[hits["msa_file"] == msa_file]
        occupied = {}
        for row in hits.itertuples():
            key = (row.msa_metadata_id, row.dither_point_index,
                   row.shutter_quadrant, row.shutter_row,
                   row.shutter_column)
            ids = msa_ids.get((row.msa_metadata_id, row.input_index),
                              {row.source_id})
            occupied.setdefault(key, {}).update(
                {i: row.y_in_shutter for i in ids})
        return occupied

    def contaminated_targets(self, data, restricted, dropped, targets):
        """ (metadata ID, dither, source ID) of the targets with
        potentially contaminated background nods, from the outputs of
        restrict_backgrounds for SHUTTER_INFO table data. """

        m_all = np.asarray(data["msa_metadata_id"]).astype(int)
        d_all = np.asarray(data["dither_point_index"]).astype(int)
        s_all = np.asarray(data["source_id"]).astype(np.int64)
        out = {(int(m), int(d), int(s)) for m, d, s in dropped}
        for rows, primary, _ in restricted:
            for i in np.asarray(rows)[np.asarray(primary, bool)]:
                if (m_all[i], s_all[i]) in targets:
                    out.add((int(m_all[i]), int(d_all[i]), int(s_all[i])))
        return out

    def record_source_dithers(self, msa_file, data, passes, targets,
                              fs_hits, shared, contaminated):
        """ Record the dithers each matched source of an MSA file is
        reduced in (primary in a pass, or added to a fixed slit), and
        those in which another source shares its shutter (shared) or its
        background nods are potentially contaminated (contaminated, see
        restrict_backgrounds), in self.source_dithers. """

        def entry(m, s):
            return self.source_dithers.setdefault(
                (msa_file, int(m), int(s)),
                {"used": set(), "shared": set(), "contaminated": set()})

        m_all = np.asarray(data["msa_metadata_id"]).astype(int)
        d_all = np.asarray(data["dither_point_index"]).astype(int)
        s_all = np.asarray(data["source_id"]).astype(np.int64)
        for rows, primary in passes:
            for i in np.asarray(rows)[np.asarray(primary, bool)]:
                if (m_all[i], s_all[i]) in targets:
                    entry(m_all[i], s_all[i])["used"].add(d_all[i])

        for row in fs_hits.itertuples():
            entry(row.msa_metadata_id, row.source_id)["used"].add(
                int(row.dither_point_index))

        for m, d, s in shared:
            entry(m, s)["shared"].add(d)
        for m, d, s in contaminated:
            entry(m, s)["contaminated"].add(d)

    def add_input_sources(self, msam, hits, msa_file):
        """ Add input sources (found in fixed slits or on open shutters)
        to the SOURCE_INFO table of an open MSA file, at their input
        catalogue position, with stellarity -1 so they're treated as point
        sources, like fixed slit mode targets. """

        src = msam["SOURCE_INFO"]
        sources = hits.drop_duplicates("source_id")
        clash = np.isin(sources["source_id"].values,
                        np.asarray(src.data["source_id"]).astype(np.int64))
        if np.any(clash):
            raise ValueError(f"Piratical source IDs clash with sources in "
                             f"{msa_file}: {sources['source_id'][clash]}")

        program = int(msa_file[2:7])
        ids = self.catalogue["ID"][sources["input_index"].values]
        rows = {"program": np.full(len(sources), program),
                "source_id": sources["source_id"].values,
                "source_name": [f"{program}_{s}" for s in
                                sources["source_id"]],
                "alias": [str(i)[:31] for i in ids],
                "ra": sources["ra"].values, "dec": sources["dec"].values,
                "preimage_id": np.full(len(sources), "piratical"),
                "stellarity": np.full(len(sources), -1.)}
        rows = {c: v for c, v in rows.items() if c in src.columns.names}
        idx = msam.index_of("SOURCE_INFO")
        msam[idx] = append_table_rows(src, rows)

    def run_pipeline(self, pull_files=True, run_l1=True, run_l2=True,
                     run_l3=True, run_post_pipeline=True):

        if pull_files:
            self.pull_uncal_or_rate_files()
        if run_l1:
            self.run_l1_pipeline()
        if run_l2:
            self.run_l2_pipeline()
        if run_l3:
            self.run_l3_pipeline()
        if run_post_pipeline:
            self.post_pipeline_analysis()

    def pull_uncal_or_rate_files(self):

        # Download uncal (or rate) files for each exposure
        for i in range(len(self.uncal_files)):

            if not self.skip_l1_pipeline:
                filename = self.uncal_files[i]
                out_dir = "uncal_files"
                file_type = "uncal"

            else:
                filename = self.uncal_files[i][:-10] + "rate.fits"
                out_dir = "rate_files"
                file_type = "rate"

            if os.path.exists(os.path.join(out_dir, filename)):
                continue

            print("Downloading", file_type, "file", i + 1, "of",
                  len(self.uncal_files))

            download_mast_file(filename, out_dir)

    def run_l1_pipeline(self):

        msa_files = self.req_msa_files

        for msa_file in msa_files:
            shutil.copy(os.path.join(cache.msa_dir(), msa_file),
                        "uncal_files/" + msa_file)

        if self.skip_l1_pipeline:
            return

        print("\nPiratical: running level 1 pipeline...\n")

        for i in range(len(self.uncal_files)):

            file = self.uncal_files[i]

            if (os.path.exists("rate_files/" + file[:-10] + "rate.fits")
                    and not self.force_rerun_l1):
                continue

            if not os.path.exists("uncal_files/" + file):
                print("Missing uncal file, skipping:", file)
                continue

            print(i+1, "of", len(self.uncal_files), file)

            pipe = Detector1Pipeline()

            pipe.save_results = True
            pipe.output_dir = "./rate_files"
            pipe.output_file = file[:-11]

            pipe.jump.expand_large_events = True
            pipe.jump.maximum_cores = "all"

            pipe.clean_flicker_noise.skip = False
            pipe.clean_flicker_noise.fit_method = 'median'
            pipe.clean_flicker_noise.mask_science_regions = True
            pipe.clean_flicker_noise.background_method = None
            pipe.clean_flicker_noise.n_sigma = 2

            pipe.ramp_fit.maximum_cores = "all"

            with quiet_pipeline_logs():
                pipe.run("uncal_files/" + file)

            remove_files("rate_files/*rateints.fits")

    def run_l2_pipeline(self):

        # Download level 2 association files
        l2_asn_files = self.req_l2_asn_files

        print("\nPiratical: downloading level 2 association files...\n")

        available, failed = [], []
        for l2_asn_file in l2_asn_files:
            if download_mast_file(l2_asn_file, "rate_files", progress=False):
                available.append(l2_asn_file)
            else:
                failed.append(l2_asn_file)

        # Association files are renamed when MAST reprocesses a program, so
        # look up the current ones for any that weren't found
        if failed:
            for l2_asn_file in self.current_l2_asn_files(failed):
                if (l2_asn_file not in available
                        and download_mast_file(l2_asn_file, "rate_files",
                                               progress=False)):
                    available.append(l2_asn_file)

        # Only the detectors being reduced
        available = [f for f in available if self.l2_asn_wanted(f)]

        # Load up association files, plus those for extra passes over
        # exposures with several matched sources in one slitlet
        asc2_list = ["rate_files/" + file for file in available]

        for f in self.uncal_files:
            remove_files(f"cal_files/{f[:-11]}_p[0-9]*_*.fits")
        asc2_list += self.extra_l2_associations(available)

        print("\nPiratical: running level 2 pipeline...\n")

        # Run level 2 pipeline
        for i in range(len(asc2_list)):
            with warnings.catch_warnings(), quiet_pipeline_logs():
                warnings.simplefilter("ignore")
                print(i+1, "of", len(asc2_list),
                      os.path.relpath(asc2_list[i], "rate_files"))
                spec2 = Spec2Pipeline()
                spec2.save_results = True
                spec2.output_dir = "cal_files"

                try:
                    spec2.run(asc2_list[i])
                except jwst.assign_wcs.util.NoDataOnDetectorError:
                    pass

        # remove s2d and x1d files from the cal_files directory
        for f in self.uncal_files:
            for suffix in ["s2d.fits", "x1d.fits"]:
                remove_files(f"cal_files/{f[:-10]}{suffix}")
                remove_files(f"cal_files/{f[:-11]}_p[0-9]*_{suffix}")

    def l2_asn_wanted(self, asn_file):
        """ Whether a level 2 association file in rate_files is for one
        of the detector exposures in self.uncal_files (an association
        has one science exposure). """

        with open("rate_files/" + asn_file) as f:
            members = [m for p in json.load(f).get("products", [])
                       for m in p.get("members", [])]

        wanted = {f[:-len("_uncal.fits")] for f in self.uncal_files}
        science = [m["expname"] for m in members
                   if m["exptype"] == "science"]
        return not science or any(
            re.sub(r"_(uncal|rate)\.fits$", "", os.path.basename(e))
            in wanted for e in science)

    def current_l2_asn_files(self, failed):
        """ Current names on MAST of the level 2 association files for the
        exposures (and detectors) in self.uncal_files whose association
        files in the exposure table (failed) couldn't be downloaded,
        usually because MAST has reprocessed them since the table was
        made. """

        exp = self.all_exp[self.all_exp["asntable"].isin(failed)]
        file_set_names = exp["fileSetName"].str.strip().unique()
        if len(file_set_names) == 0:
            return []

        print(f"\nPiratical: {len(failed)} level 2 association files from "
              "the cached exposure table are no longer on MAST (the data "
              "have probably been reprocessed since it was made, run with "
              "force_mast_update=True to update it). Looking up the "
              "current ones...\n")

        current = get_current_l2_asn_files(file_set_names)
        if current is None or len(current) == 0:
            print("Piratical: couldn't find current level 2 association "
                  "files, these exposures will be skipped.")
            return []

        # Only the detectors being reduced
        wanted = {f[:-len("_uncal.fits")] for f in self.uncal_files}
        keys = (current["fileSetName"] + "_"
                + current["detector"].str.lower())
        new = current.loc[keys.isin(wanted), "asntable"]
        return [f for f in dict.fromkeys(new) if f not in failed]

    def extra_l2_associations(self, l2_asn_files):
        """ Level 2 associations for the extra passes made over exposures
        whose MSA configuration has several matched sources in one
        slitlet (see msa_geometry.assign_primary_sources), or sources
        whose background must leave out some nods (see
        msa_geometry.restrict_backgrounds). Pass n uses the MSA file in
        rate_files/pass<n>, in which the n-th source of each such slitlet
        is primary, and makes cal files named <exposure>_p<n>_cal.fits.
        Exposures (dither points, from the PATT_NUM header keyword, as
        jwst uses) with no slits in a pass are skipped, and passes with
        restricted backgrounds only keep the background members from the
        dither points allowed. """

        passes = getattr(self, "extra_l2_passes", {})
        if not passes:
            return []

        exp = self.all_exp.drop_duplicates("fileSetName")
        exp_config = dict(zip(exp["fileSetName"].str.strip(),
                              zip(exp["msametfl"].str.strip(),
                                  exp["msametid"].astype(int))))

        asn_list = []
        for p, configs in sorted(passes.items()):
            pass_dir = f"rate_files/pass{p}"
            remove_files(f"{pass_dir}/*_asn.json")

            for asn_file in l2_asn_files:
                with open("rate_files/" + asn_file) as f:
                    asn = json.load(f)

                product = asn["products"][0]
                science = [m["expname"] for m in product["members"]
                           if m["exptype"] == "science"]
                if not science:
                    continue
                msa_file, metid = exp_config.get(
                    "_".join(science[0].split("_")[:3]), (None, None))
                if metid not in configs.get(msa_file, set()):
                    continue

                dither = self.pattern_number(science[0])
                dithers = getattr(self, "pass_dithers", {}).get(
                    p, {}).get(msa_file)
                if (dither is not None and dithers is not None
                        and (metid, dither) not in dithers):
                    continue

                bkg = getattr(self, "pass_backgrounds", {}).get(
                    p, {}).get(msa_file, {}).get((metid, dither))
                if bkg is not None:
                    product["members"] = [
                        m for m in product["members"]
                        if m["exptype"] != "background"
                        or self.pattern_number(m["expname"]) in bkg]

                # The pass directory holds the pass's MSA file, which jwst
                # looks for next to the association, and links to the
                # exposures
                for m in product["members"]:
                    src = os.path.abspath("rate_files/" + m["expname"])
                    dst = os.path.join(pass_dir, m["expname"])
                    if os.path.exists(src) and not os.path.lexists(dst):
                        os.symlink(src, dst)

                product["name"] = product["name"] + f"_p{p}"
                out = os.path.join(pass_dir, asn_file)
                with open(out, "w") as f:
                    json.dump(asn, f, indent=1)
                asn_list.append(out)

        return asn_list

    def pattern_number(self, expname):
        """ Dither point (PATT_NUM) of an exposure in rate_files, None if
        the file can't be read. """

        if not hasattr(self, "_pattern_numbers"):
            self._pattern_numbers = {}
        if expname not in self._pattern_numbers:
            try:
                n = fits.getheader("rate_files/" + os.path.basename(
                    expname)).get("PATT_NUM")
                n = None if n is None else int(n)
            except OSError:
                n = None
            self._pattern_numbers[expname] = n
        return self._pattern_numbers[expname]

    def run_l3_pipeline(self, delete_existing_outputs=False):

        if delete_existing_outputs:
            for folder in ["s2d_files", "x1d_files", "plots"]:
                remove_files(folder + "/*")

        # Load up list of level 2b products - Not all cal files will have
        # been made in the previous step, so find the ones that do exist
        existing_cal_files = set(glob.glob("cal_files/*_cal.fits"))
        cal_files = []
        for i in self.uncal_files:
            cal_files.append("cal_files/" + i[:-10] + "cal.fits")
            # Extra level 2 passes (see extra_l2_associations)
            cal_files += sorted(glob.glob(f"cal_files/{i[:-11]}_p[0-9]*_cal.fits"))
        cal_files = [f for f in dict.fromkeys(cal_files)
                     if f in existing_cal_files]

        # Look up the grating and filter for each exposure
        exp_info = self.all_exp.drop_duplicates(subset="fileSetName")
        exp_info = dict(zip(exp_info["fileSetName"].str.strip(),
                            zip(exp_info["grating"], exp_info["filter-pupil"])))

        # Group cal files by visit (e.g. jw01234001001) + grating + filter
        groups = {}
        for cal_file in cal_files:
            name = os.path.basename(cal_file).split("_")
            visit = name[0]
            grating, filt = exp_info["_".join(name[:3])]
            key = visit + "_" + grating_label(grating, filt)
            groups.setdefault(key, []).append(os.path.basename(cal_file))

        if getattr(self, "combine_observations", True):
            groups = self.combine_observation_groups(groups)

        # Make level 3 association files
        remove_files("cal_files/*_spec3_asn.json")

        self.l3_components = {}
        for key, members in groups.items():
            self.l3_components[key] = self.unify_cal_sources(members)

            asn = {"asn_type": "spec3",
                   "asn_pool": "piratical",
                   "products": [{"name": key + "_{source_id}",
                                 "members": [{"expname": m,
                                              "exptype": "science"}
                                             for m in members]}]}

            with open("cal_files/" + key + "_spec3_asn.json", "w") as f:
                json.dump(asn, f, indent=1)

        print("\nPiratical: running level 3 pipeline...\n")

        # Load up L3 association files
        asc3_list = sorted(glob.glob("cal_files/*_spec3_asn.json"))

        # Run level 3 pipeline
        self.l3_output_s2d_files = []
        s2d_sources = []
        for i in range(len(asc3_list)):
            with warnings.catch_warnings(), quiet_pipeline_logs():
                warnings.simplefilter("ignore")
                print(i+1, "of", len(asc3_list), os.path.basename(asc3_list[i]))
                Spec3Pipeline.call(asc3_list[i], input_dir="cal_files",
                                   output_dir="s2d_files", save_results=True)

            s2d_files = glob.glob("s2d_files/jw*_s2d.fits")
            group = os.path.basename(asc3_list[i])[:-len("_spec3_asn.json")]

            for file in s2d_files:
                sources = self.s2d_input_sources(
                    file, self.l3_components.get(group, {}))

                if len(sources):
                    visit, label = os.path.basename(file).split("_")[:2]

                    for src in sources.itertuples():
                        s2d_out_name = self.unique_s2d_name(
                            f"s2d_files/{str(src.id).strip()}_{label}_"
                            + f"{visit}_s2d.fits")

                        shutil.copy(file, s2d_out_name)
                        self.l3_output_s2d_files.append(s2d_out_name)
                        s2d_sources.append({
                            "s2d_file": os.path.basename(s2d_out_name),
                            "id": src.id, "ra": src.ra, "dec": src.dec,
                            "match_method": src.match_method,
                            "msa_ra": src.msa_ra, "msa_dec": src.msa_dec})

                os.remove(file)

            for suffix in ["crf", "x1d", "cal"]:
                remove_files(f"s2d_files/*{suffix}.fits")

        # Record which input source each s2d file is for, keeping entries
        # for s2d files from previous runs which weren't remade this time
        s2d_sources = pd.DataFrame(s2d_sources, columns=[
            "s2d_file", "id", "ra", "dec", "match_method", "msa_ra",
            "msa_dec"])
        if os.path.exists(S2D_SOURCES_FILE):
            old = pd.read_csv(S2D_SOURCES_FILE)
            old = old[~old["s2d_file"].isin(s2d_sources["s2d_file"])]
            s2d_sources = pd.concat([old, s2d_sources], ignore_index=True)
        s2d_sources.to_csv(S2D_SOURCES_FILE, index=False)

    def unify_cal_sources(self, cal_files):
        """ Give the slits of each slitlet in a level 3 group with real
        sources of the same type the same source (see
        msa_geometry.unify_slit_sources), editing the cal files
        where needed, so the level 3 pipeline makes one product per slitlet
        even if its primary source changes between dithers. Slitlets are
        identified by (pass, MSA file, metadata ID, slitlet ID), where pass
        is the level 2 pass (see extra_l2_associations).

        Returns a dict of source name -> slitlets given that source. """

        slits, fs_slits = [], []
        for cal_file in cal_files:
            name = os.path.basename(cal_file)
            n_pass = re.search(r"_p(\d+)_cal\.fits$", name)
            n_pass = int(n_pass.group(1)) if n_pass else 1

            try:
                hdul = fits.open("cal_files/" + name)
            except OSError:
                continue

            with hdul:
                fs_mode = (str(hdul[0].header.get("EXP_TYPE", "")).strip()
                           == "NRS_FIXEDSLIT")
                if fs_mode:
                    msa_file, metid = fixed_slit_mode_config(name), 0
                else:
                    msa_file = str(hdul[0].header.get("MSAMETFL",
                                                      "")).strip()
                    metid = int(hdul[0].header.get("MSAMETID", -1))

                for ext in hdul[1:]:
                    if ext.name != "SCI":
                        continue
                    h = ext.header
                    slit_id = cal_slit_id(h)
                    if slit_id is None:
                        continue
                    if fs_mode:
                        # Fixed slit mode slits have no source names, but
                        # each slit has its own source ID
                        fs_slits.append((fs_mode_source_name(h),
                                         (n_pass, msa_file, metid, slit_id)))
                        continue
                    slits.append({
                        "file": name, "slitlet_id": slit_id,
                        "key": (n_pass, msa_file, metid, slit_id),
                        "name": str(h.get("SRCNAME", "")),
                        "sid": int(h.get("SOURCEID", -1)),
                        "alias": str(h.get("SRCALIAS", "")),
                        "type": str(h.get("SRCTYPE", ""))})

        components = {}
        for name, key in fs_slits:
            components.setdefault(name, set()).add(key)

        if not slits:
            return components

        cat = self.slit_cat[self.slit_cat["match_method"].isin(
            SOURCE_ID_METHODS)]
        targets = set(zip(cat["msa_file"], cat["msa_meta_id"].astype(int),
                          cat["source_id"].astype(int)))

        chosen = unify_slit_sources(
            [s["key"] for s in slits], [s["name"] for s in slits],
            [s["sid"] for s in slits], [s["alias"] for s in slits],
            [s["type"] for s in slits], targets)

        # Edit cal files where a slit's source changes
        changes = {}
        for s, new in zip(slits, chosen):
            if new != (s["name"], s["sid"], s["alias"]):
                changes.setdefault(s["file"], {})[s["slitlet_id"]] = new

        for name, file_changes in changes.items():
            path = "cal_files/" + name
            with datamodels.open(path) as model:
                for slit in model.slits:
                    slit_id = cal_slit_id(slit)
                    if slit_id in file_changes:
                        (slit.source_name, slit.source_id,
                         slit.source_alias) = file_changes[slit_id]
                model.save(path + ".tmp.fits")
            os.replace(path + ".tmp.fits", path)

        for s, (name, sid, alias) in zip(slits, chosen):
            components.setdefault(name, set()).add(s["key"])

        return components

    def s2d_input_sources(self, s2d_file, components):
        """ Input catalogue sources an s2d file from the level 3 pipeline is
        for, using the slitlets that went into it (from unify_cal_sources):
        sources matched to the MSA catalogue (or added to the fixed slits)
        whose MSA source is the s2d's source in one of those MSA
        configurations, and sources found on the
        open shutters of one of those slitlets (in the first level 2 pass,
        so they get one product per slitlet). """

        with fits.open(s2d_file) as hdul:
            name = str(hdul[1].header.get("SRCNAME", ""))
            if str(hdul[0].header.get("EXP_TYPE", "")) == "NRS_FIXEDSLIT":
                name = fs_mode_source_name(hdul[1].header)
            sid = int(hdul[1].header.get("SOURCEID", -1))
            slit_key = (str(cal_slit_id(hdul[1].header)) + "_"
                        + str(hdul[0].header.get("MSAMETID", 0)) + "_"
                        + str(hdul[0].header.get("MSAMETFL", "")).strip())

        keys = components.get(name)
        if not keys:
            # Fall back on the slitlet of the first exposure
            if slit_key in self.slit_cat.index:
                return self.slit_cat.loc[[slit_key]].drop_duplicates("id")
            return self.slit_cat.iloc[:0]

        cat = self.slit_cat
        configs = {(k[1], k[2]) for k in keys}
        slitlets = {(k[1], k[2], k[3]) for k in keys if k[0] == 1}

        config = list(zip(cat["msa_file"], cat["msa_meta_id"].astype(int)))
        slitlet = list(zip(cat["msa_file"], cat["msa_meta_id"].astype(int),
                           cat["slit_id"].astype(int)))

        catalogue = (cat["match_method"].isin(SOURCE_ID_METHODS).values
                     & (cat["source_id"].astype(int) == sid).values
                     & np.array([c in configs for c in config], dtype=bool))
        shutters = (cat["match_method"].isin(SLIT_METHODS).values
                    & np.array([s in slitlets for s in slitlet], dtype=bool))

        return cat[catalogue | shutters].drop_duplicates("id")

    def config_exptimes(self, matched):
        """ Exposure time of the source of each row of matched in its MSA
        configuration (or fixed slit mode exposure sequence): the total
        exposure time of the configuration's exposures, times the fraction
        of its dither points (nods) the source is reduced in (see
        source_dither_flags). Also returns the number of dither points
        (exposures for fixed slit mode) the source is reduced in, NaN
        where unknown. """

        exp = self.all_exp.drop_duplicates(subset="fileSetName")
        configs = exp["msa_file_met_id"].astype(str).str.strip().values
        total = exp["exptime"].astype(float).groupby(configs).sum()
        n_exp = pd.Series(configs).value_counts()

        # Dither points of each configuration, and those of each MSA source
        msa_dithers = {}

        def dithers(msa_file, metid):
            if (msa_file, metid) not in msa_dithers:
                path = os.path.join(cache.msa_dir(), msa_file)
                if not os.path.exists(path):
                    return None
                shut, _ = read_msa_tables(path)
                shut["source_id"] = positive_source_ids(shut["source_id"])
                for m, sh in shut.groupby("msa_metadata_id"):
                    msa_dithers[(msa_file, int(m))] = (
                        sh["dither_point_index"].nunique(),
                        sh.groupby("source_id")["dither_point_index"]
                        .nunique())
            return msa_dithers.get((msa_file, metid))

        n_dithers = (matched["n_dithers"] if "n_dithers" in matched
                     else pd.Series(np.nan, index=matched.index))
        used = getattr(self, "source_dithers", {})
        out = np.zeros(len(matched))
        n_used = np.full(len(matched), np.nan)
        for i, (config, method, msa_file, metid, source_id, n_in) in \
                enumerate(zip(matched["msa_file_met_id"].astype(str)
                              .str.strip(), matched["match_method"],
                              matched["msa_file"].astype(str).str.strip(),
                              matched["msa_metadata_id"],
                              matched["source_id"], n_dithers)):

            n_total = None
            if method == "fixed_slit_mode":
                n_total = n_exp.get(config)
            else:
                d = dithers(msa_file, int(metid))
                if d is not None:
                    n_total = d[0]
                    if method == "catalogue":
                        n_in = d[1].get(int(source_id), np.nan)
                key = (msa_file, int(metid), int(source_id))
                if key in used:
                    n_in = len(used[key]["used"])

            frac = 1.
            if np.isfinite(n_in) and n_in >= 0:
                n_used[i] = min(n_in, n_total) if n_total else n_in
                if n_total:
                    frac = min(n_in/n_total, 1.)
            out[i] = total.get(config, 0.)*frac

        return out, n_used

    def no_sky_subtraction(self, matched):
        """ Whether each row of matched is in an MSA configuration (or
        fixed slit mode exposure sequence) with only one exposure in its
        grating/filter, so its level 2 association has no other nods for
        background subtraction and its spectrum isn't sky subtracted. """

        exp = self.all_exp.drop_duplicates(subset="fileSetName")

        def keys(df):
            return (df["msa_file_met_id"].astype(str).str.strip() + "|"
                    + df["grating"].astype(str).str.strip() + "|"
                    + df["filter-pupil"].astype(str).str.strip())

        n_exp = keys(exp).value_counts()
        n = keys(matched).map(n_exp)
        return (n == 1).values

    def source_dither_flags(self, matched):
        """ Whether the source of each row of matched has another source
        on its shutter (shared_shutter) or potentially contaminated
        background nods (background_potentially_contaminated) in any
        dither of its MSA configuration, and whether it's reduced in any
        dither at all (see cut_down_msa_files). """

        status = getattr(self, "source_dithers", {})
        flags = {k: np.zeros(len(matched), dtype=bool) for k in
                 ["shared_shutter", "background_potentially_contaminated"]}
        reduced = np.ones(len(matched), dtype=bool)
        for i, key in enumerate(zip(
                matched["msa_file"].astype(str).str.strip(),
                matched["msa_metadata_id"], matched["source_id"])):
            if key[0] in ("", "nan") or not np.isfinite(float(key[1])):
                continue
            st = status.get((key[0], int(key[1]), int(key[2])))
            if st is None:
                continue
            flags["shared_shutter"][i] = bool(st["shared"])
            flags["background_potentially_contaminated"][i] = bool(
                st["contaminated"])
            reduced[i] = bool(st["used"])
        return flags, reduced

    def find_observation_groups(self, req_exp):
        """ Decide which observations (visit + grating/filter) of the
        exposures in req_exp level 3 should combine, e.g. one pointing
        split across several observations. See
        msa_geometry.combinable_observation_groups for the checks made,
        which use the cut down MSA files in rate_files. Returns a dict
        mapping the key of each observation in a group of two or more
        (e.g. jw01234001001_G140M) to the sorted keys of its group. """

        if "msametfl" not in req_exp.columns:
            return {}

        exp = req_exp.drop_duplicates("fileSetName")

        # Only observations with the same grating/filter can be combined,
        # and fixed slit mode observations (no MSA file) aren't combined
        by_label = {}
        for fileset, msa_file, grating, filt in zip(
                exp["fileSetName"].astype(str).str.strip(), exp["msametfl"],
                exp["grating"], exp["filter-pupil"]):
            msa_file = str(msa_file).strip()
            if not msa_file or msa_file == "nan":
                continue
            label = grating_label(grating, filt)
            key = fileset.split("_")[0] + "_" + label
            by_label.setdefault(label, {}).setdefault(key, set()).add(
                msa_file)

        obs_groups = {}
        for label, observations in by_label.items():
            if len(observations) < 2:
                continue
            observations = {k: sorted(v)
                            for k, v in sorted(observations.items())}
            for group in combinable_observation_groups(
                    observations, kept_dir="rate_files"):
                if len(group) > 1:
                    for k in group:
                        obs_groups[k] = sorted(group)

        return obs_groups

    def combine_observation_groups(self, groups):
        """ Merge level 3 groups (one per visit and grating/filter) of
        observations which can be combined, as decided by
        find_observation_groups when the pipeline was set up (or now, for
        pipelines without that record). Merged groups are named by their
        visits joined with "+". """

        obs_groups = getattr(self, "observation_groups", None)
        if obs_groups is None:
            exp_names = {"_".join(m.split("_")[:3])
                         for members in groups.values() for m in members}
            req_exp = self.all_exp[self.all_exp["fileSetName"].astype(str)
                                   .str.strip().isin(exp_names)]
            obs_groups = self.find_observation_groups(req_exp)

        merged = {}
        for key, members in groups.items():
            visit_keys = [k for k in obs_groups.get(key, [key])
                          if k in groups]
            new_key = ("+".join(k.split("_", 1)[0] for k in visit_keys)
                       + "_" + key.split("_", 1)[1])
            merged.setdefault(new_key, []).extend(members)

        return {k: sorted(v) for k, v in merged.items()}

    def unique_s2d_name(self, s2d_out_name):
        """ Outputs from previous runs are overwritten, but if two products
        from this run would get the same name (e.g. one input source matched
        to two MSA sources in the same visit) add a _2, _3 etc suffix. """

        k = 2
        test_out_name = s2d_out_name
        while test_out_name in self.l3_output_s2d_files:
            test_out_name = s2d_out_name.replace("_s2d.fits",
                                                 "_" + str(k) + "_s2d.fits")
            k += 1

        return test_out_name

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
