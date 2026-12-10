""" Constants and helper functions shared by the piratical_pipeline mixins. """

import glob
import os
import logging
import contextlib

from astropy.io import fits
from .fixed_slits import fixed_slit_id, FIXED_SLIT_NUMS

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
