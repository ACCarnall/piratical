import numpy as np
import glob
import json
import os
import shutil
import logging
import contextlib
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

from .plot_cutout import plot_cutout
from .plot_spectrum import plot_spectrum
from .extract_1d import extract_1d
from .query_nirspec_archive import (get_nirspec_archival_exposures,
                                    get_nirspec_archival_objects,
                                    download_mast_file, decode_bytes,
                                    positive_source_ids)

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
        Forces the code to re-query MAST for exposures and re-download
        MSA files rather than using previously saved versions.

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

    match_radius : float, optional
        Radius within which to match input catalogue sources to NIRSpec
        sources in arcseconds. Default value is 0.2 arcsec.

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
                 force_rerun_l2=True, force_rerun_l3=True):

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

        folders = ["msa_files", "uncal_files", "rate_files", "cal_files",
                   "s2d_files", "x1d_files", "plots"]

        for folder in folders:
            os.makedirs(folder, exist_ok=True)

        self.all_exp = get_nirspec_archival_exposures(
            force_mast_update=force_mast_update)

        self.all_obj = get_nirspec_archival_objects(
            force_mast_update=force_mast_update, all_exp=self.all_exp)

        self.get_input_catalogue_matches()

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
        self.req_msa_files = list(dict.fromkeys(req_exp["msametfl"].values))
        self.req_l2_asn_files = list(dict.fromkeys(req_exp["asntable"].values))

        self.cut_down_msa_files()

    def get_input_catalogue_matches(self):

        # Match with exposure table to find exposures object is in
        cat = self.catalogue.to_pandas()
        cat = cat.rename(columns={"ID": "ID_1", "RA": "RA_1", "DEC": "DEC_1"})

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

        if len(matched) == 0:
            raise Exception("No NIRSpec MSA observations found within "
                            + f"{self.match_radius} arcsec of any input "
                            + "catalogue source.")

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

        self.matched = decode_bytes(matched)

        matched = self.matched.copy()

        # Make catalogue to save for user detailing each s2d file to be made
        filebase = self.matched["fileSetName"].astype(str).str.split("_")

        matched["unique"] = (self.matched["source_id"].astype(str).values
                             + "_" + filebase.str[0].values + "_"
                             + self.matched["grating"].astype(str).values)

        matched = matched.drop_duplicates(subset="unique")

        out_cat_name = (os.path.basename(self.catalogue_name)
                        .replace(".fits", "") + "_nirspec_observations.fits")

        # Calculate exptimes for each observation, probably needs more testing
        exp_filebase = self.all_exp["fileSetName"].str.split("_").str[0]
        exptimes = np.zeros(len(matched))
        for i in range(len(matched)):
            filebase = matched["fileSetName"].str.split("_").str[0].values[i]
            grating = matched["grating"].values[i]

            m1 = (exp_filebase == filebase)
            m2 = (self.all_exp["grating"] == grating)

            exp = self.all_exp[m1 & m2].drop_duplicates(subset="fileSetName")

            exptimes[i] = exp["exptime"].sum()

        matched["exptime"] = exptimes
        matched["filebase"] = matched["fileSetName"].str.split("_").str[0]
        cols_to_remove = ["msametfl", "asntable", "unique", "msa_file_met_id",
                          "msa_metadata_id", "msa_file", "fileSetName",
                          "source_id"]

        # Get rid of duplicate rows when multiple msa file sources match
        # the same input catalogue source in the same set of exposures
        matched = matched.drop_duplicates(["ID_1", "grating", "filebase"])

        matched = matched.drop(columns=cols_to_remove)
        Table.from_pandas(matched).write(out_cat_name, overwrite=True)

        # Code to make cutouts showing slit locations
        if self.make_cutouts:
            object_list = np.unique(matched["ID_1"].values)

            if self.cutout_bg_path is None:
                raise ValueError("Must provide cutout_bg_path if "
                                 + "make_cutouts=True")

            os.makedirs("cutouts", exist_ok=True)

            for ID in object_list:
                obj_match = self.matched[self.matched["ID_1"] == ID]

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

                msa_paths = ["msa_files/" + path
                             for path in obj_match["msa_file"].tolist()]
                msa_metadata_ids = obj_match["msa_metadata_id"].tolist()
                plot_cutout(ID, self.catalogue, self.cutout_bg_path, msa_paths,
                            msa_metadata_ids)

        print("\nPiratical: table of NIRSpec observations for input catalogue "
              + "has been saved to", out_cat_name, "To download and reduce "
              + "the corresponding data, execute the run_pipeline() method.\n")

    def cut_down_msa_files(self):
        """ Removes unnecessary slits from MSA files and copies them over to
        the rate_files directory. Also generates the slit_cat which gives the
        input catalogue ID corresponding to each slit in the MSA files. """

        msa_files = self.req_msa_files

        input_ids = []
        input_msa_files = []
        input_msa_meta_ids = []
        input_slit_ids = []

        self.matched["id_msam_msafile"] = (
            self.matched["source_id"].astype(str).values + "_"
            + self.matched["msa_metadata_id"].astype(str).values
            + "_" + self.matched["msametfl"].values)

        for i in range(len(msa_files)):

            # Chop the msa files down to just the slitlets we want
            with fits.open("msa_files/" + msa_files[i]) as msam:
                shut = msam[2].data

                source_ids = positive_source_ids(shut["source_id"])

                unique = (source_ids.astype(str).astype(object) + "_"
                          + shut["msa_metadata_id"].astype(str).astype(object)
                          + "_" + msa_files[i])

                newcol = fits.Column(name="id_msam_msafile", format="200A",
                                     array=unique.astype(str))

                msam[2] = fits.BinTableHDU.from_columns(
                    fits.ColDefs([newcol]) + msam[2].columns,
                    name="SHUTTER_INFO")

                mask = np.isin(msam[2].data["id_msam_msafile"],
                               self.matched["id_msam_msafile"].values)

                slit_ids = np.unique(msam[2].data["slitlet_id"][mask])
                mask2 = np.isin(msam[2].data["slitlet_id"], slit_ids)
                msam[2].data = msam[2].data[mask2]

                # Fix virtual object IDs
                msam[2].data["source_id"] = positive_source_ids(
                    msam[2].data["source_id"])

                shut = msam[2].data
                msametid = shut["msa_metadata_id"]

                for slit_id in slit_ids:
                    for metid in np.unique(msametid):

                        # Mask for this msa meta id within this slit
                        s_mask = ((shut["slitlet_id"] == slit_id)
                                  & (msametid == metid))

                        g_mask = np.isin(self.matched["id_msam_msafile"].values,
                                         shut["id_msam_msafile"][s_mask])

                        in_ids = np.unique(self.matched["ID_1"].values[g_mask])

                        for in_id in in_ids:
                            input_ids.append(in_id)
                            input_msa_files.append(msa_files[i])
                            input_msa_meta_ids.append(metid)
                            input_slit_ids.append(slit_id)

                msam.writeto("rate_files/" + msa_files[i], overwrite=True)

        self.slit_cat = pd.DataFrame({"id": input_ids,
                                      "msa_file": input_msa_files,
                                      "msa_meta_id": input_msa_meta_ids,
                                      "slit_id": input_slit_ids})

        self.slit_cat.index = (self.slit_cat["slit_id"].astype(str) + "_"
                               + self.slit_cat["msa_meta_id"].astype(str)
                               + "_" + self.slit_cat["msa_file"].astype(str))
        self.slit_cat["ind"] = self.slit_cat.index.values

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
            shutil.copy("msa_files/" + msa_file, "uncal_files/" + msa_file)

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

        available = []
        for l2_asn_file in l2_asn_files:
            if download_mast_file(l2_asn_file, "rate_files"):
                available.append(l2_asn_file)

        print("\nPiratical: running level 2 pipeline...\n")

        # Load up association files
        asc2_list = ["rate_files/" + file for file in available]

        # Run level 2 pipeline
        for i in range(len(asc2_list)):
            with warnings.catch_warnings(), quiet_pipeline_logs():
                warnings.simplefilter("ignore")
                print(i+1, "of", len(asc2_list), os.path.basename(asc2_list[i]))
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
                path = f"cal_files/{f[:-10]}{suffix}"
                if os.path.isfile(path):
                    os.remove(path)

    def run_l3_pipeline(self, delete_existing_outputs=False):

        if delete_existing_outputs:
            for folder in ["s2d_files", "x1d_files", "plots"]:
                remove_files(folder + "/*")

        # Load up list of level 2b products - Not all cal files will have
        # been made in the previous step, so find the ones that do exist
        existing_cal_files = set(glob.glob("cal_files/*_cal.fits"))
        cal_files = ["cal_files/" + i[:-10] + "cal.fits"
                     for i in self.uncal_files]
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

        # Make level 3 association files
        remove_files("cal_files/*_spec3_asn.json")

        for key, members in groups.items():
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
        for i in range(len(asc3_list)):
            with warnings.catch_warnings(), quiet_pipeline_logs():
                warnings.simplefilter("ignore")
                print(i+1, "of", len(asc3_list), os.path.basename(asc3_list[i]))
                Spec3Pipeline.call(asc3_list[i], input_dir="cal_files",
                                   output_dir="s2d_files", save_results=True)

            s2d_files = glob.glob("s2d_files/jw*_s2d.fits")

            for file in s2d_files:
                with fits.open(file) as hdul:
                    ind = (str(hdul[1].header["SLITID"]) + "_"
                           + str(hdul[0].header["MSAMETID"]) + "_"
                           + str(hdul[0].header["MSAMETFL"]))

                if ind in self.slit_cat.index:
                    input_ids = np.unique(self.slit_cat.loc[[ind], "id"])
                    visit, label = os.path.basename(file).split("_")[:2]

                    for input_id in input_ids:
                        s2d_out_name = self.unique_s2d_name(
                            f"s2d_files/{str(input_id).strip()}_{label}_"
                            + f"{visit}_s2d.fits")

                        shutil.copy(file, s2d_out_name)
                        self.l3_output_s2d_files.append(s2d_out_name)

                os.remove(file)

            for suffix in ["crf", "x1d", "cal"]:
                remove_files(f"s2d_files/*{suffix}.fits")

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
                self.extract_1d(s2d_file)
                self.make_plot(s2d_file)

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
