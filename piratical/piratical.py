import numpy as np
import glob
import os
import logging as log
import pandas as pd
import jwst
import datetime
import warnings

from astropy.io import fits
from astropy.table import Table
import astropy.units as u
from astropy.coordinates import SkyCoord
from mastquery import jwst as jwst_mq
from astropy.time import Time

from jwst.pipeline import Detector1Pipeline
from jwst.pipeline import Spec2Pipeline
from jwst.pipeline import Spec3Pipeline

from .plot_cutout import plot_cutout
from .plot_spectrum import plot_spectrum
from .extract_1d import extract_1d

# disable INFO level pipeline logs to be printed
log.disable(log.INFO)
log.basicConfig(level=50)


class piratical_pipeline:
    """
    Code to return reduced version of all NIRSpec MSA data for an input
    source catalogue.

    Parameters
    ----------
    catalogue : str or astropy Table or pandas DataFrame
        Catalogue of sources to search for NIRSpec MSA data on. Must have
        columns ID, RA, DEC at minimum.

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

    def __init__(self, catalogue_name, force_mast_update=False,
                 skip_l1_pipeline=False, gratings="all", programs="all",
                 match_radius=0.2, make_cutouts=False, cutout_bg_path=None,
                 cutout_programs="all", force_rerun_l1=False,
                 force_rerun_l2=True, force_rerun_l3=True):

        self.skip_l1_pipeline = skip_l1_pipeline
        self.force_mast_update = force_mast_update
        self.catalogue_name = catalogue_name
        self.gratings = gratings
        self.programs = programs
        self.match_radius = match_radius
        self.make_cutouts = make_cutouts
        self.cutout_bg_path = cutout_bg_path
        self.cutout_programs = cutout_programs
        self.force_rerun_l1 = force_rerun_l1
        self.force_rerun_l2 = force_rerun_l2
        self.force_rerun_l3 = force_rerun_l3
        self.catalogue = Table.read(self.catalogue_name)

        lowercase_cols = self.catalogue.to_pandas().columns.str.lower()

        key_cols = ["id", "ra", "dec"]
        if not np.all([k in lowercase_cols for k in key_cols]):
            raise ValueError("Input catalogue must have ID, RA, DEC columns")

        # Change id col to ID for later matching, same for ra and dec
        if ("id" in self.catalogue.columns
            and "ID" not in self.catalogue.columns):
            self.catalogue.rename_column("id", "ID")

        if ("ra" in self.catalogue.columns
            and "RA" not in self.catalogue.columns):
            self.catalogue.rename_column("ra", "RA")

        if ("dec" in self.catalogue.columns
            and "DEC" not in self.catalogue.columns):
            self.catalogue.rename_column("dec", "DEC")

        if force_mast_update:
            os.system("rm all_exposures.fits "
                      + "NIRSpec_all_observations_all_objects.fits")

        folders = ["msa_files", "uncal_files", "rate_files", "cal_files",
                   "s2d_files", "x1d_files", "plots"]

        for folder in folders:
            if not os.path.exists(folder):
                os.mkdir(folder)

        self.get_all_exposures()
        self.pull_msa_files()
        self.get_input_catalogue_matches()

        # Figure out what uncal/rate, msa and l2_asn files are needed
        mask = np.isin(self.all_exp["msa_file_met_id"].str.strip().values,
                       self.matched["msa_file_met_id"].str.strip().values)

        fileset = self.all_exp[mask]["fileSetName"]

        self.uncal_files = []
        self.req_msa_files = []
        self.req_l2_asn_files = []
        for i in range(np.sum(mask)):
            self.uncal_files.append(fileset.values[i].strip()
                                    + "_nrs1_uncal.fits")
            self.uncal_files.append(fileset.values[i].strip()
                                    + "_nrs2_uncal.fits")

        self.req_msa_files = self.all_exp[mask]["msametfl"]
        self.req_msa_files = self.req_msa_files.values

        self.req_l2_asn_files = self.all_exp[mask]["asntable"]
        self.req_l2_asn_files = self.req_l2_asn_files.values

        # Drop duplicates
        self.uncal_files = list(dict.fromkeys(self.uncal_files))
        self.req_msa_files = list(dict.fromkeys(self.req_msa_files))
        self.req_l2_asn_files = list(dict.fromkeys(self.req_l2_asn_files))

    def get_all_exposures(self):

        # Don't remake the nirspec exposures catalogue if it exists
        if os.path.exists("all_exposures.fits"):
            print("\nPiratical: all_exposures.fits exists, skipping MAST "
                  + "query. To pull new MAST obs set force_mast_update=True.")

            self.all_exp = Table.read("all_exposures.fits").to_pandas()

            for col in self.all_exp.columns:
                if self.all_exp[col].dtype == "object":
                    self.all_exp[col] = self.all_exp[col].str.decode("utf-8")

            return

        print("\nPiratical: querying MAST for all NIRSpec exposures...")

        # Controls what's printed to terminal whilst the query is running

        # Set up query params
        filters = []
        filters += jwst_mq.make_query_filter('productLevel', values=['2b'])
        filters += jwst_mq.make_query_filter('exp_type', text='NRS_MSASPEC')

        # Extra example filters
        """
        # Just guided exposures
        filters += jwst_mq.make_query_filter('pcs_mode', values=['FINEGUIDE'])

        filters += jwst_mq.make_program_filter([3543])
        filters += jwst_mq.make_query_filter('filename',
                                             text='%_[cr]a%[le].fits')
        filters += jwst_mq.make_query_filter('expstart',
                                             range=[59744.5, 59764.5])
        """

        # Run query with mastquery
        res = jwst_mq.query_all_jwst(filters=filters, columns='*').to_pandas()

        # Drop files that have not yet been publicly released
        now = datetime.datetime.now(datetime.timezone.utc)
        mjd = Time(now, scale='utc').mjd
        res = res.groupby(res["t_obs_release"] < mjd).get_group(True)

        # Cut to a sensible number of columns, the whole table is huge
        res = res[["fileSetName", "msametfl", "msametid", "grating", "title",
                   "proposal_pi", "filter-pupil", "asntable", "exptime"]]
        res.reset_index(drop=True, inplace=True)

        # Create joined column of msametfl + msa meta id for later merge
        res["msa_file_met_id"] = (res["msametfl"] + "_"
                                  + res["msametid"].astype(str))

        # Save to file and load again to make formatting identical
        Table.from_pandas(res).write("all_exposures.fits",
                                     overwrite=True)

        res = Table.read("all_exposures.fits").to_pandas()

        self.all_exp = res

        for col in self.all_exp.columns:
            if self.all_exp[col].dtype == "object":
                self.all_exp[col] = self.all_exp[col].str.decode("utf-8")

    def pull_msa_files(self):

        if os.path.exists("NIRSpec_all_observations_all_objects.fits"):
            print("\nPiratical: NIRSpec_all_observations_all_objects.fits "
                  + "exists, skipping MSA download. To re-process MSA files "
                  + "set force_mast_update=True.")
            return

        # Get list of unique msa metafiles
        msa_files = self.all_exp["msametfl"]
        msa_files = msa_files.drop_duplicates().values

        print("\nDownloading MSA files from MAST...\n")

        # Pull all msa metafiles from MAST
        for i in range(len(msa_files)):

            if os.path.exists("msa_files/" + msa_files[i]):
                continue

            print("Downloading metafile", i + 1, "of", len(msa_files))

            os.system("curl -H --globoff --location-trusted -f --progress-bar "
                      + "--output ./msa_files/" + msa_files[i]
                      + " https://mast.stsci.edu/api/v0.1/Download/file"
                      + "?uri=mast:JWST/product/" + msa_files[i])

        msa_files = ["msa_files/" + file for file in msa_files]

        print("\nPiratical: processing MSA files...\n")

        # Merge all msa files to one catalogue
        matched_tables = []
        for i in range(len(msa_files)):
            print("Merging msa file", str(i + 1), "of", str(len(msa_files)))

            # This next bit is maybe unnecessarily complicated?
            # could maybe just pull the info from the shutter table
            # ignoring the object table? Object coords are only in
            # Object table though? hutter coords in shutter table?

            # Read in the objects table
            file = Table.read(msa_files[i], hdu=3)
            file = file.to_pandas()

            # Add column containing msa file name object came from
            file["msa_file"] = msa_files[i].split("/")[-1]

            # Read in the shutter table
            shut_file = Table.read(msa_files[i], hdu=2).to_pandas()

            # Create unique id for each source in each msa config
            source_id_meta_id = (shut_file["source_id"].astype(str) + "_"
                                 + shut_file["msa_metadata_id"].astype(str))

            shut_file["source_id_meta_id"] = source_id_meta_id

            # Create table containing each object in each msa config
            col_list = ["source_id_meta_id"]
            unique_shut_file = shut_file.drop_duplicates(subset=col_list)

            unique_shut_file = unique_shut_file[["source_id",
                                                 "msa_metadata_id"]]

            # Match object and shutter tables to find which objects
            # are observed in which msa config
            matched_table = pd.merge(file, shut_file, left_on="source_id",
                                     right_on="source_id", how="inner")

            # rename and cut down columns
            matched_table = matched_table[["source_id", "program", "ra", "dec",
                                           "msa_metadata_id", "msa_file"]]
            matched_tables.append(matched_table)

        # concatenate all tables
        msametfl_table = pd.concat(matched_tables)

        # Unique ID for each source + msa config to merge with exp table
        msa_file_met_id = (msametfl_table["msa_file"].astype(str) + "_"
                           + msametfl_table["msa_metadata_id"].astype(str))

        msametfl_table["msa_file_met_id"] = msa_file_met_id

        # Merge table of objects+meta ids with table of exposures
        all_exp = Table.read("all_exposures.fits").to_pandas()
        all_exp["msa_file_met_id"] = all_exp["msa_file_met_id"].astype("str")
        final = pd.merge(msametfl_table, all_exp, left_on="msa_file_met_id",
                         right_on="msa_file_met_id", how="inner")

        final["unique"] = (final["source_id"].astype(str) + "_"
                           + final["msa_file_met_id"].astype(str))

        final.drop_duplicates(subset="unique", inplace=True)

        # Cut back to key columns and save to file
        final = final[["source_id", "program", "ra", "dec", "msa_metadata_id",
                       "msa_file", "fileSetName", "grating", "title",
                       "proposal_pi", "filter-pupil", "msa_file_met_id",
                       "msametfl", "asntable"]]

        tosave = Table.from_pandas(final)
        tosave.write("NIRSpec_all_observations_all_objects.fits",
                     overwrite=True)

        self.all_obs = final

    def get_input_catalogue_matches(self):

        # Match with exposure table to find exposures object is in
        cat = self.catalogue
        cat.rename_column("ID", "ID_1")
        cat.rename_column("RA", "RA_1")
        cat.rename_column("DEC", "DEC_1")
        cat = cat.to_pandas()

        all_obj = Table.read('NIRSpec_all_observations_all_objects.fits')
        all_obj.rename_column("ra", "RA_2")
        all_obj.rename_column("dec", "DEC_2")
        all_obj = all_obj.to_pandas()

        pos_cat = SkyCoord(ra=np.array(cat['RA_1'])*u.degree,
                           dec=np.array(cat['DEC_1'])*u.degree)

        pos_all_obj = SkyCoord(ra=np.array(all_obj['RA_2'])*u.degree,
                               dec=np.array(all_obj['DEC_2'])*u.degree)

        search = pos_all_obj.search_around_sky(pos_cat,
                                               self.match_radius*u.arcsec)
        idx_cat, idx_obj, d2d, d3d = search

        # tile input catalogue according to its repeating indices in idx_cat
        cat_dupe = cat.iloc[idx_cat, :].copy()

        # select from the all obj catalogue according to the idx_obj order
        all_obj_dupe = all_obj.iloc[idx_obj, :]

        # merge the two
        matched = pd.concat([cat_dupe.reset_index(drop=True),
                             all_obj_dupe.reset_index(drop=True)], axis=1)

        if self.gratings != "all":
            grating_mask = np.isin(matched["grating"].astype('str'),
                                   self.gratings)
            if np.any(grating_mask):
                matched = matched.groupby(grating_mask).get_group(True)
            else:
                raise Exception("No observations found for the desired "
                                + f"grating(s): {self.gratings}")

        if self.programs != "all":
            program_mask = np.isin(matched["program"].astype('str'),
                                   self.programs)
            if np.any(program_mask):
                matched = matched.groupby(program_mask).get_group(True)
            else:
                raise Exception("No observations found for the desired "
                                + f"program(s): {self.programs}")

        # Change virtual sources (negative id) to positive
        virtual_mask = (matched["source_id"].values < 0)
        matched["source_id"] = np.abs(matched["source_id"])
        matched.loc[virtual_mask, "source_id"] += 1000000

        self.matched = matched

        for col in self.matched.columns:
            if self.matched[col].dtype == "object":
                self.matched[col] = self.matched[col].str.decode("utf-8")

        matched = matched.copy()
        # Make catalogue to save for user detailing each s2d file to be made
        filebase = self.matched["fileSetName"].astype(str).str.split("_")
        matched["unique"] = (self.matched["source_id"].astype(str).values
                             + "_" + filebase.str[0].values + "_"
                             + self.matched["grating"].astype(str).values)

        matched.drop_duplicates(subset="unique", inplace=True)
        out_cat_name = (self.catalogue_name.replace(".fits", "")
                        + "_nirspec_observations.fits")

        # Calculate exptimes for each observation, probably needs more testing
        exptimes = np.zeros(len(matched))
        for i in range(len(matched)):
            filebase = matched["fileSetName"].str.split("_").str[0].values[i]
            grating = matched["grating"].values[i]

            m1 = (self.all_exp["fileSetName"].str.split("_").str[0]
                  == filebase)
            m2 = (self.all_exp["grating"] == grating)

            exp = self.all_exp[m1 & m2].drop_duplicates(subset="fileSetName")

            exptime = exp["exptime"].sum()
            exptimes[i] = exptime

        matched["exptime"] = exptimes
        matched["filebase"] = matched["fileSetName"].str.split("_").str[0]
        cols_to_remove = ["msametfl", "asntable", "unique", #"msa_file_met_id",
                          "msa_metadata_id", "msa_file", "fileSetName"] #, "source_id"]

        # Get rid of duplicate rows when multiple msa file sources match
        # the same input catalogue source in the same set of exposures
        matched.drop_duplicates(["ID_1", "grating", "filebase"], inplace=True)
        matched.drop(columns=cols_to_remove, inplace=True)
        Table.from_pandas(matched).write(out_cat_name, overwrite=True)

        # Code to make cutouts showing slit locations
        if self.make_cutouts:
            object_list = np.unique(matched["ID_1"].values)

            if self.cutout_bg_path is None:
                raise ValueError("Must provide cutout_bg_path if "
                                 + "make_cutouts=True")

            if not os.path.exists("cutouts"):
                os.mkdir("cutouts")

            for ID in object_list:
                id_mask = (self.matched["ID_1"] == ID)

                try:
                    obj_match = self.matched.groupby(id_mask).get_group(True)
                except KeyError:
                    continue

                if self.cutout_programs != "all":
                    program_mask = np.isin(obj_match["program"].astype('str'),
                                           self.cutout_programs)
                    if np.any(program_mask):
                        obj_group = obj_match.groupby(program_mask)
                        obj_match = obj_group.get_group(True)
                    else:
                        print(f"No observations found for object {ID} in the "
                               + f"desired program(s): {self.cutout_programs},"
                               + " skipping cutout.")
                        continue

                msa_paths = obj_match["msa_file"].tolist()
                msa_paths = ["msa_files/" + path for path in msa_paths]
                msa_metadata_ids = obj_match["msa_metadata_id"].tolist()
                plot_cutout(ID, self.catalogue, self.cutout_bg_path, msa_paths,
                            msa_metadata_ids)

        print("\nPiratical: table of NIRSpec observations for input catalogue "
              + "has been saved to", out_cat_name, "To download and reduce "
              + "the corresponding data, execute the run_pipeline() method.\n")

    def run_pipeline(self, pull_files:bool=True, run_l1:bool=True, run_l2:bool=True, run_l3:bool=True, run_post_pipeline:bool=True):

        if pull_files: self.pull_uncal_or_rate_files()
        if run_l1: self.run_l1_pipeline()
        if run_l2: self.run_l2_pipeline()
        if run_l3: self.run_l3_pipeline()
        if run_post_pipeline: self.post_pipeline_analysis()

    def pull_uncal_or_rate_files(self):

        # Download uncal files for each exposure
        for i in range(len(self.uncal_files)):

            if not self.skip_l1_pipeline:
                if os.path.exists("uncal_files/" + self.uncal_files[i]):
                    continue

                print("Downloading uncal file", i + 1, "of",
                      len(self.uncal_files))

                os.system("curl -H --globoff --location-trusted -f "
                          + "--progress-bar --output ./uncal_files/"
                          + self.uncal_files[i]
                          + " https://mast.stsci.edu/api/v0.1/Download/file"
                          + "?uri=mast:JWST/product/" + self.uncal_files[i])

            else:
                if os.path.exists("rate_files/" + self.uncal_files[i][:-10]
                                  + "rate.fits"):
                    continue

                print("Downloading rate file", i + 1, "of",
                      len(self.uncal_files))

                os.system("curl -H --globoff --location-trusted -f "
                          + "--progress-bar --output ./rate_files/"
                          + self.uncal_files[i][:-10] + "rate.fits"
                          + " https://mast.stsci.edu/api/v0.1/Download/file"
                          + "?uri=mast:JWST/product/"
                          + self.uncal_files[i][:-10] + "rate.fits")

    def run_l1_pipeline(self):

        msa_files = self.req_msa_files

        for i in range(len(msa_files)):
            os.system("cp msa_files/" + msa_files[i] + " uncal_files/"
                      + msa_files[i])

        if self.skip_l1_pipeline:
            return

        print("\nPiratical: running level 1 pipeline...\n")

        for i in range(len(self.uncal_files)):

            file = self.uncal_files[i]

            if (os.path.exists("rate_files/" + file[:-10] + "rate.fits")
                and not self.force_rerun_l1):
                continue

            print(i+1, "of", len(self.uncal_files), file)

            pipe = Detector1Pipeline()

            pipe.save_results = True
            pipe.output_dir = "./rate_files"
            pipe.output_file = file[:-11]

            pipe.jump.expand_large_events = True
            pipe.jump.max_cores = 16

            pipe.clean_flicker_noise.skip = False
            pipe.clean_flicker_noise.fit_method = 'median'
            pipe.clean_flicker_noise.mask_science_regions = True
            pipe.clean_flicker_noise.background_method = None
            pipe.clean_flicker_noise.n_sigma = 2

            pipe.ramp_fit.maximum_cores = "all"

            pipe.run("uncal_files/" + file)

            os.system("rm rate_files/*rateints.fits")

    def run_l2_pipeline(self):

        # Download level 2 association files
        l2_asn_files = self.req_l2_asn_files

        print("\nPiratical: downloading level 2 association files...\n")

        for l2_asn_file in l2_asn_files:

            if os.path.exists("rate_files/" + l2_asn_file):
                continue

            os.system("curl -H --globoff --location-trusted -f --progress-bar "
                      + "--output ./rate_files/" + l2_asn_file
                      + " https://mast.stsci.edu/api/v0.1/Download/file"
                      + "?uri=mast:JWST/product/" + l2_asn_file)

        msa_files = self.req_msa_files

        for i in range(len(msa_files)):

            # Chop the msa files down to just the slitlets we want
            msam = fits.open("msa_files/" + msa_files[i])
            shut = Table.read("msa_files/" + msa_files[i], hdu=2)
            shut_pd = shut.to_pandas()

            virtual_mask = (shut_pd["source_id"] < 0)
            shut_pd["source_id"] = np.abs(shut_pd["source_id"])
            shut_pd.loc[virtual_mask, "source_id"] += 1000000

            unique = (shut_pd["source_id"].astype(str).values
                      + "_" + shut_pd["msa_metadata_id"].astype(str).values
                      + "_" + msa_files[i])
            newcol = fits.Column(name="id_msam_msafile", format="50A",
                                 array=(unique))

            msam[2] = fits.BinTableHDU.from_columns(newcol + msam[2].columns,
                                                    name="SHUTTER_INFO")

            unique = (self.matched["source_id"].astype(str).values + "_"
                      + self.matched["msa_metadata_id"].astype(str).values
                      + "_" + self.matched["msametfl"].values)
            self.matched["id_msam_msafile"] = unique

            mask = np.isin(msam[2].data["id_msam_msafile"],
                           self.matched["id_msam_msafile"].values)

            slit_ids = np.unique(msam[2].data["slitlet_id"][mask])
            mask2 = np.isin(msam[2].data["slitlet_id"], slit_ids)
            msam[2].data = msam[2].data[mask2]

            # Fix virtual object IDs
            virtual_mask = (msam[2].data["source_id"] < 0)
            msam[2].data["source_id"] = np.abs(msam[2].data["source_id"])
            msam[2].data["source_id"][virtual_mask] += 1000000

            # This bit of code sets the primary sources in the msa metafile
            # which controls output file names
            #if msa_files[i] == "jw04233001001_01_msa.fits":
            #    test = True
            #else:
            #    test = False

            for slit_id in slit_ids:
                # Mask for this slit
                s_mask = (msam[2].data["slitlet_id"] == slit_id)
                msametid = msam[2].data["msa_metadata_id"]

                for metid in np.unique(msametid):
                    s_mask = (msam[2].data["slitlet_id"] == slit_id)

                    #if test:
                    #    print(metid)

                    # Mask for this msa meta id within this slit
                    s_mask = s_mask & (msametid == metid)

                    g_mask = np.isin(msam[2].data["id_msam_msafile"],
                                     self.matched["id_msam_msafile"].values)
                    g_mask = g_mask & s_mask
                    good_id = msam[2].data["source_id"][np.argmax(g_mask)]

                    dpi = msam[2].data["dither_point_index"]

                    for d in np.unique(dpi):

                        # Mask for this dither point index within this slit
                        d_mask = (dpi == d) & s_mask

                        if np.sum(d_mask) == 0:
                            continue

                        p_mask = (msam[2].data["primary_source"] == "Y")
                        p_mask = p_mask & d_mask

                        source_ids = msam[2].data["source_id"]
                        g_mask = (source_ids == good_id)
                        g_mask = g_mask & d_mask

                        #if test:
                        #    print(metid, d)
                        #    print(good_id)
                        #    print(np.c_[source_ids[d_mask],msam[2].data["primary_source"][d_mask], msam[2].data["background"][d_mask]])

                        if np.all(g_mask == p_mask):
                            continue

                        else:
                            msam[2].data["source_id"][p_mask] = good_id

                        """
                        # (specifically for RUBIES?) If more than one shutter
                        # is labelled with good_id, pick the one with a value
                        # for estimated_source_in_shutter_x
                        if np.sum(g_mask[d_mask]) > 1:
                            g_mask_best = np.argmax(g_mask & d_mask & (msam[2].data["estimated_source_in_shutter_x"] > 0))
                            print(g_mask_best)
                            g_mask = np.zeros_like(g_mask).astype(bool)
                            g_mask[g_mask_best] = True

                        if test:
                            print(g_mask[d_mask])

                        # Swap the primary source to the one with good_id
                        msam[2].data["primary_source"][d_mask & g_mask] = "Y"
                        msam[2].data["primary_source"][d_mask & ~g_mask] = "N"
                        #msam[2].data["background"][d_mask & g_mask] = "N"
                        #msam[2].data["background"][d_mask & ~g_mask] = "Y"

                        if test:
                            print(metid, d)
                            print(good_id)
                            print(np.c_[source_ids[d_mask], msam[2].data["primary_source"][d_mask], msam[2].data["background"][d_mask]])
                        """
            msam.writeto("rate_files/" + msa_files[i], overwrite=True)

        print("\nPiratical: running level 2 pipeline...\n")

        # Load up association files
        asc2_list = ["rate_files/" + file for file in l2_asn_files]

        # Run level 2 pipeline
        for i in range(len(asc2_list)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                print(i+1, "of", len(asc2_list), asc2_list[i].split("/")[1])
                spec2 = Spec2Pipeline()
                spec2.save_results = True
                spec2.output_dir = "cal_files"

                try:
                    spec2.run(asc2_list[i])
                except jwst.assign_wcs.util.NoDataOnDetectorError:
                    pass

        # remove s2d and x1d files from the cal_files directory
        for f in self.uncal_files:
            if os.path.isfile(f"cal_files/{f[:-10]}s2d.fits"):
                os.system(f"rm cal_files/{f[:-10]}s2d.fits")
            if os.path.isfile(f"cal_files/{f[:-10]}x1d.fits"):
                os.system(f"rm cal_files/{f[:-10]}x1d.fits")

    def run_l3_pipeline(self, delete_existing_outputs=True):

        if delete_existing_outputs:
            os.system("rm -r s2d_files/* x1d_files/* plots/*")

        # Load up list of level 2b products - Not all cal files will have
        #  been made in the previous step, so find the ones that do exist
        existing_cal_files = glob.glob("cal_files/*_cal.fits")
        parent_cal_files = ["cal_files/" + i[:-10] + "cal.fits"
                            for i in self.uncal_files]
        cal_files = list(set(parent_cal_files) & set(existing_cal_files))

        # Find unique datasets to run level 3 pipeline on
        sep = pd.Series(cal_files).str.split("_")

        cal_files_base = sep.str[0] + "_" + sep.str[1]

        self.all_exp.index = self.all_exp["fileSetName"].values

        for i in range(len(cal_files_base)):
            base = cal_files[i].split("/")[1]
            base = (base.split("_")[0] + "_" + base.split("_")[1] + "_"
                    + base.split("_")[2])

            grating = self.all_exp.loc[base, "grating"].values[0]

            cal_files_base[i] += "_" + grating

        unique = cal_files_base.drop_duplicates().values

        # Make level 3 association files
        os.system("rm cal_files/*_spec3_asn.json")

        for i in range(len(unique)):
            mask = np.isin(cal_files_base, unique[i])

            if os.path.exists(unique[i] + "_spec3_asn.json"):
                os.system("rm " + unique[i] + "_spec3_asn.json")

            f = open(unique[i] + "_spec3_asn.json", "w")
            f.write('{"asn_type": "spec3",\n')
            f.write('"asn_pool": "flubflubflub",\n')
            f.write('"products": [\n')
            f.write('{"name": "' + unique[i] + '_{source_id}",\n')
            f.write('"members": [\n')
            for j in range(np.sum(mask)-1):
                f.write('{"expname": "'
                        + np.array(cal_files)[mask][j].split("/")[1]
                        + '", "exptype": "science"},\n')
            f.write('{"expname": "'
                    + np.array(cal_files)[mask][-1].split("/")[1]
                    + '", "exptype": "science"}]}]}\n')
            f.close()

        print("\nPiratical: running level 3 pipeline...\n")

        # Load up L3 association files
        asc3_list = glob.glob("cal_files/*_spec3_asn.json")

        # Run level 3 pipeline
        self.l3_output_s2d_files = []
        for i in range(len(asc3_list)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                print(i+1, "of", len(asc3_list), asc3_list[i].split("/")[1])
                Spec3Pipeline.call(asc3_list[i], input_dir="cal_files",
                                   output_dir="s2d_files", save_results=True)

            # Rename output s2d files and delete junk outputs
            for k in range(len(self.matched)):

                filebase = self.matched["fileSetName"].values[k].split("_")[0]

                f = glob.glob("s2d_files/" + filebase + "_"
                              + self.matched["grating"].iloc[k] + "*"
                              + self.matched["source_id"].iloc[k].astype(str)
                              + "_s2d.fits")

                if len(f) == 1:

                    if isinstance(self.matched["ID_1"].iloc[k], str):
                        ID = self.matched["ID_1"].iloc[k]
                    else:
                        ID = self.matched["ID_1"].iloc[k].astype(str)

                    s2d_name = ("s2d_files/" + ID
                                + "_" + self.matched["grating"].iloc[k] + "_"
                                + filebase + "_s2d.fits")

                    if os.path.exists(s2d_name):
                        j = 2
                        while True:
                            trial_s2d_name = s2d_name.replace("_s2d.fits",
                                                              "_" + str(j)
                                                              + "_s2d.fits")
                            if not os.path.exists(trial_s2d_name):
                                break
                            j += 1

                        s2d_name = trial_s2d_name

                    os.system("mv " + f[0] + " " + s2d_name)

                    # append to the list of reduced s2d files
                    self.l3_output_s2d_files.append(s2d_name)

            os.system("rm s2d_files/*crf.fits s2d_files/*x1d.fits"
                      + " s2d_files/*cal.fits")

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

        for s2d_file in s2d_file_list:

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.spec1d, self.result, self.profile = extract_1d(s2d_file)
                plot_spectrum(s2d_file, self.spec1d, self.result, self.profile)
