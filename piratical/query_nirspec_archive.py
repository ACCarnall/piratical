import numpy as np
import os
import logging as log
import pandas as pd
import datetime

from astropy.table import Table
from mastquery import jwst as jwst_mq
from astropy.time import Time

# disable INFO level pipeline logs to be printed
log.disable(log.INFO)
log.basicConfig(level=50)

def get_nirspec_archival_exposures(force_mast_update=False):
    """
    Pulls all public NIRSpec MSA exposures from MAST and saves the catalogue to
    a fits file.
    """


    if os.path.exists("NIRSpec_all_exposures.fits") and not force_mast_update:
        print("\nPiratical: NIRSpec_all_exposures.fits exists, skipping MAST \
              query. To pull new MAST obs set force_mast_update=True.")

    else:
        print("\nPiratical: querying MAST for all NIRSpec exposures...")

        # Controls what's printed to terminal whilst the query is running

        # Set up query params
        filters = []
        filters += jwst_mq.make_query_filter('productLevel', values=['2b'])
        filters += jwst_mq.make_query_filter('exp_type', text='NRS_MSASPEC')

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
        Table.from_pandas(res).write("NIRSpec_all_exposures.fits",
                                        overwrite=True)

    all_exp = Table.read("NIRSpec_all_exposures.fits").to_pandas()

    for col in all_exp.columns:
        if all_exp[col].dtype == "object":
            all_exp[col] = all_exp[col].str.decode("utf-8")

    return all_exp

def get_nirspec_archival_objects(force_mast_update=False):
    """
    Pulls all public NIRSpec MSA files from MAST, then merges the object tables
    to produce a catalogue of all unique sources observed by NIRSpec in public
    MSA programmes.
    """

    if not os.path.exists("msa_files"):
        os.mkdir("msa_files")

    all_exp = get_nirspec_archival_exposures(force_mast_update=force_mast_update)

    if (os.path.exists("NIRSpec_all_objects.fits")
        and not force_mast_update):
        print("\nPiratical: NIRSpec_all_objects.fits \
                exists, skipping MSA download. To re-process MSA files \
                set force_mast_update=True.")

        all_obj = Table.read("NIRSpec_all_objects.fits")
        all_obj = all_obj.to_pandas()

    else:
        # Get list of unique msa metafiles
        msa_files = all_exp["msametfl"]
        msa_files = msa_files.drop_duplicates().values

        print("\nPiratical: downloading MSA files from MAST...\n")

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
            # Object table though? Shutter coords in shutter table? No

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
        all_exp = Table.read("NIRSpec_all_exposures.fits").to_pandas()
        all_exp["msa_file_met_id"] = all_exp["msa_file_met_id"].astype("str")
        all_obj = pd.merge(msametfl_table, all_exp, left_on="msa_file_met_id",
                            right_on="msa_file_met_id", how="inner")

        all_obj["unique"] = (all_obj["source_id"].astype(str) + "_"
                            + all_obj["msa_file_met_id"].astype(str))

        all_obj.drop_duplicates(subset="unique", inplace=True)

        # Cut back to key columns and save to file
        all_obj = all_obj[["source_id", "program", "ra", "dec",
                           "msa_metadata_id", "msa_file", "fileSetName",
                           "grating", "title", "proposal_pi", "filter-pupil",
                           "msa_file_met_id", "msametfl", "asntable"]]

        tosave = Table.from_pandas(all_obj)
        tosave.write("NIRSpec_all_objects.fits",
                        overwrite=True)

    return all_obj
