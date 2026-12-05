import os
import datetime
import warnings

import numpy as np
import pandas as pd
import requests

from astropy.table import Table
from astropy.time import Time

__all__ = ["get_nirspec_archival_exposures", "get_nirspec_archival_objects",
           "merge_msa_files", "download_mast_file", "decode_bytes",
           "positive_source_ids", "VIRTUAL_ID_OFFSET"]

MAST_DOWNLOAD_URL = "https://mast.stsci.edu/api/v0.1/Download/file"

# Virtual (negative) MSA source IDs are mapped to abs(id) + VIRTUAL_ID_OFFSET.
# Real source IDs in the archive go up to ~1.5e8, so 1e9 avoids collisions
# whilst still fitting in the int32 source_id column of the MSA files.
VIRTUAL_ID_OFFSET = 10**9


def positive_source_ids(source_ids):
    """ Map virtual (negative) MSA source IDs to positive values. """
    source_ids = np.asarray(source_ids).astype(np.int64)
    virtual = source_ids < 0
    out = np.abs(source_ids)
    out[virtual] += VIRTUAL_ID_OFFSET

    if np.any(out[~virtual] >= VIRTUAL_ID_OFFSET):
        warnings.warn("Source IDs >= VIRTUAL_ID_OFFSET found, these may "
                      "collide with remapped virtual source IDs.")

    return out


def decode_bytes(df):
    """ Decode any bytes values in object columns of a DataFrame to str,
    leaving values which are already str (or anything else) untouched. """

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = [v.decode("utf-8") if isinstance(v, bytes) else v
                       for v in df[col]]

    return df


def download_mast_file(filename, out_dir, timeout=60):
    """ Download a JWST product from MAST to out_dir/filename.

    The file is written to a temporary .part file which is only renamed once
    the download completes, so interrupted downloads are never mistaken for
    complete files. Returns True on success, False (with a warning) on
    failure. Files that already exist are not re-downloaded. """

    out_path = os.path.join(out_dir, filename)

    if os.path.exists(out_path):
        return True

    part_path = out_path + ".part"

    try:
        with requests.get(MAST_DOWNLOAD_URL,
                          params={"uri": "mast:JWST/product/" + filename},
                          stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(part_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=2**20):
                    f.write(chunk)

    except (requests.RequestException, OSError) as err:
        warnings.warn(f"Piratical: failed to download {filename}: {err}")
        if os.path.exists(part_path):
            os.remove(part_path)
        return False

    os.replace(part_path, out_path)
    return True


def get_nirspec_archival_exposures(force_mast_update=False):
    """
    Pulls all public NIRSpec MSA exposures from MAST and saves the catalogue to
    a fits file.
    """

    if os.path.exists("NIRSpec_all_exposures.fits") and not force_mast_update:
        print("\nPiratical: NIRSpec_all_exposures.fits exists, skipping MAST "
              "query. To pull new MAST obs set force_mast_update=True.")

    else:
        from mastquery import jwst as jwst_mq

        print("\nPiratical: querying MAST for all NIRSpec exposures...")

        # Set up query params
        filters = []
        filters += jwst_mq.make_query_filter('productLevel', values=['2b'])
        filters += jwst_mq.make_query_filter('exp_type', text='NRS_MSASPEC')

        # Run query with mastquery
        res = jwst_mq.query_all_jwst(filters=filters, columns='*').to_pandas()

        # Drop files that have not yet been publicly released
        now = datetime.datetime.now(datetime.timezone.utc)
        mjd = Time(now, scale='utc').mjd
        res = res[res["t_obs_release"] < mjd]

        # Cut to a sensible number of columns, the whole table is huge
        res = res[["fileSetName", "msametfl", "msametid", "grating", "title",
                   "proposal_pi", "filter-pupil", "asntable", "exptime"]]
        res = res.reset_index(drop=True)

        # Create joined column of msametfl + msa meta id for later merge
        res["msa_file_met_id"] = (res["msametfl"] + "_"
                                  + res["msametid"].astype(str))

        # Save to file and load again to make formatting identical
        Table.from_pandas(res).write("NIRSpec_all_exposures.fits",
                                     overwrite=True)

    all_exp = Table.read("NIRSpec_all_exposures.fits").to_pandas()

    return decode_bytes(all_exp)


def merge_msa_files(msa_files, all_exp):
    """ Merge the source and shutter tables of a list of MSA metadata files
    with the table of exposures, giving one row for each source observed in
    each exposure. """

    matched_tables = []
    for i in range(len(msa_files)):
        print("Merging msa file", str(i + 1), "of", str(len(msa_files)))

        # Read in the objects table (object coords are only in this table)
        file = Table.read(msa_files[i], hdu=3).to_pandas()

        # Add column containing msa file name object came from
        file["msa_file"] = os.path.basename(msa_files[i])

        # Read in the shutter table, keep one row per source per msa config
        shut_file = Table.read(msa_files[i], hdu=2).to_pandas()
        shut_file = shut_file.drop_duplicates(subset=["source_id",
                                                      "msa_metadata_id"])
        shut_file = shut_file[["source_id", "msa_metadata_id"]]

        # Match object and shutter tables to find which objects
        # are observed in which msa config
        matched_table = pd.merge(file, shut_file, on="source_id",
                                 how="inner")

        # cut down columns
        matched_table = matched_table[["source_id", "program", "ra", "dec",
                                       "msa_metadata_id", "msa_file"]]
        matched_tables.append(matched_table)

    # concatenate all tables
    msametfl_table = pd.concat(matched_tables)

    # Unique ID for each source + msa config to merge with exp table
    msametfl_table["msa_file_met_id"] = (
        msametfl_table["msa_file"].astype(str) + "_"
        + msametfl_table["msa_metadata_id"].astype(str))

    # Merge table of objects+meta ids with table of exposures
    all_exp = all_exp.copy()
    all_exp["msa_file_met_id"] = all_exp["msa_file_met_id"].astype("str")
    all_obj = pd.merge(msametfl_table, all_exp, on="msa_file_met_id",
                       how="inner")

    all_obj["unique"] = (all_obj["source_id"].astype(str) + "_"
                         + all_obj["msa_file_met_id"].astype(str))

    all_obj = all_obj.drop_duplicates(subset="unique")

    # Cut back to key columns
    all_obj = all_obj[["source_id", "program", "ra", "dec",
                       "msa_metadata_id", "msa_file", "fileSetName",
                       "grating", "title", "proposal_pi", "filter-pupil",
                       "msa_file_met_id", "msametfl", "asntable"]]

    return all_obj.reset_index(drop=True)


def get_nirspec_archival_objects(force_mast_update=False, all_exp=None):
    """
    Pulls all public NIRSpec MSA files from MAST, then merges the object tables
    to produce a catalogue of all unique sources observed by NIRSpec in public
    MSA programmes.

    Parameters
    ----------
    force_mast_update : bool, optional
        Rebuild NIRSpec_all_objects.fits even if it already exists. Also
        re-queries MAST for the exposure table unless all_exp is given.

    all_exp : pandas DataFrame, optional
        Exposure table from get_nirspec_archival_exposures, pass this to
        avoid querying MAST a second time.
    """

    os.makedirs("msa_files", exist_ok=True)

    if all_exp is None:
        all_exp = get_nirspec_archival_exposures(
            force_mast_update=force_mast_update)

    if os.path.exists("NIRSpec_all_objects.fits") and not force_mast_update:
        print("\nPiratical: NIRSpec_all_objects.fits exists, skipping MSA "
              "download. To re-process MSA files set force_mast_update=True.")

    else:
        # Get list of unique msa metafiles
        msa_files = all_exp["msametfl"].drop_duplicates().values

        print("\nPiratical: downloading MSA files from MAST...\n")

        # Pull all msa metafiles from MAST
        available = []
        for i in range(len(msa_files)):
            if not os.path.exists("msa_files/" + msa_files[i]):
                print("Downloading metafile", i + 1, "of", len(msa_files))

            if download_mast_file(msa_files[i], "msa_files"):
                available.append("msa_files/" + msa_files[i])

        print("\nPiratical: processing MSA files...\n")

        all_obj = merge_msa_files(available, all_exp)

        Table.from_pandas(all_obj).write("NIRSpec_all_objects.fits",
                                         overwrite=True)

    # Always read back from file so the output is the same whether or not
    # the table was just created
    all_obj = Table.read("NIRSpec_all_objects.fits").to_pandas()

    return decode_bytes(all_obj)
