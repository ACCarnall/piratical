import os
import datetime
import warnings

import numpy as np
import pandas as pd
import requests

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from astropy.table import Table
from astropy.time import Time

from . import cache

__all__ = ["get_nirspec_archival_exposures", "get_nirspec_archival_objects",
           "merge_msa_files", "download_mast_file", "decode_bytes",
           "positive_source_ids", "VIRTUAL_ID_OFFSET",
           "get_nirspec_msa_transforms", "get_nirspec_fixed_slit_exposures",
           "get_current_l2_asn_files", "bad_visits", "VISIT_STATUS_COLUMNS"]

MAST_DOWNLOAD_URL = "https://mast.stsci.edu/api/v0.1/Download/file"

# Virtual (negative) MSA source IDs are mapped to abs(id) + VIRTUAL_ID_OFFSET.
# Real source IDs in the archive go up to ~1.5e8, so 1e9 avoids collisions
# whilst still fitting in the int32 source_id column of the MSA files.
VIRTUAL_ID_OFFSET = 10**9

# Version of the MSA astrometry fit (msa_geometry.fit_exposure_transforms
# and pointing_transforms). Increase it when the fit changes, so cached
# transforms made by older versions are re-fitted.
TRANSFORMS_VERSION = 1

# Header keywords (MAST NIRSpec table columns) saying whether a visit
# executed correctly: the visit status, and the pointing control mode,
# which is FINEGUIDE when guiding on a guide star as planned
VISIT_STATUS_COLUMNS = ["visitsta", "pcs_mode"]
GOOD_VISIT_STATUS = ["SUCCESSFUL"]
GOOD_PCS_MODES = ["FINEGUIDE", "MOVING"]


def bad_visits(exp):
    """ Which exposures (rows of an exposure table) are from visits that
    didn't execute correctly: a visit status (VISITSTA) other than
    SUCCESSFUL, or a pointing control mode (PCS_MODE) other than fine
    guiding (FINEGUIDE, or MOVING for moving targets), e.g. after a guide
    star acquisition failed. Returns a boolean array, and a string array
    of the reasons ("" for good exposures). Exposures whose status isn't
    known (e.g. a table cached by an older version of piratical) count
    as good. """

    n = len(exp)

    def column(name):
        if name not in exp:
            return np.full(n, "", dtype=object)
        return exp[name].fillna("").astype(str).str.strip().str.upper()\
            .replace("NAN", "").values

    status, mode = column("visitsta"), column("pcs_mode")
    bad_status = (status != "") & ~np.isin(status, GOOD_VISIT_STATUS)
    bad_mode = (mode != "") & ~np.isin(mode, GOOD_PCS_MODES)

    reasons = np.full(n, "", dtype=object)
    for i in np.flatnonzero(bad_status | bad_mode):
        why = []
        if bad_status[i]:
            why.append(f"visit status {status[i]}")
        if bad_mode[i]:
            why.append(f"pointing mode {mode[i]}")
        reasons[i] = ", ".join(why)

    return bad_status | bad_mode, reasons.astype(str)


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


def download_mast_file(filename, out_dir, timeout=60, progress=True):
    """ Download a JWST product from MAST to out_dir/filename.

    The file is written to a temporary .part file which is only renamed once
    the download completes, so interrupted downloads are never mistaken for
    complete files. Returns True on success, False (with a warning) on
    failure. Files that already exist are not re-downloaded. Shows a
    progress bar if progress=True and tqdm is installed. """

    out_path = os.path.join(out_dir, filename)

    if os.path.exists(out_path):
        return True

    part_path = out_path + ".part"

    try:
        with requests.get(MAST_DOWNLOAD_URL,
                          params={"uri": "mast:JWST/product/" + filename},
                          stream=True, timeout=timeout) as r:
            r.raise_for_status()
            size = int(r.headers.get("Content-Length", 0)) or None
            bar = None
            if progress and tqdm is not None:
                bar = tqdm(total=size, unit="B", unit_scale=True,
                           unit_divisor=1024, desc=filename, leave=True)
            try:
                with open(part_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=2**20):
                        f.write(chunk)
                        if bar is not None:
                            bar.update(len(chunk))
            finally:
                if bar is not None:
                    bar.close()

    except (requests.RequestException, OSError) as err:
        warnings.warn(f"Piratical: failed to download {filename}: {err}")
        if os.path.exists(part_path):
            os.remove(part_path)
        return False

    os.replace(part_path, out_path)
    return True


def get_nirspec_archival_exposures(force_mast_update=False):
    """
    Table of all public NIRSpec MSA exposures, from the cache (see
    piratical.cache) or, if force_mast_update is True or it isn't cached,
    a new MAST query which is saved to the cache.
    """

    out_name = cache.path(cache.EXPOSURES)

    if force_mast_update or not os.path.exists(out_name):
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
                   "proposal_pi", "filter-pupil", "asntable", "exptime"]
                  + [c for c in VISIT_STATUS_COLUMNS if c in res]]
        res = res.reset_index(drop=True)
        for c in VISIT_STATUS_COLUMNS:
            if c in res:
                res[c] = res[c].fillna("").astype(str).str.strip()

        # Create joined column of msametfl + msa meta id for later merge
        res["msa_file_met_id"] = (res["msametfl"] + "_"
                                  + res["msametid"].astype(str))

        # Save to file and load again to make formatting identical
        cache.write_table(Table.from_pandas(res), cache.EXPOSURES)
        cache.record_update(cache.EXPOSURES)

    all_exp = Table.read(out_name).to_pandas()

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


def get_nirspec_archival_objects(force_mast_update=False, all_exp=None,
                                 update=None, changed_msa_files=()):
    """
    Catalogue of all sources observed by NIRSpec in public MSA programmes
    (one row per source per exposure), made by merging the source tables
    of the MSA files with the exposure table. Read from the cache (see
    piratical.cache) unless it's being updated.

    Parameters
    ----------
    force_mast_update : bool, optional
        Rebuild the table from all the MSA files, downloading any missing
        from the cache. Also re-queries MAST for the exposure table unless
        all_exp is given.

    all_exp : pandas DataFrame, optional
        Exposure table from get_nirspec_archival_exposures, pass this to
        avoid querying MAST a second time.

    update : bool, optional
        Bring the cached table up to date with all_exp: download MSA files
        not yet in the cache and merge those (and changed_msa_files, whose
        exposures have changed) into the table. Defaults to
        force_mast_update.

    changed_msa_files : iterable, optional
        MSA files whose rows should be re-made when updating, e.g. those
        with new exposures.
    """

    if update is None:
        update = force_mast_update

    if all_exp is None:
        all_exp = get_nirspec_archival_exposures(
            force_mast_update=force_mast_update)

    out_name = cache.path(cache.OBJECTS)
    rebuild = force_mast_update or not os.path.exists(out_name)

    if rebuild or update:
        # Get list of unique msa metafiles
        msa_files = [f for f in all_exp["msametfl"].astype(str).str.strip()
                     .drop_duplicates().values if f]

        old = None
        if not rebuild:
            old = decode_bytes(Table.read(out_name).to_pandas())
            todo = (set(msa_files) - set(old["msa_file"])
                    | set(changed_msa_files))
            todo = [f for f in msa_files if f in todo]
        else:
            todo = msa_files

        # Pull msa metafiles not already in the cache from MAST
        missing = [f for f in todo
                   if not os.path.exists(os.path.join(cache.msa_dir(), f))]
        if missing:
            print(f"\nPiratical: downloading {len(missing)} MSA files from "
                  "MAST...\n")
        available = []
        for f in todo:
            if download_mast_file(f, cache.msa_dir(), progress=False):
                available.append(os.path.join(cache.msa_dir(), f))

        if available or rebuild:
            print(f"\nPiratical: processing {len(available)} MSA files...\n")
            new = (decode_bytes(merge_msa_files(available, all_exp))
                   if available else None)
            if old is not None:
                done = {os.path.basename(f) for f in available}
                old = old[~old["msa_file"].isin(done)]
                new = pd.concat([old, new], ignore_index=True)
            all_obj = new.reset_index(drop=True)
            cache.write_table(Table.from_pandas(all_obj), cache.OBJECTS)
        cache.record_update(cache.OBJECTS)

    # Always read back from file so the output is the same whether or not
    # the table was just created
    all_obj = Table.read(out_name).to_pandas()

    return decode_bytes(all_obj)


MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"


def get_mast_s_regions(msa_files, timeout=180, page_size=500):
    """ Query MAST for the slitlet outlines (s_region) of every level 2b cal
    product taken with the given MSA files. Returns a DataFrame with columns
    fileSetName, msametfl, msametid, patt_num and s_region, or None if the
    query fails. The outlines are ~10 kB per detector per exposure. """

    import json

    by_program = {}
    for f in msa_files:
        by_program.setdefault(f[2:7].lstrip("0"), []).append(f)

    rows = []
    for program, files in by_program.items():
        page = 1
        while True:
            request = {
                "service": "Mast.Jwst.Filtered.Nirspec", "format": "json",
                "pagesize": page_size, "page": page,
                "params": {
                    "columns": "fileSetName,msametfl,msametid,patt_num,"
                               "s_region",
                    "filters": [
                        {"paramName": "program", "values": [program]},
                        {"paramName": "productLevel", "values": ["2b"]},
                        {"paramName": "msametfl", "values": files},
                        {"paramName": "filename", "values": [],
                         "freeText": "%_cal.fits"}]}}
            try:
                r = requests.post(MAST_INVOKE_URL,
                                  data={"request": json.dumps(request)},
                                  timeout=timeout)
                r.raise_for_status()
                result = r.json()
            except (requests.RequestException, ValueError) as err:
                warnings.warn("Piratical: MAST query for slitlet outlines "
                              f"failed: {err}")
                return None

            data = result.get("data", [])
            rows += data
            total = result.get("paging", {}).get("rowsTotal", len(data))
            if len(data) < page_size or page*page_size >= total:
                break
            page += 1

    columns = ["fileSetName", "msametfl", "msametid", "patt_num", "s_region"]
    return pd.DataFrame(rows, columns=columns)


# exp_types of the target acquisitions which place fixed slit targets
FS_TA_EXP_TYPES = ["NRS_WATA", "NRS_TACQ", "NRS_TASLIT"]

FS_EXPOSURE_COLUMNS = ["fileSetName", "detector", "exp_type", "subarray",
                       "fxd_slit", "grating", "filter", "targ_ra",
                       "targ_dec", "xoffset", "yoffset", "patt_num",
                       "gs_v3_pa", "s_region", "asntable", "title",
                       "pi_name", "effexptm",
                       "publicReleaseDate_mjd"] + VISIT_STATUS_COLUMNS


def _query_mast_nirspec(filters, columns, timeout=180, page_size=2000,
                        what="exposures"):
    """ Paged query of the MAST JWST NIRSpec table. Returns a DataFrame,
    or None if the query fails. """

    import json

    rows, page = [], 1
    while True:
        request = {"service": "Mast.Jwst.Filtered.Nirspec", "format": "json",
                   "pagesize": page_size, "page": page,
                   "params": {"columns": ",".join(columns),
                              "filters": filters}}
        try:
            r = requests.post(MAST_INVOKE_URL,
                              data={"request": json.dumps(request)},
                              timeout=timeout)
            r.raise_for_status()
            result = r.json()
        except (requests.RequestException, ValueError) as err:
            warnings.warn(f"Piratical: MAST query for {what} failed: {err}")
            return None

        data = result.get("data", [])
        rows += data
        total = result.get("paging", {}).get("rowsTotal", len(data))
        if len(data) < page_size or page*page_size >= total:
            break
        page += 1

    return pd.DataFrame(rows, columns=columns)


def get_current_l2_asn_files(file_set_names, chunk_size=500):
    """ Current level 2 association files of exposures (fileSetName, e.g.
    jw01286001001_11101_00001) on MAST, which change name when MAST
    reprocesses a program, so can differ from those in a cached exposure
    table. Returns a DataFrame of fileSetName, detector (e.g. NRS1) and
    asntable, or None if the query fails. """

    names = sorted({str(f).strip() for f in file_set_names})
    columns = ["fileSetName", "detector", "asntable"]
    tables = []
    for i in range(0, len(names), chunk_size):
        res = _query_mast_nirspec(
            [{"paramName": "fileSetName",
              "values": names[i:i + chunk_size]}],
            columns, what="level 2 associations")
        if res is None:
            return None
        tables.append(res)

    if not tables:
        return pd.DataFrame(columns=columns)

    res = pd.concat(tables, ignore_index=True)
    for col in columns:
        res[col] = res[col].astype(str).str.strip()
    res = res[res["asntable"].str.endswith("_asn.json")]
    return res.drop_duplicates().reset_index(drop=True)


def get_nirspec_fixed_slit_exposures(force_mast_update=False):
    """ Public NIRSpec fixed slit mode exposures (EXP_TYPE NRS_FIXEDSLIT),
    one row per exposure per detector, from their level 2b cal products,
    with the pointing information needed to place the fixed slits on the
    sky (see fixed_slits.fixed_slit_mode_transforms). The ta column says
    whether the visit started with a target acquisition. Read from the
    cache (see piratical.cache, ~2 MB) unless force_mast_update is True or
    it isn't cached. """

    out_name = cache.path(cache.FIXED_SLIT_EXPOSURES)
    if os.path.exists(out_name) and not force_mast_update:
        return decode_bytes(Table.read(out_name).to_pandas())

    print("\nPiratical: querying MAST for all NIRSpec fixed slit "
          "exposures...")

    def query(exp_types, columns):
        return _query_mast_nirspec(
            [{"paramName": "productLevel", "values": ["2b"]},
             {"paramName": "exp_type", "values": exp_types},
             {"paramName": "filename", "values": [],
              "freeText": "%_cal.fits"}],
            columns, what="fixed slit exposures")

    res = query(["NRS_FIXEDSLIT"], FS_EXPOSURE_COLUMNS)
    ta = query(FS_TA_EXP_TYPES, ["fileSetName"])
    if res is None or ta is None:
        raise Exception("Piratical: MAST query for NIRSpec fixed slit "
                        "exposures failed, try again later.")

    # Drop files that have not yet been publicly released
    mjd = Time(datetime.datetime.now(datetime.timezone.utc), scale="utc").mjd
    res = res[res["publicReleaseDate_mjd"].astype(float) < mjd]

    res = res.drop_duplicates(["fileSetName", "detector"])
    res = res.sort_values(["fileSetName", "detector"]).reset_index(drop=True)
    res["visit"] = res["fileSetName"].str[:13]
    res["ta"] = res["visit"].isin(set(ta["fileSetName"].str[:13]))

    res = res.rename(columns={"pi_name": "proposal_pi",
                              "effexptm": "exptime"})
    for c in ["fxd_slit", "subarray", "s_region", "asntable", "title",
              "proposal_pi", "filter", "grating"] + VISIT_STATUS_COLUMNS:
        res[c] = res[c].fillna("").astype(str)
    for c in ["targ_ra", "targ_dec", "xoffset", "yoffset", "gs_v3_pa",
              "exptime"]:
        res[c] = pd.to_numeric(res[c], errors="coerce")
    res["patt_num"] = pd.to_numeric(res["patt_num"],
                                    errors="coerce").fillna(0).astype(int)

    cache.write_table(Table.from_pandas(res), cache.FIXED_SLIT_EXPOSURES)
    cache.record_update(cache.FIXED_SLIT_EXPOSURES)
    return decode_bytes(Table.read(out_name).to_pandas())


def get_nirspec_msa_transforms(all_exp, force_update=False,
                               header_pointing=True):
    """ Fit the sky transform of every exposure in the MSA files listed in
    the exposure table (see msa_geometry.fit_exposure_transforms), caching
    the result (see piratical.cache). MSA files are read from the cache,
    which get_nirspec_archival_objects populates. Only MSA files which are
    not already in the cached table are processed, unless force_update is
    True or the table was made by a version of the fit other than
    TRANSFORMS_VERSION.

    If header_pointing is True, exposures with too few listed sources for
    astrometry get transforms from their header pointing instead (see
    msa_geometry.pointing_transforms). This needs a small MAST query for
    the slitlet outlines of those exposures, made once per MSA file. """

    from .msa_geometry import fit_exposure_transforms

    out_name = cache.path(cache.TRANSFORMS)
    msa_files = [f for f in all_exp["msametfl"].astype(str).str.strip()
                 .drop_duplicates()
                 if f and os.path.exists(os.path.join(cache.msa_dir(), f))]

    version = cache.info(cache.TRANSFORMS, "version", TRANSFORMS_VERSION)
    if os.path.exists(out_name) and version != TRANSFORMS_VERSION:
        print("\nPiratical: the cached MSA astrometry was made by another "
              "version of piratical, re-fitting it.")
        force_update = True

    if os.path.exists(out_name) and not force_update:
        transforms = decode_bytes(Table.read(out_name).to_pandas())
        todo = sorted(set(msa_files) - set(transforms["msa_file"]))
    else:
        transforms = None
        todo = msa_files

    changed = False
    if todo:
        print(f"\nPiratical: fitting MSA astrometry for {len(todo)} MSA "
              "files...")
        new = fit_exposure_transforms([os.path.join(cache.msa_dir(), f)
                                       for f in todo])
        new["msa_file"] = new["msa_file"].map(os.path.basename)
        new["pointing_checked"] = False
        transforms = pd.concat([transforms, new], ignore_index=True)
        changed = True

    if transforms is None or len(transforms) == 0:
        return pd.DataFrame(columns=["msa_file", "msa_metadata_id",
                                     "dither_point_index", "fit_ok"])

    if header_pointing:
        transforms, added = add_header_pointing_transforms(transforms,
                                                           all_exp)
        changed |= added

    if changed:
        for col in ["msa_file", "astrometry", "fileSetName"]:
            transforms[col] = transforms[col].fillna("").astype(str)
        if "pointing_checked" in transforms.columns:
            transforms["pointing_checked"] = (
                transforms["pointing_checked"].fillna(True).astype(bool))
        cache.write_table(Table.from_pandas(transforms), cache.TRANSFORMS)
        cache.record_update(cache.TRANSFORMS, version=TRANSFORMS_VERSION)
        transforms = decode_bytes(Table.read(out_name).to_pandas())

    return transforms


def add_header_pointing_transforms(transforms, all_exp):
    """ Add header pointing transforms for MSA configurations without
    enough calibrators, which haven't been tried before. Returns the
    updated table and whether anything changed. """

    from .msa_geometry import pointing_transforms

    if "pointing_checked" not in transforms.columns:
        transforms = transforms.copy()
        transforms["pointing_checked"] = False

    failed = (~transforms["fit_ok"].astype(bool)
              & ~transforms["pointing_checked"].astype(bool))
    if not failed.any():
        return transforms, False

    need = sorted(set(transforms.loc[failed, "msa_file"]))

    # Other MSA files from the same visits, for visit-relative pointing
    visits = {f[:13] for f in need}
    exp_files = all_exp["msametfl"].astype(str).str.strip().unique()
    query_files = sorted({f for f in exp_files if f[:13] in visits}
                         | set(need))
    query_files = [f for f in query_files
                   if os.path.exists(os.path.join(cache.msa_dir(), f))]

    print(f"\nPiratical: {failed.sum()} exposures in {len(need)} MSA files "
          "have too few listed sources for astrometry, querying MAST for "
          "their header pointing...")

    s_regions = get_mast_s_regions(query_files)
    if s_regions is None:
        return transforms, False

    new = pointing_transforms(transforms, s_regions,
                              msa_dir=cache.msa_dir())

    # Only add rows for configurations not tried before
    todo_configs = set(zip(transforms.loc[failed, "msa_file"],
                           transforms.loc[failed, "msa_metadata_id"]))
    if len(new):
        keep = [c in todo_configs for c in zip(new["msa_file"],
                                               new["msa_metadata_id"])]
        new = new[keep].copy()

    transforms = transforms.copy()
    transforms.loc[failed, "pointing_checked"] = True

    if len(new):
        new["pointing_checked"] = True
        transforms = pd.concat([transforms, new], ignore_index=True)
        counts = new["astrometry"].value_counts().to_dict()
        print(f"Piratical: header pointing found for {len(new)} exposures "
              f"({counts.get('visit', 0)} corrected using calibrated "
              f"exposures in the same visit, {counts.get('header', 0)} "
              "header pointing only).")

    return transforms, True
