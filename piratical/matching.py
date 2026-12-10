""" Matching the input catalogue to archival NIRSpec observations. """

import numpy as np
import os
import pandas as pd
import astropy.units as u

from astropy.io import fits
from astropy.table import Table
from astropy.coordinates import SkyCoord
from .msa_geometry import match_to_open_shutters, _flag
from .fixed_slits import (match_to_fixed_slits, fixed_slit_id, msa_slit_ids,
                          FS_SOURCE_ID_OFFSET, FIXED_SLITS, FIXED_SLIT_NUMS,
                          fixed_slit_mode_transforms)
from .query_nirspec_archive import (get_nirspec_archival_exposures,
                                    get_nirspec_archival_objects,
                                    get_nirspec_msa_transforms,
                                    get_nirspec_fixed_slit_exposures,
                                    decode_bytes, positive_source_ids,
                                    bad_visits, VISIT_STATUS_COLUMNS)
from . import cache
from .common import SHUTTER_SOURCE_ID_OFFSET, fixed_slit_mode_config


class MatchingMixin:
    """ Matching the input catalogue to archival NIRSpec observations:
    methods of piratical_pipeline. """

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
