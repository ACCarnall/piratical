""" Writing the observations table and its quality flags. """

import numpy as np
import os
import pandas as pd

from astropy.table import Table
from .plot_cutout import plot_cutout
from .msa_geometry import read_msa_tables
from .query_nirspec_archive import positive_source_ids
from . import cache
from .common import OBSERVATION_COLUMNS, grating_label


class ObservationsTableMixin:
    """ Writing the observations table and its quality flags: methods of
    piratical_pipeline. """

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
