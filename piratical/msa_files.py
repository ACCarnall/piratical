""" Cutting the MSA metadata files down to the matched sources. """

import numpy as np
import glob
import os
import pandas as pd

from astropy.io import fits
from .msa_geometry import assign_primary_sources, restrict_backgrounds, _flag
from .fixed_slits import (fixed_slit_id, msa_slit_ids, fixed_slit_passes,
                          fixed_slit_shutter_rows, append_table_rows,
                          FIXED_SLITS)
from .query_nirspec_archive import positive_source_ids, VIRTUAL_ID_OFFSET
from .detector_coverage import predict_detectors, DETECTORS
from . import cache


class MSAFilesMixin:
    """ Cutting the MSA metadata files down to the matched sources: methods of
    piratical_pipeline. """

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
