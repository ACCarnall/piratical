""" Downloading data and running the level 1, 2 and 3 JWST pipelines. """

import numpy as np
import glob
import json
import os
import shutil
import re
import pandas as pd
import warnings
import jwst.assign_wcs.util

from astropy.io import fits
from jwst.pipeline import Detector1Pipeline
from jwst.pipeline import Spec2Pipeline
from jwst.pipeline import Spec3Pipeline
from stdatamodels.jwst import datamodels
from .msa_geometry import combinable_observation_groups, unify_slit_sources
from .query_nirspec_archive import download_mast_file, get_current_l2_asn_files
from . import cache
from .common import (SOURCE_ID_METHODS, SLIT_METHODS, cal_slit_id,
                     fs_mode_source_name, fixed_slit_mode_config,
                     S2D_SOURCES_FILE, grating_label, quiet_pipeline_logs,
                     remove_files)


class ReductionMixin:
    """ Downloading data and running the level 1, 2 and 3 JWST pipelines:
    methods of piratical_pipeline. """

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
