""" Offline tests for piratical. Nothing here touches the network.

Tests marked as needing data reuse previously downloaded MSA files and
cached archive tables, found in $PIRATICAL_TEST_DATA (by default the
nirspec_pipeline directory next to this repo), and are skipped if absent.
"""

import glob
import json
import logging
import os

import numpy as np
import pandas as pd
import pytest
import requests

from astropy.io import fits
from astropy.table import Table

import piratical
from piratical import piratical as pp
from piratical import query_nirspec_archive as qna
from piratical.extract_1d import extract_1d, rolling_extraction
from piratical import msa_geometry as mg
from piratical import cache
from piratical import msa_files, reduction

DATA_DIR = os.environ.get("PIRATICAL_TEST_DATA",
                          os.path.expanduser("~/Documents/work/"
                                             "nirspec_pipeline"))
CARNALL_DIR = os.path.join(DATA_DIR, "carnall2023b")

# The real cache.needs_update, which the isolated_cache fixture replaces
REAL_NEEDS_UPDATE = cache.needs_update


@pytest.fixture(autouse=True)
def no_detector_prediction(monkeypatch, request):
    """ Detector prediction looks up reference files in CRDS, which can
    need the network, so it's off (both detectors used) except in tests
    marked uses_detector_prediction. """
    if "uses_detector_prediction" not in request.keywords:
        monkeypatch.setattr(msa_files, "predict_detectors",
                            lambda *a, **k: None)
MSA_FILE = os.path.join(DATA_DIR, "jw01212005001_01_msa.fits")

needs_msa = pytest.mark.skipif(not os.path.exists(MSA_FILE),
                               reason="test MSA file not available")
needs_carnall = pytest.mark.skipif(
    not os.path.exists(os.path.join(CARNALL_DIR, "NIRSpec_all_objects.fits")),
    reason="carnall2023b test data not available")


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path_factory, monkeypatch):
    """ Use an empty cache folder for each test, never the user's, and
    never update it from MAST just because it's old (only fill it in where
    a table is missing). """
    path = str(tmp_path_factory.mktemp("cache"))
    monkeypatch.setenv(cache.CACHE_ENV, path)
    monkeypatch.setattr(cache, "_cache_dir", None)
    cache.set_cache_dir(path)
    monkeypatch.setattr(
        cache, "needs_update",
        lambda name, max_age_days: not os.path.exists(cache.path(name)))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """ Fail any test that tries to reach MAST. """
    def blocked(*args, **kwargs):
        raise AssertionError("test attempted a network request")
    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests, "post", blocked)


# ---------------------------------------------------------------- helpers

def test_positive_source_ids_no_collision():
    ids = np.array([5, -5, 1000005, -1])
    out = qna.positive_source_ids(ids)
    assert out.tolist() == [5, 10**9 + 5, 1000005, 10**9 + 1]
    assert len(np.unique(out)) == len(out)
    # remapped IDs must still fit in the int32 MSA file columns
    assert out.max() < np.iinfo(np.int32).max


def test_decode_bytes_leaves_str_alone():
    df = pd.DataFrame({"a": [b"x", b"y"], "b": ["p", "q"], "c": [1, 2]},
                      dtype=object)
    out = qna.decode_bytes(df)
    assert out["a"].tolist() == ["x", "y"]
    assert out["b"].tolist() == ["p", "q"]
    assert out["c"].tolist() == [1, 2]


def test_grating_label():
    assert pp.grating_label("PRISM", "CLEAR") == "PRISM"
    assert pp.grating_label("G140M", "F100LP") == "G140M"
    assert pp.grating_label("G140M", "F070LP") == "G140M-F070LP"
    assert pp.grating_label("G395H ", "F290LP ") == "G395H"


def test_quiet_pipeline_logs_restores_state():
    logging.disable(logging.NOTSET)
    with pp.quiet_pipeline_logs():
        assert logging.root.manager.disable == logging.INFO
    assert logging.root.manager.disable == logging.NOTSET


def test_import_does_not_disable_logging():
    assert logging.root.manager.disable < logging.INFO


# ---------------------------------------------------------------- downloads

class FakeResponse:
    def __init__(self, chunks, fail_after=None, status_error=False):
        self.chunks = chunks
        self.fail_after = fail_after
        self.status_error = status_error
        self.headers = {"Content-Length": str(sum(len(c) for c in chunks))}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        if self.status_error:
            raise requests.HTTPError("404")

    def iter_content(self, chunk_size):
        for i, chunk in enumerate(self.chunks):
            if self.fail_after is not None and i >= self.fail_after:
                raise requests.ConnectionError("connection dropped")
            yield chunk


def test_download_success(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get",
                        lambda *a, **k: FakeResponse([b"ab", b"cd"]))
    assert qna.download_mast_file("f.fits", str(tmp_path))
    assert (tmp_path / "f.fits").read_bytes() == b"abcd"
    assert not (tmp_path / "f.fits.part").exists()


@pytest.mark.parametrize("response", [FakeResponse([b"ab", b"cd"], 1),
                                      FakeResponse([], status_error=True)])
def test_download_failure_leaves_no_file(tmp_path, monkeypatch, response):
    monkeypatch.setattr(requests, "get", lambda *a, **k: response)
    with pytest.warns(UserWarning, match="failed to download"):
        assert not qna.download_mast_file("f.fits", str(tmp_path))
    assert os.listdir(tmp_path) == []


def test_download_skips_existing(tmp_path):
    (tmp_path / "f.fits").write_bytes(b"x")
    # requests.get is blocked by the no_network fixture
    assert qna.download_mast_file("f.fits", str(tmp_path))


# ---------------------------------------------------------------- extraction

def test_rolling_extraction_source_near_slit_edge():
    """ A centroid within 3 sigma of row 0 used to give a negative index,
    which made the S/N slice empty, so the rolling profile was never used
    near the slit edge and the collapsed profile was always used instead. """
    n_rows, n_wav = 20, 60
    rows = np.arange(n_rows)
    true_profile = np.exp(-0.5*(rows - 1.)**2/1.**2)
    true_profile /= true_profile.sum()
    flux = 5.
    spec2d = np.outer(true_profile, np.full(n_wav, flux))
    spec2d_err = np.full(spec2d.shape, 0.01)

    full_result = {"x": [1., 1., 1.]}

    # Deliberately wrong collapsed profile, so we can tell which is used
    weights_collapsed = np.roll(true_profile, 2)

    spec1d = rolling_extraction(np.arange(n_wav), spec2d, spec2d_err,
                                full_result, 5, weights_collapsed)

    # Expected errors if the (clipped, high S/N) rolling profile is used
    w = true_profile[:5] / true_profile[:5].sum()
    expected_err = 0.01 / np.sqrt(np.sum(w**2))

    np.testing.assert_allclose(spec1d[:, 1], flux, rtol=1e-3)
    np.testing.assert_allclose(spec1d[:, 2], expected_err, rtol=1e-6)


def get_test_s2d():
    files = sorted(glob.glob(os.path.join(CARNALL_DIR, "s2d_files",
                                          "*PRISM*_s2d.fits")))
    if not files:
        pytest.skip("no s2d files available")
    return files[0]


def test_extract_1d_respects_y_tolerance(tmp_path):
    s2d = get_test_s2d()
    with fits.open(s2d) as hdul:
        n_rows = hdul["SCI"].data.shape[0]

    y_start = n_rows // 2 + 3
    for tol in [0.25, 1.]:
        spec1d, result, profile = extract_1d(s2d, y_centroid=y_start,
                                             y_tolerance=tol, y_search=0,
                                             out_dir=str(tmp_path))
        assert abs(result["x"][1] - y_start) <= tol + 1e-9

    out = tmp_path / os.path.basename(s2d).replace("s2d.fits", "x1d.txt")
    assert out.exists()
    assert np.all(np.isfinite(spec1d[:, 1]))


def test_find_trace_recentres_on_nearby_bright_trace():
    from piratical.extract_1d import find_trace
    rng = np.random.default_rng(1)
    y = np.arange(40)[:, None]
    err = np.ones((40, 500))
    trace = 2.*np.exp(-0.5*((y - 17.)/1.)**2)*np.ones((1, 500))
    data = trace + rng.normal(0, 1, err.shape)

    # Bright trace 2.6 pixels from the guess: recentred onto it
    assert abs(find_trace(data, err, 19.6) - 17.) < 0.3
    # Out of reach of the search: guess kept
    assert find_trace(data, err, 24.) == 24.
    assert find_trace(data, err, 19.6, y_search=0) == 19.6
    # Too faint to trust: guess kept
    faint = 0.01*trace + rng.normal(0, 1, err.shape)
    assert find_trace(faint, err, 19.6) == 19.6


# ---------------------------------------------------------------- msa files

@needs_msa
def test_merge_msa_files_one_row_per_source_per_config():
    shut = Table.read(MSA_FILE, hdu=2).to_pandas()
    metid = int(shut["msa_metadata_id"].iloc[0])
    name = os.path.basename(MSA_FILE)

    all_exp = pd.DataFrame({
        "fileSetName": ["jw01212005001_03101_00001"],
        "msametfl": [name], "msametid": [metid], "grating": ["PRISM"],
        "title": ["t"], "proposal_pi": ["pi"], "filter-pupil": ["CLEAR"],
        "asntable": ["asn.json"], "exptime": [100.],
        "msa_file_met_id": [f"{name}_{metid}"]})

    all_obj = qna.merge_msa_files([MSA_FILE], all_exp)

    sources = set(shut.loc[shut["msa_metadata_id"] == metid, "source_id"])
    source_table = set(Table.read(MSA_FILE, hdu=3)["source_id"])
    assert set(all_obj["source_id"]) == sources & source_table
    assert not all_obj["source_id"].duplicated().any()
    assert (all_obj["msa_file"] == name).all()


@needs_carnall
def test_pipeline_init_offline(tmp_path, monkeypatch):
    """ Run the catalogue matching and MSA cut-down on cached data. """
    monkeypatch.chdir(tmp_path)
    for f in ["NIRSpec_all_exposures.fits", "NIRSpec_all_objects.fits"]:
        os.symlink(os.path.join(CARNALL_DIR, f), f)
    os.symlink(os.path.join(CARNALL_DIR, "msa_files"), "msa_files")

    cat = Table.read(os.path.join(CARNALL_DIR, "table2.fits"))

    pipe = piratical.piratical_pipeline(cat, gratings=["PRISM"],
                                        match_method="catalogue",
                                        fixed_slit_mode=False)

    assert len(pipe.matched) > 0
    assert set(pipe.matched["grating"]) == {"PRISM"}
    assert os.path.exists("input_catalogue_nirspec_observations.fits")
    assert len(pipe.slit_cat) > 0

    # cut down msa files written, containing only matched slitlets
    for msa_file in pipe.req_msa_files:
        with fits.open("rate_files/" + msa_file) as h:
            shut = h["SHUTTER_INFO"].data
            assert "id_msam_msafile" in shut.columns.names
            assert np.all(shut["source_id"] >= 0)
            assert len(shut) < len(fits.getdata("msa_files/" + msa_file, 2))

    # string columns are str, not bytes or NaN
    assert pipe.matched["msa_file"].map(type).eq(str).all()


# ---------------------------------------------------------------- level 3

def make_fake_l3_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for d in ["cal_files", "s2d_files", "x1d_files", "plots"]:
        os.makedirs(d)

    pipe = object.__new__(pp.piratical_pipeline)

    # One visit with G140M taken through two different filters, where one
    # fileSetName only appears once in the exposure table
    pipe.all_exp = pd.DataFrame({
        "fileSetName": ["jw01234001001_03101_00001",
                        "jw01234001001_03101_00001",
                        "jw01234001001_05101_00001"],
        "grating": ["G140M", "G140M", "G140M"],
        "filter-pupil": ["F100LP", "F100LP", "F070LP"]})

    pipe.uncal_files = ["jw01234001001_03101_00001_nrs1_uncal.fits",
                        "jw01234001001_03101_00001_nrs2_uncal.fits",
                        "jw01234001001_05101_00001_nrs1_uncal.fits"]

    for f in pipe.uncal_files:
        open("cal_files/" + f[:-10] + "cal.fits", "w").close()

    pipe.slit_cat = pd.DataFrame(
        {"id": ["gal1"], "msa_file": ["jw01234001001_01_msa.fits"],
         "msa_meta_id": [1], "slit_id": [7], "ra": [150.], "dec": [2.],
         "match_method": ["catalogue"], "source_id": [42],
         "msa_ra": [150.], "msa_dec": [2.]},
        index=["7_1_jw01234001001_01_msa.fits"])

    def fake_spec3(asn_file, input_dir, output_dir, save_results):
        with open(asn_file) as f:
            asn = json.load(f)
        name = asn["products"][0]["name"].format(source_id="s00042")
        hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU()])
        hdul[0].header["MSAMETID"] = 1
        hdul[0].header["MSAMETFL"] = "jw01234001001_01_msa.fits"
        hdul[1].header["SLITID"] = 7
        hdul.writeto(os.path.join(output_dir, name + "_s2d.fits"))

    monkeypatch.setattr(reduction.Spec3Pipeline, "call", fake_spec3)
    return pipe


def test_l3_groups_by_filter_and_reruns_overwrite(tmp_path, monkeypatch):
    pipe = make_fake_l3_pipeline(tmp_path, monkeypatch)

    for run in range(2):
        pipe.run_l3_pipeline()

        asn_files = sorted(os.listdir("cal_files"))
        asn_files = [f for f in asn_files if f.endswith("_spec3_asn.json")]
        assert asn_files == ["jw01234001001_G140M-F070LP_spec3_asn.json",
                             "jw01234001001_G140M_spec3_asn.json"]

        with open("cal_files/jw01234001001_G140M_spec3_asn.json") as f:
            members = json.load(f)["products"][0]["members"]
        assert len(members) == 2

        s2d = sorted(f for f in os.listdir("s2d_files") if f.endswith(".fits"))
        assert s2d == ["gal1_G140M-F070LP_jw01234001001_s2d.fits",
                       "gal1_G140M_jw01234001001_s2d.fits"]

        sources = pd.read_csv(pp.S2D_SOURCES_FILE)
        assert sorted(sources["s2d_file"]) == s2d
        assert (sources["id"] == "gal1").all()



def test_l3_combines_compatible_observations(tmp_path, monkeypatch):
    pipe = make_fake_l3_pipeline(tmp_path, monkeypatch)

    # A second observation of the same program in the same grating/filter
    pipe.all_exp = pd.concat([pipe.all_exp, pd.DataFrame({
        "fileSetName": ["jw01234002001_03101_00001"],
        "grating": ["G140M"], "filter-pupil": ["F100LP"]})],
        ignore_index=True)
    pipe.all_exp["msametfl"] = (pipe.all_exp["fileSetName"].str[:13]
                                + "_01_msa.fits")
    pipe.uncal_files.append("jw01234002001_03101_00001_nrs1_uncal.fits")
    open("cal_files/jw01234002001_03101_00001_nrs1_cal.fits", "w").close()

    seen = {}

    def fake_groups(observations, **kwargs):
        seen.update(observations)
        return [sorted(observations)]

    monkeypatch.setattr(reduction, "combinable_observation_groups",
                        fake_groups)

    pipe.run_l3_pipeline()
    asn_files = sorted(f for f in os.listdir("cal_files")
                       if f.endswith("_spec3_asn.json"))
    assert asn_files == ["jw01234001001+jw01234002001_G140M_spec3_asn.json",
                         "jw01234001001_G140M-F070LP_spec3_asn.json"]
    assert seen == {"jw01234001001_G140M": ["jw01234001001_01_msa.fits"],
                    "jw01234002001_G140M": ["jw01234002001_01_msa.fits"]}

    with open("cal_files/" + asn_files[0]) as f:
        members = json.load(f)["products"][0]["members"]
    assert len(members) == 3

    s2d = sorted(f for f in os.listdir("s2d_files") if f.endswith(".fits"))
    assert "gal1_G140M_jw01234001001+jw01234002001_s2d.fits" in s2d

    # Switched off, observations are processed separately
    pipe.combine_observations = False
    pipe.run_l3_pipeline()
    asn_files = sorted(f for f in os.listdir("cal_files")
                       if f.endswith("_spec3_asn.json"))
    assert len(asn_files) == 3


CAPERS_MSA = {o: sorted(glob.glob(os.path.join(
    CARNALL_DIR, "msa_files", f"jw06368{o}001_*_msa.fits")))
    for o in ["013", "068", "044", "047"]}
needs_capers = pytest.mark.skipif(
    not all(CAPERS_MSA.values()), reason="CAPERS MSA files not available")


def _cut_down_to_targets(msa_path, out_dir):
    """ Copy of an MSA file keeping only slitlets with a real target, as
    when only catalogue matches are kept. """
    with fits.open(msa_path) as hdul:
        shut = hdul[2].data
        prim = shut[(shut["primary_source"] == "Y")
                    & (shut["source_id"] > 0)]
        keep = np.isin(shut["slitlet_id"], prim["slitlet_id"])
        hdul[2].data = shut[keep]
        hdul.writeto(os.path.join(out_dir, os.path.basename(msa_path)))


@needs_capers
def test_combinable_observation_groups_capers(tmp_path):
    obs = {o: [os.path.basename(f) for f in files]
           for o, files in CAPERS_MSA.items()}
    msa_dir = os.path.join(CARNALL_DIR, "msa_files")

    # 013 and 068 are one CAPERS pointing split across two observations,
    # 044 and 047 are at roll angles 4 degrees apart
    for files in CAPERS_MSA.values():
        for f in files:
            _cut_down_to_targets(f, tmp_path)
    groups = mg.combinable_observation_groups(obs, msa_dir=msa_dir,
                                              kept_dir=str(tmp_path))
    assert sorted(map(sorted, groups)) == [["013", "068"], ["044"], ["047"]]

    # Background slitlets numbered the same in both would be combined by
    # the level 3 pipeline, so the full configurations can't be
    groups = mg.combinable_observation_groups(obs, msa_dir=msa_dir)
    assert all(len(g) == 1 for g in groups)

# ---------------------------------------------------------------- shutters

from piratical import msa_geometry as mg


def test_shape_model_round_trip():
    model = mg.load_default_shape_model()
    rng = np.random.default_rng(1)
    for q in range(1, 5):
        r = rng.uniform(1, mg.N_ROWS, 1000)
        c = rng.uniform(1, mg.N_COLS, 1000)
        u, v = model.focal_plane(np.full(1000, q), r, c)
        quad, rr, cc = model.shutter_coords(u, v)
        assert np.all(quad == q)
        np.testing.assert_allclose(rr, r, atol=1e-4)
        np.testing.assert_allclose(cc, c, atol=1e-4)

    # Far outside the MSA
    quad, rr, cc = model.shutter_coords(np.array([1e3]), np.array([1e3]))
    assert quad[0] == 0 and np.isnan(rr[0])


def test_open_area_distance():
    half_row = mg.OPEN_FRACTION_ROW/2*mg.PITCH_ROW_MAS
    row, col, x, y, d = mg.open_area_distance(np.array([10., 10.5, 10.]),
                                              np.array([20., 20., 20.5]))
    assert row.tolist() == [10, 11, 10] and col.tolist() == [20, 20, 21]
    np.testing.assert_allclose(x, [0.5, 0., 0.5])
    np.testing.assert_allclose(d[0], half_row)   # centre: narrow axis
    assert d[1] < 0 and d[2] < 0                   # on the bars


@pytest.fixture(scope="module")
def msa_transforms():
    if not os.path.exists(MSA_FILE):
        pytest.skip("test MSA file not available")
    return mg.fit_exposure_transforms([MSA_FILE])


@needs_msa
def test_listed_sources_land_in_their_slitlets(msa_transforms):
    tr = msa_transforms
    assert tr["fit_ok"].all()
    assert (tr["rms_mas"] < 5).all()

    shut, src = mg.read_msa_tables(MSA_FILE)
    hits = mg.match_to_open_shutters(src["ra"], src["dec"], tr,
                                     msa_dir=DATA_DIR,
                                     ids=src["source_id"].values)

    # Planned positions well inside the open area of their shutters
    cal = mg.get_calibrators(shut, src)
    _, _, _, _, d = mg.open_area_distance(cal["rowf"].values,
                                          cal["colf"].values)
    cal = cal[d > 5.]
    assert len(cal) > 20

    out = cal.merge(hits, how="left",
                    left_on=["msa_metadata_id", "dither_point_index",
                             "source_id"],
                    right_on=["msa_metadata_id", "dither_point_index",
                              "input_index"], suffixes=("", "_match"))
    same = out["slitlet_id_match"] == out["slitlet_id"]
    assert same.mean() > 0.99


@needs_msa
def test_background_shutters_and_bars(msa_transforms):
    tr = msa_transforms
    t = tr.iloc[0]
    model = mg.load_default_shape_model()
    shut, _ = mg.read_msa_tables(MSA_FILE)
    shut = shut[(shut["msa_metadata_id"] == t["msa_metadata_id"])
                & (shut["dither_point_index"] == t["dither_point_index"])]
    bkg = shut[shut["source_id"] == 0].head(20)
    assert len(bkg) > 0

    q = bkg["shutter_quadrant"].values
    r = bkg["shutter_row"].values.astype(float)
    c = bkg["shutter_column"].values.astype(float)

    # Shutter centres are found, in background shutters
    ra, dec = mg.shutter_to_sky(q, r, c, t, model)
    hits = mg.match_to_open_shutters(ra, dec, tr.iloc[[0]], msa_dir=DATA_DIR)
    assert len(hits) == len(bkg)
    assert (hits["shutter_source_id"] == 0).all()
    np.testing.assert_array_equal(hits["slitlet_id"].values,
                                  bkg["slitlet_id"].values)

    # Positions on the bars between shutter rows are not
    ra, dec = mg.shutter_to_sky(q, r + 0.5, c, t, model)
    hits = mg.match_to_open_shutters(ra, dec, tr.iloc[[0]], msa_dir=DATA_DIR)
    assert len(hits) == 0


@needs_msa
def test_shutter_margins(msa_transforms):
    tr = msa_transforms.iloc[[0]]
    t = tr.iloc[0]
    model = mg.load_default_shape_model()
    shut, _ = mg.read_msa_tables(MSA_FILE)
    shut = shut[(shut["msa_metadata_id"] == t["msa_metadata_id"])
                & (shut["dither_point_index"] == t["dither_point_index"])]
    s = shut.iloc[0]

    # Positions 20 mas inside and 20 mas outside the open area, along
    # the short axis of the shutter
    half_open = mg.OPEN_FRACTION_ROW/2
    dr = np.array([half_open - 20/mg.PITCH_ROW_MAS,
                   half_open + 20/mg.PITCH_ROW_MAS])
    ra, dec = mg.shutter_to_sky(np.full(2, s["shutter_quadrant"]),
                                s["shutter_row"] + dr,
                                np.full(2, float(s["shutter_column"])),
                                t, model)

    def matched(**kwargs):
        hits = mg.match_to_open_shutters(ra, dec, tr, msa_dir=DATA_DIR,
                                         **kwargs)
        return sorted(hits["input_index"])

    assert matched() == [0]
    np.testing.assert_allclose(mg.match_to_open_shutters(
        ra, dec, tr, msa_dir=DATA_DIR)["edge_distance_mas"], 20, atol=1)
    assert matched(margin_mas=-25) == [0, 1]
    assert matched(margin_mas=25) == []

    # error_margin scales with the exposure's position error (3 mas here)
    assert t["position_error_mas"] == mg.POSITION_ERROR_MAS["calibrators"]
    assert matched(error_margin=5) == [0]
    assert matched(error_margin=8) == []
    assert matched(error_margin=-8) == [0, 1]


def test_predict_y_centroid_follows_position():
    from jwst import datamodels
    from piratical.extract_1d import (predict_y_centroid, _slit_frame_y,
                                      _s2d_middle_wavelength)

    s2d = get_test_s2d()
    with datamodels.open(s2d) as m:
        ra, dec = m.source_ra, m.source_dec
        ny = m.data.shape[0]
        wav = _s2d_middle_wavelength(m.meta.wcs, m.data.shape)
        y_jwst = _slit_frame_y(m, wav)

    # The slit's own source is at its planned position in the shutter
    y = predict_y_centroid(s2d)
    assert abs(y - y_jwst) < 1e-6
    assert abs(predict_y_centroid(s2d, ra, dec) - y) < 1e-6

    # Another position 0.3 arcsec away along the slit moves ~3 pixels (or
    # off the end of the slit, which gives NaN)
    shifts = []
    for ddec in [-0.3, 0.3]:
        y2 = predict_y_centroid(s2d, ra, dec + ddec/3600.)
        assert np.isnan(y2) or 0 <= y2 <= ny - 1
        shifts.append(y2 - y)
    assert np.nanmax(np.abs(shifts)) > 2

    assert np.isnan(predict_y_centroid(s2d, ra + 1., dec))


@needs_carnall
def test_header_pointing_offsets(monkeypatch):
    """ With the input cal and MSA files available, the header pointing
    error of each exposure is measured from the MSA astrometry. """
    from jwst import datamodels
    from piratical.extract_1d import header_pointing_offsets

    s2d = get_test_s2d()
    monkeypatch.chdir(CARNALL_DIR)
    if not os.path.exists("cal_files"):
        pytest.skip("cal files not available")

    with datamodels.open(s2d) as m:
        offsets, mismatch = header_pointing_offsets(
            m, msa_dir="msa_files", return_dither_mismatch=True)

    # One offset per input exposure (and detector), small and consistent
    assert len(offsets) > 0
    assert not mismatch
    offsets = np.array(offsets)*3.6e6
    assert np.all(np.hypot(*offsets.T) < 300)
    assert np.ptp(offsets, axis=0).max() < 20


@needs_carnall
def test_pipeline_init_offline_shutter_matching(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in ["NIRSpec_all_exposures.fits", "NIRSpec_all_objects.fits"]:
        os.symlink(os.path.join(CARNALL_DIR, f), f)
    os.symlink(os.path.join(CARNALL_DIR, "msa_files"), "msa_files")

    # Header pointing needs MAST: check failure leaves the rows to retry
    monkeypatch.setattr(qna, "get_mast_s_regions", lambda *a, **k: None)

    cat = Table.read(os.path.join(CARNALL_DIR, "table2.fits"))

    cat_pipe = piratical.piratical_pipeline(cat, gratings=["PRISM"],
                                            match_method="catalogue",
                                            fixed_slit_mode=False)
    pipe = piratical.piratical_pipeline(cat, gratings=["PRISM"],
                                        match_method="both",
                                        fixed_slit_mode=False)

    assert os.path.exists(cache.path(cache.TRANSFORMS))
    assert not os.path.exists("input_catalogue_shutter_matches.fits")

    # Every catalogue match is kept, shutter matches only add to them
    key = ["ID_1", "msa_file_met_id"]
    cat_keys = set(map(tuple, cat_pipe.matched[key].values))
    both_keys = set(map(tuple, pipe.matched[key].values))
    assert cat_keys <= both_keys

    is_cat = pipe.matched["match_method"] == "catalogue"
    sh = pipe.matched[~is_cat]
    assert not set(map(tuple, sh[key].values)) & cat_keys

    # Shutter matches are added to the cut down MSA files as sources of
    # their own, primary in their slitlet in the dithers they're reduced in
    assert (sh["source_id"] >= pp.SHUTTER_SOURCE_ID_OFFSET).all()
    for row in sh.itertuples():
        msa = row.msametfl.strip()
        used = pipe.source_dithers[(msa, row.msa_metadata_id,
                                    row.source_id)]["used"]
        assert used

        # By default they're reduced in every dither they're found on an
        # open shutter in, even if shared or with contaminated backgrounds
        hits = pipe.shutter_hits
        hits = hits[(hits["msa_file"] == msa)
                    & (hits["source_id"] == row.source_id)
                    & (hits["msa_metadata_id"] == row.msa_metadata_id)]
        assert used == set(hits["dither_point_index"].astype(int))
        found = set()
        for path in glob.glob(f"rate_files/{msa}") + glob.glob(
                f"rate_files/pass*/{msa}"):
            shut = fits.getdata(path, "SHUTTER_INFO")
            mine = ((shut["source_id"] == row.source_id)
                    & (shut["primary_source"] == "Y")
                    & (shut["slitlet_id"] == row.slitlet_id))
            found |= set(shut["dither_point_index"][mine].tolist())
            src = fits.getdata(path, "SOURCE_INFO")
            assert row.source_id in src["source_id"]
        assert found == used

    assert set(pipe.slit_cat["match_method"]) <= {"catalogue", "shutters"}
    assert len(pipe.slit_cat) >= len(cat_pipe.slit_cat)


# ---------------------------------------------------- header pointing (tier 3)

def _synthetic_s_regions(tr, shift_arcsec=(0., 0.)):
    """ MAST-like slitlet outlines for each exposure in a transform table,
    computed from the transforms themselves, optionally offset. """
    shut, _ = mg.read_msa_tables(MSA_FILE)
    model = mg.load_default_shape_model()
    rows = []
    for t in tr.itertuples():
        sh = shut[(shut["msa_metadata_id"] == t.msa_metadata_id)
                  & (shut["dither_point_index"] == t.dither_point_index)]
        polys = []
        for _, g in sh.groupby("slitlet_id"):
            q = g["shutter_quadrant"].iloc[0]
            r = g["shutter_row"].mean()
            c0, c1 = g["shutter_column"].min(), g["shutter_column"].max()
            rr = np.array([r-0.5, r+0.5, r+0.5, r-0.5])
            cc = np.array([c0-0.5, c0-0.5, c1+0.5, c1+0.5])
            ra, dec = mg.shutter_to_sky(np.full(4, q), rr, cc,
                                        t._asdict(), model)
            ra = ra + shift_arcsec[0]/3600./np.cos(np.radians(dec))
            dec = dec + shift_arcsec[1]/3600.
            polys.append("POLYGON ICRS " + " ".join(
                f"{a:.9f} {d:.9f}" for a, d in zip(ra, dec)))
        rows.append(dict(
            fileSetName=f"jw01212005001_031{t.msa_metadata_id % 100:02d}"
                        f"_{t.dither_point_index:05d}",
            msametfl=t.msa_file, msametid=t.msa_metadata_id,
            patt_num=t.dither_point_index, s_region=" ".join(polys)))
    return pd.DataFrame(rows)


def _offsets_mas(t1, t2):
    model = mg.load_default_shape_model()
    q = np.repeat([1, 2, 3, 4], 20)
    r = np.tile(np.linspace(20, 340, 20), 4)
    c = np.tile(np.linspace(10, 160, 20), 4)
    ra1, dec1 = mg.shutter_to_sky(q, r, c, t1, model)
    ra2, dec2 = mg.shutter_to_sky(q, r, c, t2, model)
    return np.hypot((ra1 - ra2)*np.cos(np.radians(dec2)), dec1 - dec2)*3.6e6


def test_parse_s_region():
    s = ("POLYGON ICRS  1.0 2.0 1.1 2.0 1.1 2.1 "
         "POLYGON ICRS 3.0 4.0 3.1 4.0 3.1 4.1 3.0 4.1")
    polys = mg.parse_s_region(s)
    assert [p.shape for p in polys] == [(3, 2), (4, 2)]
    assert mg.parse_s_region(None) == []


@needs_msa
def test_fit_transform_to_polygons(msa_transforms):
    tr = msa_transforms
    sreg = _synthetic_s_regions(tr.iloc[[3]])
    shut, _ = mg.read_msa_tables(MSA_FILE)
    polys = mg.parse_s_region(sreg["s_region"].iloc[0])
    fit = mg.fit_transform_to_polygons(polys, shut, 195,
                                       mg.load_default_shape_model())
    assert fit is not None
    p, ra0, dec0, n, rms = fit
    assert n == len(polys)
    t = dict(a=p[0], b=p[1], tx=p[2], ty=p[3], ra0=ra0, dec0=dec0)
    assert np.max(_offsets_mas(t, tr.iloc[3])) < 2


@needs_msa
def test_pointing_transforms_visit_and_header(msa_transforms):
    tr = msa_transforms.copy()
    # Header pointing 0.3 arcsec off for every exposure in the visit
    sreg = _synthetic_s_regions(tr, shift_arcsec=(0.2, -0.22))

    # Config 196 has no calibrators, others in the visit are calibrated:
    # the visit correction should remove the header pointing error
    bad = tr["msa_metadata_id"] == 196
    fake = tr.copy()
    fake.loc[bad, "fit_ok"] = False
    fake.loc[bad, "astrometry"] = "none"
    new = mg.pointing_transforms(fake, sreg, msa_dir=DATA_DIR)
    assert len(new) == 1
    row = new.iloc[0]
    assert row["astrometry"] == "visit"
    assert row["fit_ok"] and row["msa_metadata_id"] == 196
    assert row["position_error_mas"] == mg.POSITION_ERROR_MAS["visit"]
    assert np.max(_offsets_mas(row, tr[bad].iloc[0])) < 10

    # No calibrated exposure in the visit: header pointing only
    fake = tr.copy()
    fake["fit_ok"] = False
    fake["astrometry"] = "none"
    new = mg.pointing_transforms(fake, sreg, msa_dir=DATA_DIR)
    assert len(new) == len(tr)
    assert (new["astrometry"] == "header").all()
    row = new[new["msa_metadata_id"] == 196].iloc[0]
    off = _offsets_mas(row, tr[bad].iloc[0])
    assert np.all(np.abs(off - 1000*np.hypot(0.2, 0.22)) < 10)


@needs_msa
def test_header_pointing_cache(tmp_path, monkeypatch, msa_transforms):
    monkeypatch.chdir(tmp_path)
    os.symlink(MSA_FILE, os.path.join(cache.msa_dir(),
                                      os.path.basename(MSA_FILE)))
    exp = pd.DataFrame({"msametfl": [os.path.basename(MSA_FILE)]})

    # Pretend config 196 had no calibrators
    real_fit = mg.fit_exposure_transforms

    def fit(files, **kwargs):
        t = real_fit(files, **kwargs)
        bad = t["msa_metadata_id"] == 196
        t.loc[bad, "fit_ok"] = False
        t.loc[bad, "astrometry"] = "none"
        return t

    monkeypatch.setattr(mg, "fit_exposure_transforms", fit)

    # MAST unavailable: rows are left to retry next time
    monkeypatch.setattr(qna, "get_mast_s_regions", lambda *a, **k: None)
    tr = qna.get_nirspec_msa_transforms(exp)
    assert not tr["pointing_checked"].any()
    assert (tr["astrometry"] != "header").all()

    sreg = _synthetic_s_regions(msa_transforms)
    calls = []

    def s_regions(files, **kwargs):
        calls.append(files)
        return sreg

    monkeypatch.setattr(qna, "get_mast_s_regions", s_regions)
    tr = qna.get_nirspec_msa_transforms(exp)
    assert len(calls) == 1
    assert (tr.loc[tr["astrometry"] == "visit", "msa_metadata_id"]
            == 196).all()
    assert (tr["astrometry"] == "visit").sum() == 1

    # Cached: no further queries
    tr2 = qna.get_nirspec_msa_transforms(exp)
    assert len(calls) == 1
    assert len(tr2) == len(tr)


# ------------------------------------------------- primary source passes

def _shutter_rows(rows):
    """ Columns of an MSA shutter table from (slitlet, dither, source,
    background, primary) rows, all in metadata ID 1. """
    sl, d, s, bkg, prim = (np.array(c) for c in zip(*rows))
    return dict(metadata_id=np.ones(len(rows), dtype=int), slitlet_id=sl,
                dither=d, source_id=s, background=bkg, primary=prim)


def test_assign_primary_sources():
    rows = _shutter_rows([
        # Slitlet 1: targets 10 (primary in dithers 1-2, then gone) and 11
        # (primary in dither 3), as in carnall2023b jw04233006002 slitlet 112
        (1, 1, 10, "N", "Y"), (1, 1, 11, "N", "N"),
        (1, 2, 10, "N", "Y"), (1, 2, 11, "N", "N"),
        (1, 3, 11, "N", "Y"), (1, 3, 0, "Y", "N"),
        # Slitlet 2: target 20 never primary, as in EXCELS slitlet 46
        (2, 1, 21, "N", "Y"), (2, 1, 20, "N", "N"),
        (2, 2, 21, "N", "Y"), (2, 2, 20, "N", "N"),
        # Slitlet 3: no targets
        (3, 1, 30, "N", "N"), (3, 1, 31, "N", "Y")])

    passes = mg.assign_primary_sources(
        rows["metadata_id"], rows["slitlet_id"], rows["dither"],
        rows["source_id"], rows["background"], rows["primary"],
        targets={(1, 10), (1, 11), (1, 20)})
    assert len(passes) == 2

    def primaries(rows_, prim):
        out = {}
        for r, p in zip(rows_, prim):
            if p:
                out[(rows["slitlet_id"][r], rows["dither"][r])] = \
                    rows["source_id"][r]
        return out

    # Pass 1 keeps every row but slitlet 1 in dither 3, where its target
    # (10) isn't, with the primary rows first (jwst takes the slit's
    # position from the first non-background row)
    rows1, prim1 = passes[0]
    assert sorted(rows1) == [0, 1, 2, 3] + list(
        range(6, len(rows["slitlet_id"])))
    assert np.all(np.diff(~prim1) >= 0)
    assert primaries(rows1, prim1) == {(1, 1): 10, (1, 2): 10,
                                       (2, 1): 20, (2, 2): 20, (3, 1): 31}

    # Pass 2 only has the second target's slitlet
    rows2, prim2 = passes[1]
    assert set(rows["slitlet_id"][rows2]) == {1}
    assert primaries(rows2, prim2) == {(1, 1): 11, (1, 2): 11, (1, 3): 11}


def test_restrict_backgrounds():
    """ A three shutter slitlet nodded over three dithers, modelled on
    RUBIES jw04233002002 slitlet 170: target 1 moves from shutter 11
    (dither 1) to 10 (2) and 12 (3). Target 2 (added from the input
    catalogue) is in shutter 12 in dither 2 only, where target 1 is in
    dither 3, so only dither 1 can be its background. Target 3, in its
    own slitlet, has other sources on its shutter in both other dithers,
    so it's dropped there. """
    cols = ["metadata_id", "slitlet_id", "dither", "source_id", "quadrant",
            "row", "column", "background", "primary"]
    rows = []
    for d, own in [(1, 11), (2, 10), (3, 12)]:
        for c in [10, 11, 12]:
            rows.append((1, 1, d, 1, 4, 239, c, "N" if c == own else "Y",
                         "Y" if c == own else "N"))
    rows.append((1, 1, 2, 2, 4, 239, 12, "N", "N"))
    for d, src in [(1, 3), (2, 4), (3, 5)]:
        rows.append((1, 2, d, src, 4, 100, 50, "N", "Y"))
    t = {c: np.array(v) for c, v in zip(cols, zip(*rows))}

    targets = {(1, 1), (1, 2), (1, 3)}
    passes = mg.assign_primary_sources(
        t["metadata_id"], t["slitlet_id"], t["dither"], t["source_id"],
        t["background"], t["primary"], targets)
    args = [t[c] for c in cols[:-1]]
    out, restricted, dropped = mg.restrict_backgrounds(
        passes, *args, targets=targets)

    def prim(rows_, primary):
        return {(int(t["slitlet_id"][i]), int(t["dither"][i]),
                 int(t["source_id"][i])) for i in rows_[primary]}

    # Target 1 keeps all its background nods in dithers 1 and 2, but in
    # dither 3 target 2 is on its shutter (12) in dither 2. Target 2 has
    # target 1 on its shutter in dither 3. Both use dither 1 only, in one
    # extra pass (they're in different exposures).
    assert prim(*out[0]) == {(1, 1, 1), (1, 2, 1)}
    assert prim(*out[1]) == set()
    assert len(restricted) == 1
    rows_r, primary_r, bkg = restricted[0]
    assert prim(rows_r, primary_r) == {(1, 3, 1), (1, 2, 2)}
    assert bkg == {(1, 3): (1,), (1, 2): (1,)}
    assert np.all(np.diff(~primary_r) >= 0)

    # Target 3 has sources 4 and 5 on its shutter in its other dithers
    assert dropped == [(1, 1, 3)]
    assert not any(k[2] == 3 for p in out for k in prim(*p))

    # Sources found on a shutter (occupied) also stop it being used
    out, restricted, _ = mg.restrict_backgrounds(
        passes, *args, targets={(1, 1)},
        occupied={(1, 2, 4, 239, 11): {99}, (1, 3, 4, 239, 10): {1}})
    assert (1, 2, 1) in prim(*out[0])
    assert [r[2] for r in restricted] == [{(1, 1): (3,), (1, 3): (1,)}]

    # A source just across the bar from target 2's position (shutter 12,
    # near shutter 11) in dither 1 also stops it being used, unless the
    # clearance is 0
    y = np.full(len(rows), 0.5)
    y[t["source_id"] == 2] = 0.1
    near = {(1, 1, 4, 239, 11): {7: 0.9}}
    _, restricted, dropped = mg.restrict_backgrounds(
        passes, *args, targets={(1, 2)}, occupied=near, y_in_shutter=y)
    assert dropped == [(1, 2, 2)] and not restricted
    _, restricted, dropped = mg.restrict_backgrounds(
        passes, *args, targets={(1, 2)}, occupied=near, y_in_shutter=y,
        clearance=0.)
    assert not dropped and restricted[0][2] == {(1, 2): (1,)}


def test_unify_slit_sources():
    msa = "jw01234001001_01_msa.fits"
    a, b, c = (1, msa, 1, 5), (1, msa, 1, 6), (1, msa, 1, 7)
    slits = [
        # Primary source 100 in two dithers, 101 in one -> 100, but the
        # background slit isn't merged (it's calibrated as extended)
        (a, "1234_100", 100, "POINT"), (a, "1234_100", 100, "POINT"),
        (a, "1234_101", 101, "POINT"), (a, "1234_BKG5", 5, "EXTENDED"),
        # Target 300 is chosen over the more common 200, and an extended
        # source isn't merged with point sources
        (b, "1234_200", 200, "POINT"), (b, "1234_200", 200, "POINT"),
        (b, "1234_300", 300, "POINT"), (b, "1234_400", 400, "EXTENDED"),
        (c, "1234_BKG7", 7, "EXTENDED")]
    keys, names, ids, types = zip(*slits)
    aliases = [n.split("_")[1] for n in names]

    chosen = mg.unify_slit_sources(keys, names, ids, aliases, types,
                                   targets={(msa, 1, 300)})
    assert [name for name, _, _ in chosen] == [
        "1234_100", "1234_100", "1234_100", "1234_BKG5",
        "1234_300", "1234_300", "1234_300", "1234_400", "1234_BKG7"]
    assert chosen[2] == ("1234_100", 100, "100")


def test_s2d_input_sources(tmp_path):
    pipe = object.__new__(pp.piratical_pipeline)
    msa = "jw01234001001_01_msa.fits"
    shut_id = pp.SHUTTER_SOURCE_ID_OFFSET + 7
    pipe.slit_cat = pd.DataFrame({
        "id": ["cat", "cat_other_config", "shut", "shut_other"],
        "msa_file": [msa] * 4, "msa_meta_id": [1, 2, 1, 1],
        "slit_id": [-1, -1, 5, 5], "ra": [0.] * 4, "dec": [0.] * 4,
        "match_method": ["catalogue", "catalogue", "shutters", "shutters"],
        "source_id": [300, 300, shut_id, shut_id + 1],
        "msa_ra": [0.] * 4, "msa_dec": [0.] * 4})
    pipe.slit_cat.index = ["x"] * 4

    s2d = str(tmp_path / "s2d.fits")
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU()])
    hdul[0].header["MSAMETID"] = 1
    hdul[0].header["MSAMETFL"] = msa
    hdul[1].header.update(SLITID=5, SRCNAME="1234_300", SOURCEID=300)
    hdul.writeto(s2d)

    # Slitlet 5 in pass 1 and slitlet 9 in pass 2 were given source 300.
    # Shutter matches are sources of their own, so they only go to their
    # own source's s2d files, even in the same slitlet
    components = {"1234_300": {(1, msa, 1, 5), (2, msa, 1, 9)}}
    ids = pipe.s2d_input_sources(s2d, components)["id"]
    assert list(ids) == ["cat"]

    hdul[1].header.update(SRCNAME=f"1234_{shut_id}", SOURCEID=shut_id)
    hdul.writeto(s2d, overwrite=True)
    components = {f"1234_{shut_id}": {(2, msa, 1, 5)}}
    assert list(pipe.s2d_input_sources(s2d, components)["id"]) == ["shut"]


def test_s2d_input_sources_fixed_slits(tmp_path):
    """ Fixed slit mode s2d files (SLTNAME and SOURCEID only) go to the
    sources matched to their slit, and fixed slit targets added to MSA
    files to their source ID. """
    pipe = object.__new__(pp.piratical_pipeline)
    config = pp.fixed_slit_mode_config("jw02285002001_03104_00001")
    msa = "jw01234001001_01_msa.fits"
    pipe.slit_cat = pd.DataFrame({
        "id": ["in_s200a1", "in_s400a1", "msa_fs"],
        "msa_file": [config, config, msa], "msa_meta_id": [0, 0, 1],
        "slit_id": [-101, -103, -102], "ra": [0.] * 3, "dec": [0.] * 3,
        "match_method": ["fixed_slit_mode", "fixed_slit_mode",
                         "fixed_slit"],
        "source_id": [1, 13, 900000005],
        "msa_ra": [0.] * 3, "msa_dec": [0.] * 3})
    pipe.slit_cat.index = ["x"] * 3

    sci = fits.Header({"SLTNAME": "S200A1", "SOURCEID": 1})
    assert pp.cal_slit_id(sci) == -101
    name = pp.fs_mode_source_name(sci)

    s2d = str(tmp_path / "fs_s2d.fits")
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(header=sci)])
    hdul[0].header["EXP_TYPE"] = "NRS_FIXEDSLIT"
    hdul.writeto(s2d)
    components = {name: {(1, config, 0, -101)},
                  "FS_13": {(1, config, 0, -103)}}
    assert list(pipe.s2d_input_sources(s2d, components)["id"]) == \
        ["in_s200a1"]

    s2d = str(tmp_path / "msa_fs_s2d.fits")
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU()])
    hdul[0].header.update(MSAMETID=1, MSAMETFL=msa)
    # jwst gives fixed slits in MSA data small positive SLITIDs
    hdul[1].header.update(SLTNAME="S200A2", SLITID=2,
                          SRCNAME="1234_900000005", SOURCEID=900000005)
    assert pp.cal_slit_id(hdul[1].header) == -102
    hdul.writeto(s2d)
    components = {"1234_900000005": {(1, msa, 1, -102)}}
    assert list(pipe.s2d_input_sources(s2d, components)["id"]) == ["msa_fs"]


# ------------------------------------------------------------- fixed slits

from piratical import fixed_slits as fsl

FS_MSA_FILE = os.path.join(CARNALL_DIR, "msa_files",
                           "jw05734002001_01_msa.fits")


def test_fixed_slit_geometry():
    g = fsl.load_fixed_slit_geometry()
    width, length = g.size("S200A1")
    assert 0.18 < width < 0.21 and 3.2 < length < 3.4
    assert 0.38 < g.size("S400A1")[0] < 0.41

    x, y = np.array([0.3, -0.1]), np.array([-0.4, 0.2])
    np.testing.assert_allclose(g.to_slit("S200A2", *g.to_uv("S200A2", x, y)),
                               (x, y), atol=1e-10)

    # Edge distances: centre, across the narrow axis, outside
    d = fsl.slit_edge_distance(g, "S200A1", [0., 0.5, 0.75], [0., 0., 0.])
    np.testing.assert_allclose(d[:2], [500.*width, 0.], atol=1e-6)
    assert d[2] < 0


def test_fixed_slit_ids_and_passes():
    assert fsl.fixed_slit_id("S200A1") == -101
    assert fsl.fixed_slit_id("s200b1") == -105

    shut = np.array([(5, b"NONE"), (-1, b"S400A1"), (-1, b"S200A2")],
                    dtype=[("slitlet_id", "i2"), ("fixed_slit", "S7")])
    assert list(fsl.msa_slit_ids(shut)) == [5, -103, -102]

    # Source 1 shares S200A1 with a planned target in dither 1, source 2
    # shares it with source 1 in dither 2, source 3 is elsewhere
    hits = pd.DataFrame({
        "source_id": [1, 1, 2, 3],
        "msa_metadata_id": [7, 7, 7, 7],
        "dither_point_index": [1, 2, 2, 1],
        "fixed_slit": ["S200A1", "S200A1", "S200A1", "S400A1"]})
    passes = fsl.fixed_slit_passes(hits, {1: {(7, 1, "S200A1")}})
    assert passes == {1: 2, 2: 1, 3: 1}


def _fake_fixed_slit_exposures(phi_deg, header_offset, yoffsets, subarray,
                               ta, ra0=53.1, dec0=-27.8, primary="S200A1"):
    """ Fixed slit mode exposure rows like get_nirspec_fixed_slit_exposures
    gives, with slit outlines (RA, Dec bounding boxes) made from a known
    rotation, placing the target at its planned position, and a header
    pointing offset (arcsec, xi, eta). """
    g = fsl.load_fixed_slit_geometry()
    phi = np.radians(phi_deg)
    rows = []
    for k, yoff in enumerate(yoffsets):
        ut, vt = g.ideal_to_uv(primary, 0., yoff)
        a, b = np.cos(phi), np.sin(phi)
        header = {"a": a, "b": b, "ra0": ra0, "dec0": dec0,
                  "tx": -(a*ut - b*vt) + header_offset[0],
                  "ty": -(b*ut + a*vt) + header_offset[1]}
        polys = []
        for slit in fsl.subarray_slits(subarray):
            x = np.array([-0.5, 0.5, 0.5, -0.5])
            y = fsl.OUTLINE_Y*np.array([-1, -1, 1, 1])
            ra, dec = fsl.uv_to_sky(*g.to_uv(slit, x, y), header)
            box = [(ra.min(), dec.min()), (ra.max(), dec.min()),
                   (ra.max(), dec.max()), (ra.min(), dec.max())]
            polys.append("POLYGON ICRS " + " ".join(f"{r:.9f} {d:.9f}"
                                                    for r, d in box))
        rows.append({"fileSetName": f"jw09999001001_03104_0000{k+1}_nrs1",
                     "fxd_slit": primary, "targ_ra": ra0, "targ_dec": dec0,
                     "xoffset": 0., "yoffset": yoff, "patt_num": k + 1,
                     "subarray": subarray, "ta": ta,
                     "s_region": " ".join(polys)})
    return pd.DataFrame(rows)


def test_fixed_slit_mode_transforms_recover_rotation():
    """ A nodded, full-frame visit with target acquisition: the rotation
    comes from the outline centres, the target lands at its planned
    position in its slit and the header offset is measured. """
    exp = _fake_fixed_slit_exposures(37., (0.12, -0.08), [-0.6, 0., 0.6],
                                     "FULL", ta=True)
    tr = fsl.fixed_slit_mode_transforms(exp)
    assert tr["fit_ok"].all() and len(tr) == 3
    np.testing.assert_allclose(tr["a"], np.cos(np.radians(37.)), atol=1e-5)
    np.testing.assert_allclose(tr["b"], np.sin(np.radians(37.)), atol=1e-5)
    assert (tr["astrometry"] == "target_acq").all()
    np.testing.assert_allclose(tr["header_dxi_mas"], 120., atol=2.)
    np.testing.assert_allclose(tr["header_deta_mas"], -80., atol=2.)
    assert tr["slits"].iloc[0] == ",".join(fsl.FIXED_SLITS)
    assert list(tr["dither_point_index"]) == [1, 2, 3]

    # The target is in S200A1 in every nod, at its planned position
    hits = fsl.match_to_fixed_slits([53.1], [-27.8], tr)
    assert set(hits["fixed_slit"]) == {"S200A1"} and len(hits) == 3
    g = fsl.load_fixed_slit_geometry()
    for yoff, (_, h) in zip([-0.6, 0., 0.6], hits.iterrows()):
        np.testing.assert_allclose(
            (h["x_slit"], h["y_slit"]),
            g.to_slit("S200A1", *g.ideal_to_uv("S200A1", 0., yoff)),
            atol=1e-4)

    # The header pointing puts the target where the header WCS does
    t = tr.iloc[1]
    ra, dec = fsl.header_frame_position(53.1, -27.8, t)
    xi, eta = fsl.tangent_plane(np.atleast_1d(ra), np.atleast_1d(dec),
                                53.1, -27.8)
    np.testing.assert_allclose([xi[0], eta[0]], [0.12, -0.08], atol=2e-3)


def test_fixed_slit_mode_single_pointing():
    """ One full-frame exposure without target acquisition: the rotation
    comes from the outlines of the different slits, and the header
    pointing is used. A single centred slit is ambiguous (its outline is
    the same rotated by -phi or 180 deg) so isn't trusted. """
    exp = _fake_fixed_slit_exposures(-63., (0.2, 0.1), [0.], "FULL",
                                     ta=False)
    tr = fsl.fixed_slit_mode_transforms(exp)
    t = tr.iloc[0]
    assert t["fit_ok"] and t["astrometry"] == "header"
    assert t["position_error_mas"] == fsl.FS_POSITION_ERROR_MAS["header"]
    assert abs(np.degrees(np.arctan2(t["b"], t["a"])) + 63.) < 1e-3
    np.testing.assert_allclose(t["header_offset_mas"], np.hypot(200, 100),
                               atol=2.)
    # The transform follows the header, so the target is 0.22" off
    # its planned position, and header_frame_position does nothing
    hit = fsl.match_to_fixed_slits([53.1], [-27.8], tr)
    assert list(hit["fixed_slit"]) == ["S200A1"]
    assert fsl.header_frame_position(53.1, -27.8, t) == (53.1, -27.8)

    exp = _fake_fixed_slit_exposures(-63., (0.2, 0.1), [0.], "SUBS200A1",
                                     ta=False)
    assert not fsl.fixed_slit_mode_transforms(exp)["fit_ok"].any()

    # Outlines far from where the header should put them aren't trusted
    exp = _fake_fixed_slit_exposures(-63., (8., 0.), [0., 0.6], "FULL",
                                     ta=True)
    assert not fsl.fixed_slit_mode_transforms(exp)["fit_ok"].any()


@pytest.mark.skipif(not os.path.exists(FS_MSA_FILE),
                    reason="MSA file with fixed slit targets not available")
def test_planned_fixed_slit_targets_land_in_their_slits():
    tr = mg.fit_exposure_transforms([FS_MSA_FILE])
    shut, src = mg.read_msa_tables(FS_MSA_FILE)
    fs = shut[shut["fixed_slit"].astype(str).str.strip()
              .isin(fsl.FIXED_SLITS)]
    assert len(fs)
    targets = src[src["source_id"].isin(fs["source_id"])]

    hits = fsl.match_to_fixed_slits(targets["ra"].values,
                                    targets["dec"].values, tr,
                                    ids=targets["source_id"].values)

    found = set(zip(hits["input_index"], hits["msa_metadata_id"],
                    hits["dither_point_index"], hits["fixed_slit"]))
    for row in fs.itertuples():
        if not tr[(tr["msa_metadata_id"] == row.msa_metadata_id)
                  & (tr["dither_point_index"] == row.dither_point_index)
                  ]["fit_ok"].any():
            continue
        assert (row.source_id, row.msa_metadata_id, row.dither_point_index,
                row.fixed_slit.strip()) in found

    # Centred across the slit, to the precision of the astrometry
    width = fsl.load_fixed_slit_geometry().size("S200A1")[0]
    assert np.all(np.abs(hits["x_slit"])*width < 0.02)


@needs_carnall
def test_pipeline_init_offline_fixed_slits(tmp_path, monkeypatch):
    from jwst.assign_wcs.nirspec import get_open_msa_slits

    monkeypatch.chdir(tmp_path)
    for f in ["NIRSpec_all_exposures.fits", "NIRSpec_all_objects.fits"]:
        os.symlink(os.path.join(CARNALL_DIR, f), f)
    os.symlink(os.path.join(CARNALL_DIR, "msa_files"), "msa_files")
    monkeypatch.setattr(qna, "get_mast_s_regions", lambda *a, **k: None)

    # Put two extra sources in the S200A1 slit of a PRISM exposure
    msa = "jw04106007001_01_msa.fits"
    tr = mg.fit_exposure_transforms([os.path.join("msa_files", msa)])
    exp = Table.read("NIRSpec_all_exposures.fits").to_pandas()
    exp = qna.decode_bytes(exp)
    prism = exp[(exp["msametfl"].str.strip() == msa)
                & (exp["grating"].str.strip() == "PRISM")]
    metid = int(prism["msametid"].iloc[0])
    t = tr[(tr["msa_metadata_id"] == metid)
           & (tr["dither_point_index"] == 1)].iloc[0]

    g = fsl.load_fixed_slit_geometry()
    pos = [fsl.uv_to_sky(*g.to_uv("S200A1", x, y), t)
           for x, y in [(0.1, 0.2), (-0.2, -0.1)]]
    cat = Table({"ID": [99999, 99998], "RA": [float(p[0]) for p in pos],
                 "DEC": [float(p[1]) for p in pos]})

    pipe = piratical.piratical_pipeline(cat, gratings=["PRISM"],
                                        match_method="shutters",
                                        fixed_slit_mode=False)

    fs = pipe.matched[pipe.matched["match_method"] == "fixed_slit"]
    assert set(fs["ID_1"]) == {99999, 99998}
    assert set(fs["slitlet_id"]) == {-101}
    assert set(pipe.slit_cat["slit_id"]) == {-101}
    assert set(pipe.slit_cat["msa_ra"]) == set(cat["RA"])

    # The sources share the slit, so the second goes in a second pass
    assert msa in pipe.extra_l2_passes[2]

    expected = {99999: (0.1, 0.2), 99998: (-0.2, -0.1)}
    seen = set()
    for path in [f"rate_files/{msa}", f"rate_files/pass2/{msa}"]:
        slits = get_open_msa_slits(4106, path, metid, 1)
        fs_slits = [s for s in slits if s.quadrant == 5]
        assert len(fs_slits) == 1
        s = fs_slits[0]
        assert s.name == "S200A1" and s.slit_id == -101
        alias = int(s.source_alias)
        np.testing.assert_allclose((s.source_xpos, s.source_ypos),
                                   expected[alias], atol=1e-4)
        assert s.stellarity == -1
        seen.add(alias)
    assert seen == {99999, 99998}


def test_l2_asn_files_renamed_on_mast(tmp_path, monkeypatch):
    """ Level 2 association files missing from MAST (renamed when it
    reprocesses a program) are replaced by the current ones, for the
    detectors being reduced only. """
    monkeypatch.chdir(tmp_path)
    os.makedirs("rate_files")
    pipe = object.__new__(pp.piratical_pipeline)
    pipe.all_exp = pd.DataFrame({
        "fileSetName": ["jw01286001001_11101_00001"] * 2
        + ["jw01286001001_11101_00002"] * 2,
        "asntable": ["old_00066_asn.json", "old_00063_asn.json",
                     "old_00065_asn.json", "old_00062_asn.json"]})
    pipe.uncal_files = ["jw01286001001_11101_00001_nrs1_uncal.fits",
                        "jw01286001001_11101_00002_nrs1_uncal.fits"]
    pipe.req_l2_asn_files = list(pipe.all_exp["asntable"])

    def fake_download(filename, out_dir, **kwargs):
        if filename.startswith("old"):
            return False
        with open(os.path.join(out_dir, filename), "w") as f:
            json.dump({"products": []}, f)
        return True

    queried = []

    def fake_current(file_set_names):
        queried.extend(file_set_names)
        return pd.DataFrame({
            "fileSetName": ["jw01286001001_11101_00001"] * 2
            + ["jw01286001001_11101_00002"] * 2,
            "detector": ["NRS1", "NRS2", "NRS1", "NRS2"],
            "asntable": ["new_00066_asn.json", "new_00063_asn.json",
                         "new_00065_asn.json", "new_00062_asn.json"]})

    ran = []

    class FakeSpec2:
        def run(self, asn):
            ran.append(os.path.basename(asn))

    monkeypatch.setattr(reduction, "download_mast_file", fake_download)
    monkeypatch.setattr(reduction, "get_current_l2_asn_files", fake_current)
    monkeypatch.setattr(reduction, "Spec2Pipeline", FakeSpec2)

    pipe.run_l2_pipeline()
    assert sorted(queried) == ["jw01286001001_11101_00001",
                               "jw01286001001_11101_00002"]
    assert sorted(ran) == ["new_00065_asn.json", "new_00066_asn.json"]


# ------------------------------------------------------ detector prediction

def test_drop_empty_detectors(tmp_path, monkeypatch, capsys):
    """ Only the predicted detectors of MSA exposures are kept, using the
    MSA files of all their level 2 passes, both where the prediction
    fails, and both for fixed slit mode exposures. """
    monkeypatch.chdir(tmp_path)
    pipe = object.__new__(pp.piratical_pipeline)
    req_exp = pd.DataFrame({
        "fileSetName": ["jw00001001001_03101_00001",
                        "jw00001001001_03101_00002",
                        "jw00001001001_05101_00001",
                        "jw00002001001_03101_00001",
                        "jw00003001001_03101_00001"],
        "msametfl": ["jw00001001001_01_msa.fits"] * 3
        + ["jw00002001001_01_msa.fits", ""],
        "msametid": [1, 1, 1, 2, 0],
        "grating": ["PRISM", "PRISM", "G395H", "G140M", "G235M"],
        "filter-pupil": ["CLEAR", "CLEAR", "F290LP", "F100LP", "F170LP"]})
    pipe.uncal_files = [f"{f}_{d}_uncal.fits" for f in req_exp["fileSetName"]
                        for d in ["nrs1", "nrs2"]]
    pipe.extra_l2_passes = {2: {"jw00001001001_01_msa.fits": {1}}}

    calls = []

    def fake_predict(files, metid, grating, filt, program):
        calls.append((tuple(files), metid, grating, filt, program))
        return {"PRISM": {"NRS1"}, "G395H": {"NRS1", "NRS2"},
                "G140M": None}[grating]

    monkeypatch.setattr(msa_files, "predict_detectors", fake_predict)
    pipe.drop_empty_detectors(req_exp)

    assert pipe.uncal_files == [
        "jw00001001001_03101_00001_nrs1_uncal.fits",
        "jw00001001001_03101_00002_nrs1_uncal.fits",
        "jw00001001001_05101_00001_nrs1_uncal.fits",
        "jw00001001001_05101_00001_nrs2_uncal.fits",
        "jw00002001001_03101_00001_nrs1_uncal.fits",
        "jw00002001001_03101_00001_nrs2_uncal.fits",
        "jw00003001001_03101_00001_nrs1_uncal.fits",
        "jw00003001001_03101_00001_nrs2_uncal.fits"]

    # One prediction per configuration and grating, with the pass files
    assert len(calls) == 3
    assert calls[0] == (("rate_files/jw00001001001_01_msa.fits",
                         "rate_files/pass2/jw00001001001_01_msa.fits"),
                        1, "PRISM", "CLEAR", 1)
    assert calls[2][0] == ("rate_files/jw00002001001_01_msa.fits",)
    assert "8 of the 10 detector exposures" in capsys.readouterr().out


def test_l2_skips_associations_of_dropped_detectors(tmp_path, monkeypatch):
    """ Level 2 associations whose science exposure is a detector that
    isn't being reduced aren't run. """
    monkeypatch.chdir(tmp_path)
    os.makedirs("rate_files")
    pipe = object.__new__(pp.piratical_pipeline)
    pipe.all_exp = pd.DataFrame({"fileSetName": ["jw00001001001_03101_00001"]
                                 * 2, "asntable": ["a_asn.json",
                                                   "b_asn.json"]})
    pipe.uncal_files = ["jw00001001001_03101_00001_nrs1_uncal.fits"]
    pipe.req_l2_asn_files = ["a_asn.json", "b_asn.json"]

    def fake_download(filename, out_dir, **kwargs):
        det = {"a_asn.json": "nrs1", "b_asn.json": "nrs2"}[filename]
        members = [{"expname": f"jw00001001001_03101_0000{i}_{det}_rate.fits",
                    "exptype": t} for i, t in [(1, "science"),
                                               (2, "background")]]
        with open(os.path.join(out_dir, filename), "w") as f:
            json.dump({"products": [{"name": "x", "members": members}]}, f)
        return True

    ran = []

    class FakeSpec2:
        def run(self, asn):
            ran.append(os.path.basename(asn))

    monkeypatch.setattr(reduction, "download_mast_file", fake_download)
    monkeypatch.setattr(reduction, "Spec2Pipeline", FakeSpec2)

    pipe.run_l2_pipeline()
    assert ran == ["a_asn.json"]


HAINLINE_MSA = os.path.join(DATA_DIR, "hainline_114175", "rate_files",
                            "jw01286001001_02_msa.fits")


@pytest.mark.uses_detector_prediction
@pytest.mark.skipif(not (os.path.exists(HAINLINE_MSA)
                         and os.environ.get("CRDS_PATH")),
                    reason="needs a cut down MSA file and a CRDS cache")
def test_predict_detectors_fixed_slit():
    """ The S400A1 fixed slit spectrum (centred in the dispersion
    direction) is on NRS1 only for the prism and medium resolution
    gratings, and spans both detectors for G395H. """
    from piratical.detector_coverage import predict_detectors

    for grating, filt, expected in [("PRISM", "CLEAR", {"NRS1"}),
                                    ("G395M", "F290LP", {"NRS1"}),
                                    ("G395H", "F290LP", {"NRS1", "NRS2"})]:
        assert predict_detectors([HAINLINE_MSA], 155, grating, filt,
                                 1286) == expected


# ---------------------------------------------------------- visit status

def test_bad_visits():
    exp = pd.DataFrame({
        "visitsta": ["SUCCESSFUL", "SUCCESSFUL", "FAILED", "", None],
        "pcs_mode": ["FINEGUIDE", "COARSE", "FINEGUIDE", "", "MOVING"]})
    bad, reasons = qna.bad_visits(exp)
    assert list(bad) == [False, True, True, False, False]
    assert reasons[1] == "pointing mode COARSE"
    assert reasons[2] == "visit status FAILED"

    # Tables cached without the status columns count as good
    bad, _ = qna.bad_visits(pd.DataFrame({"fileSetName": ["a", "b"]}))
    assert not bad.any()


def test_old_exposure_tables_need_update():
    Table({"fileSetName": ["a"]}).write(cache.path(cache.EXPOSURES))
    assert REAL_NEEDS_UPDATE(cache.EXPOSURES, None)
    cache.record_update(cache.EXPOSURES)
    assert not REAL_NEEDS_UPDATE(cache.EXPOSURES, None)
