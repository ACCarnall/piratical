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

DATA_DIR = os.environ.get("PIRATICAL_TEST_DATA",
                          os.path.expanduser("~/Documents/work/"
                                             "nirspec_pipeline"))
CARNALL_DIR = os.path.join(DATA_DIR, "carnall2023b")
MSA_FILE = os.path.join(DATA_DIR, "jw01212005001_01_msa.fits")

needs_msa = pytest.mark.skipif(not os.path.exists(MSA_FILE),
                               reason="test MSA file not available")
needs_carnall = pytest.mark.skipif(
    not os.path.exists(os.path.join(CARNALL_DIR, "NIRSpec_all_objects.fits")),
    reason="carnall2023b test data not available")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """ Fail any test that tries to reach MAST. """
    def blocked(*args, **kwargs):
        raise AssertionError("test attempted a network request")
    monkeypatch.setattr(requests, "get", blocked)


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
                                             y_tolerance=tol,
                                             out_dir=str(tmp_path))
        assert abs(result["x"][1] - y_start) <= tol + 1e-9

    out = tmp_path / os.path.basename(s2d).replace("s2d.fits", "x1d.txt")
    assert out.exists()
    assert np.all(np.isfinite(spec1d[:, 1]))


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

    pipe = piratical.piratical_pipeline(cat, gratings=["PRISM"])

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
        {"id": ["gal1"]}, index=["7_1_jw01234001001_01_msa.fits"])

    def fake_spec3(asn_file, input_dir, output_dir, save_results):
        with open(asn_file) as f:
            asn = json.load(f)
        name = asn["products"][0]["name"].format(source_id="s00042")
        hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU()])
        hdul[0].header["MSAMETID"] = 1
        hdul[0].header["MSAMETFL"] = "jw01234001001_01_msa.fits"
        hdul[1].header["SLITID"] = 7
        hdul.writeto(os.path.join(output_dir, name + "_s2d.fits"))

    monkeypatch.setattr(pp.Spec3Pipeline, "call", fake_spec3)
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

        assert sorted(os.listdir("s2d_files")) == [
            "gal1_G140M-F070LP_jw01234001001_s2d.fits",
            "gal1_G140M_jw01234001001_s2d.fits"]
