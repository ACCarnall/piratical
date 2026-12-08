""" Geometry of the NIRSpec micro-shutter assembly (MSA) on the sky.

Used to test whether sky positions fall on open MSA shutters, independently
of which sources the PI listed in their MSA metadata file. This finds
input catalogue sources which landed on open shutters serendipitously, as
well as those which were targeted.

How it works
------------
The MSA shutter grid is fixed, so a single "shape model" maps fractional
shutter coordinates (quadrant, row, column) to a focal plane position (u, v)
in arcsec for every exposure. The shape model is a cubic polynomial per
quadrant, learned from the planned source positions in a large number of
archival MSA files (see learn_msa_shape_model).

Each exposure (MSA configuration + dither position) then only needs a
4-parameter similarity transform (scale, rotation, two shifts) from (u, v)
to the sky. This is fitted to the planned in-shutter positions of the
sources listed in the MSA file, so at least 2 listed sources are needed.
Those sources are only used as astrometric calibrators: once the transform
is known, any sky position can be tested against any open shutter.

The planned positions come from the MSA planning tool, which places the
MSA on the PI's catalogue frame, and target acquisition then aligns the
MSA to that same frame. In tests on archival data these positions agree
with the measured spectral traces to a few mas, whereas the pointing in
the exposure headers is typically ~50 mas off. Positions found here are
therefore in the frame of the PI's catalogue, so input catalogues must be
on (or corrected to) a matching astrometric frame.

Accuracy from leave-one-out tests on ~1.5 million archival calibrators:
median 0.3 mas, 99th percentile 3 mas, with 99.98 per cent of sources
placed in the correct shutter.

Exposures with fewer than 2 listed sources (~2.6 per cent of the archive)
fall back on the exposure's header pointing, read from the outlines of the
open slitlets which MAST provides for each exposure (the s_region column,
computed from the header WCS). The shape model is fitted to these outlines
(see fit_transform_to_polygons). Two cases:

- "visit": another exposure in the same visit has calibrators. The
  difference between its header pointing and its calibrated transform is
  applied to the header pointing of the uncalibrated exposure, which
  removes most of the pointing error as it is shared within a visit
  (1-3 mas for the same MSA configuration, 10-25 mas for different ones).
- "header": header pointing alone, typically wrong by 40 mas and by up to
  ~175 mas (99th percentile), comparable to the 100 mas half width of the
  open area of a shutter, so these matches are only ever "uncertain".

Every match carries its "astrometry" type and a position_error_mas, which
is subtracted from its distance inside the open area when deciding whether
a match is secure.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd

from astropy.io import fits
from astropy.table import Table

from .query_nirspec_archive import VIRTUAL_ID_OFFSET
from . import cache

__all__ = ["MSAShapeModel", "load_default_shape_model", "read_msa_tables",
           "get_calibrators", "learn_msa_shape_model",
           "fit_exposure_transforms", "match_to_open_shutters",
           "combinable_observation_groups", "assign_primary_sources",
           "restrict_backgrounds", "unify_slit_sources",
           "pointing_transforms", "fit_transform_to_polygons",
           "parse_s_region", "POSITION_ERROR_MAS",
           "OPEN_FRACTION_ROW", "OPEN_FRACTION_COL", "PITCH_ROW_MAS",
           "PITCH_COL_MAS"]

N_ROWS, N_COLS = 365, 171

# Approximate shutter pitch on the sky (mas) and the fraction of each pitch
# which is open (0.20 x 0.46 arcsec open area per 0.268 x 0.530 pitch).
PITCH_ROW_MAS, PITCH_COL_MAS = 268., 530.
OPEN_FRACTION_ROW = 0.20/0.268
OPEN_FRACTION_COL = 0.46/0.530

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "data",
                                  "msa_shape_model.json")

EXPOSURE_KEYS = ["msa_file", "msa_metadata_id", "dither_point_index"]

# Approximate 99th percentile position errors for each type of astrometry,
# from tests on archival exposures with calibrators
POSITION_ERROR_MAS = {"calibrators": 3., "visit": 25., "header": 175.}


# ---------------------------------------------------------------- helpers

def _poly(x, y, deg):
    """ 2D polynomial design matrix with all terms up to degree deg. """
    return np.stack([x**i * y**(d - i) for d in range(deg + 1)
                     for i in range(d + 1)], axis=-1)


def _poly_degree(n_coeffs):
    return int(round((np.sqrt(8*n_coeffs + 1) - 3)/2))


def _norm_rc(row, col):
    return (row - 183.)/183., (col - 86.)/86.


def tangent_plane(ra, dec, ra0, dec0):
    """ Gnomonic projection about (ra0, dec0), returns (xi, eta) in arcsec,
    with xi increasing to the east. """
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    cosc = (np.sin(dec0)*np.sin(dec)
            + np.cos(dec0)*np.cos(dec)*np.cos(ra - ra0))
    xi = np.cos(dec)*np.sin(ra - ra0)/cosc
    eta = (np.cos(dec0)*np.sin(dec)
           - np.sin(dec0)*np.cos(dec)*np.cos(ra - ra0))/cosc
    return np.degrees(xi)*3600., np.degrees(eta)*3600.


def inverse_tangent_plane(xi, eta, ra0, dec0):
    """ Inverse of tangent_plane, returns (ra, dec) in degrees. """
    xi, eta = np.radians(np.asarray(xi)/3600.), np.radians(np.asarray(eta)/3600.)
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(np.cos(c)*np.sin(dec0)
                        + np.where(rho > 0, eta*np.sin(c)*np.cos(dec0)/rho, 0))
    ra = ra0 + np.arctan2(xi*np.sin(c), rho*np.cos(dec0)*np.cos(c)
                          - eta*np.sin(dec0)*np.sin(c))
    return np.degrees(ra) % 360., np.degrees(dec)


# ---------------------------------------------------------------- shape model

class MSAShapeModel:
    """ Fixed mapping between MSA shutter coordinates and the focal plane.

    Fractional shutter coordinates are defined so that shutter (row, col)
    spans row - 0.5 to row + 0.5 (and likewise for col), i.e.
    rowf = shutter_row + estimated_source_in_shutter_x - 0.5.

    Parameters
    ----------
    forward : dict
        quadrant -> (u coefficients, v coefficients) of the polynomial in
        normalised (row, col).

    inverse : dict
        quadrant -> (row coefficients, col coefficients) of the polynomial
        in (u/100, v/100).
    """

    def __init__(self, forward, inverse, meta=None):
        self.forward = {int(q): [np.asarray(c, dtype=float) for c in v]
                        for q, v in forward.items()}
        self.inverse = {int(q): [np.asarray(c, dtype=float) for c in v]
                        for q, v in inverse.items()}
        self.meta = meta or {}

    def to_json(self, path):
        out = {"forward": {q: [c.tolist() for c in v]
                           for q, v in self.forward.items()},
               "inverse": {q: [c.tolist() for c in v]
                           for q, v in self.inverse.items()},
               "meta": self.meta}
        with open(path, "w") as f:
            json.dump(out, f, indent=1)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["forward"], d["inverse"], d.get("meta"))

    def focal_plane(self, quadrant, rowf, colf):
        """ Shutter coordinates -> focal plane (u, v) in arcsec. """
        quadrant = np.asarray(quadrant)
        rowf, colf = np.asarray(rowf, float), np.asarray(colf, float)
        u = np.full(rowf.shape, np.nan)
        v = np.full(rowf.shape, np.nan)
        for q, (cu, cv) in self.forward.items():
            m = quadrant == q
            if np.any(m):
                A = _poly(*_norm_rc(rowf[m], colf[m]), _poly_degree(len(cu)))
                u[m], v[m] = A @ cu, A @ cv
        return u, v

    def shutter_coords(self, u, v, tolerance_mas=5.):
        """ Focal plane (u, v) in arcsec -> (quadrant, rowf, colf).

        Positions which don't fall within any quadrant get quadrant 0 and
        NaN rowf, colf. Each quadrant's inverse is checked by mapping back
        to (u, v), so polynomial extrapolation can't give false matches. """
        u, v = np.asarray(u, float), np.asarray(v, float)
        quad = np.zeros(u.shape, dtype=int)
        rowf = np.full(u.shape, np.nan)
        colf = np.full(u.shape, np.nan)

        for q, (cr, cc) in self.inverse.items():
            A = _poly(u/100., v/100., _poly_degree(len(cr)))
            r, c = A @ cr, A @ cc
            ok = ((r >= 0.5) & (r < N_ROWS + 0.5)
                  & (c >= 0.5) & (c < N_COLS + 0.5) & (quad == 0))
            if not np.any(ok):
                continue
            uu, vv = self.focal_plane(np.full(ok.sum(), q), r[ok], c[ok])
            good = np.hypot(uu - u[ok], vv - v[ok])*1000. < tolerance_mas
            idx = np.flatnonzero(ok)[good]
            quad[idx], rowf[idx], colf[idx] = q, r[idx], c[idx]

        return quad, rowf, colf

    def fit_inverse(self, deg=5, n_grid=(120, 60)):
        """ Fit the inverse polynomials to a grid of forward model points. """
        for q in self.forward:
            rr, cc = np.meshgrid(np.linspace(1, N_ROWS, n_grid[0]),
                                 np.linspace(1, N_COLS, n_grid[1]))
            rr, cc = rr.ravel(), cc.ravel()
            u, v = self.focal_plane(np.full(rr.size, q), rr, cc)
            A = _poly(u/100., v/100., deg)
            self.inverse[q] = [np.linalg.lstsq(A, t, rcond=None)[0]
                               for t in (rr, cc)]


def load_default_shape_model():
    """ Shape model shipped with piratical. """
    return MSAShapeModel.from_json(DEFAULT_MODEL_PATH)


# ---------------------------------------------------------------- MSA files

def read_msa_tables(msa_path):
    """ Read the SHUTTER_INFO and SOURCE_INFO tables of an MSA file as
    pandas DataFrames with str rather than bytes columns. """
    with fits.open(msa_path) as hdul:
        shutters = Table(hdul["SHUTTER_INFO"].data).to_pandas()
        sources = Table(hdul["SOURCE_INFO"].data).to_pandas()

    for df in (shutters, sources):
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = [x.decode("utf-8").strip() if isinstance(x, bytes)
                           else x for x in df[col]]

    shutters["msa_file"] = os.path.basename(msa_path)
    return shutters, sources


def get_calibrators(shutters, sources):
    """ Planned positions of listed sources, one row per source per
    exposure, with fractional shutter coordinates and sky positions. """
    ok = ((shutters["source_id"] > 0)
          & np.isfinite(shutters["estimated_source_in_shutter_x"])
          & np.isfinite(shutters["estimated_source_in_shutter_y"])
          & shutters["shutter_quadrant"].between(1, 4))

    src = sources[["source_id", "ra", "dec"]].drop_duplicates("source_id")
    cal = shutters[ok].merge(src, on="source_id")
    cal = cal[np.isfinite(cal["ra"]) & np.isfinite(cal["dec"])]

    cal = cal.drop_duplicates(EXPOSURE_KEYS + ["shutter_quadrant",
                                               "shutter_row",
                                               "shutter_column",
                                               "source_id"])

    cal = cal.assign(
        rowf=cal["shutter_row"] + cal["estimated_source_in_shutter_x"] - 0.5,
        colf=cal["shutter_column"] + cal["estimated_source_in_shutter_y"]
        - 0.5)

    return cal.reset_index(drop=True)


# ---------------------------------------------------------------- transforms

def _similarity_design(u, v):
    n = len(u)
    Z, O = np.zeros(n), np.ones(n)
    return np.r_[np.c_[u, -v, O, Z], np.c_[v, u, Z, O]]


def _fit_similarity(u, v, xi, eta, n_clip=2, clip_floor_mas=10.):
    """ Fit xi = a*u - b*v + tx, eta = b*u + a*v + ty with outlier
    rejection. Returns params, rms (mas) and the number of points used. """
    keep = np.ones(len(u), dtype=bool)
    for it in range(n_clip + 1):
        M = _similarity_design(u[keep], v[keep])
        y = np.r_[xi[keep], eta[keep]]
        p = np.linalg.lstsq(M, y, rcond=None)[0]

        M_all = _similarity_design(u, v)
        r = (np.r_[xi, eta] - M_all @ p).reshape(2, -1)
        dist = np.hypot(r[0], r[1])*1000.

        if it == n_clip or keep.sum() < 5:
            break

        mad = 1.4826*np.median(dist[keep])
        new_keep = dist < max(5*mad, clip_floor_mas)
        if new_keep.sum() < 2 or np.array_equal(new_keep, keep):
            break
        keep = new_keep

    rms = np.sqrt(np.mean(dist[keep]**2))
    return p, rms, int(keep.sum())


def _apply_similarity_inverse(p, xi, eta):
    a, b, tx, ty = p
    det = a*a + b*b
    dx, dy = np.asarray(xi) - tx, np.asarray(eta) - ty
    return (a*dx + b*dy)/det, (-b*dx + a*dy)/det


def _apply_similarity(p, u, v):
    a, b, tx, ty = p
    return a*u - b*v + tx, b*u + a*v + ty


def fit_exposure_transforms(msa_files, model=None, min_calibrators=2):
    """ Fit the sky transform of every exposure (MSA configuration +
    dither position) in a list of MSA files.

    Returns a DataFrame with one row per exposure, including those with
    too few calibrators (which have NaN parameters and fit_ok=False). """

    if model is None:
        model = load_default_shape_model()

    rows = []
    for msa_path in msa_files:
        try:
            shutters, sources = read_msa_tables(msa_path)
        except (OSError, KeyError) as err:
            warnings.warn(f"Piratical: could not read {msa_path}: {err}")
            continue

        cal = get_calibrators(shutters, sources)
        exposures = shutters[EXPOSURE_KEYS].drop_duplicates()

        cal_groups = cal.groupby(EXPOSURE_KEYS).indices

        for exp in exposures.itertuples(index=False):
            key = tuple(exp)
            row = dict(zip(EXPOSURE_KEYS, key))
            idx = cal_groups.get(key, [])
            row["n_calibrators"] = len(idx)
            row["fileSetName"] = ""

            if len(idx) < min_calibrators:
                row.update(_failed_transform())
                rows.append(row)
                continue

            g = cal.iloc[idx]
            ra0, dec0 = _mean_radec(g["ra"].values, g["dec"].values)
            xi, eta = tangent_plane(g["ra"].values, g["dec"].values, ra0, dec0)
            u, v = model.focal_plane(g["shutter_quadrant"].values,
                                     g["rowf"].values, g["colf"].values)

            p, rms, n_used = _fit_similarity(u, v, xi, eta)

            row.update(_transform_record(p, ra0, dec0, model, "calibrators"),
                       rms_mas=rms, n_used=n_used)
            rows.append(row)

    return pd.DataFrame(rows)


def _failed_transform():
    return dict(fit_ok=False, astrometry="none", position_error_mas=np.nan,
                ra0=np.nan, dec0=np.nan, a=np.nan, b=np.nan, tx=np.nan,
                ty=np.nan, rms_mas=np.nan, n_used=0, centre_ra=np.nan,
                centre_dec=np.nan, radius_arcsec=np.nan)


def _transform_record(p, ra0, dec0, model, astrometry):
    """ Table entries for a transform, including the field centre and the
    radius enclosing all four quadrants. """
    rr = np.array([1, 1, N_ROWS, N_ROWS])
    cc = np.array([1, N_COLS, 1, N_COLS])
    corners = [model.focal_plane(np.full(4, q), rr, cc)
               for q in sorted(model.forward)]
    cu = np.concatenate([c[0] for c in corners])
    cv = np.concatenate([c[1] for c in corners])

    xc, yc = _apply_similarity(p, cu, cv)
    cra, cdec = inverse_tangent_plane(xc.mean(), yc.mean(), ra0, dec0)
    radius = np.hypot(xc - xc.mean(), yc - yc.mean()).max()

    return dict(fit_ok=True, astrometry=astrometry,
                position_error_mas=POSITION_ERROR_MAS[astrometry],
                ra0=float(ra0), dec0=float(dec0), a=p[0], b=p[1], tx=p[2],
                ty=p[3], centre_ra=float(cra), centre_dec=float(cdec),
                radius_arcsec=radius)


def _mean_radec(ra, dec):
    """ Mean position, safe across RA = 0. """
    ra, dec = np.radians(ra), np.radians(dec)
    x = np.mean(np.cos(dec)*np.cos(ra))
    y = np.mean(np.cos(dec)*np.sin(ra))
    z = np.mean(np.sin(dec))
    return (np.degrees(np.arctan2(y, x)) % 360.,
            np.degrees(np.arctan2(z, np.hypot(x, y))))


# ---------------------------------------------------------------- matching

def sky_to_shutter(ra, dec, transform, model):
    """ Sky positions -> (quadrant, rowf, colf) for one exposure, where
    transform is a row of the table from fit_exposure_transforms. """
    p = [transform["a"], transform["b"], transform["tx"], transform["ty"]]
    xi, eta = tangent_plane(np.asarray(ra), np.asarray(dec),
                            transform["ra0"], transform["dec0"])
    u, v = _apply_similarity_inverse(p, xi, eta)
    return model.shutter_coords(u, v)


def shutter_to_sky(quadrant, rowf, colf, transform, model):
    """ Inverse of sky_to_shutter. """
    p = [transform["a"], transform["b"], transform["tx"], transform["ty"]]
    u, v = model.focal_plane(quadrant, rowf, colf)
    xi, eta = _apply_similarity(p, u, v)
    return inverse_tangent_plane(xi, eta, transform["ra0"], transform["dec0"])


def open_area_distance(rowf, colf):
    """ Distance (mas) from a position to the edge of the open area of the
    shutter it falls in, positive inside the open area, negative on the
    bars between shutters. Also returns the in-shutter fractional
    positions in the same convention as estimated_source_in_shutter_x/y.
    """
    row, col = np.floor(rowf + 0.5), np.floor(colf + 0.5)
    x_in, y_in = rowf - row + 0.5, colf - col + 0.5
    dist = _edge_distance(x_in - 0.5, y_in - 0.5)
    return row.astype(int), col.astype(int), x_in, y_in, dist


def _edge_distance(dr, dc):
    """ Distance (mas) to the edge of the open area of a shutter from an
    offset (dr, dc) in shutters from its centre, positive inside. """
    dx = OPEN_FRACTION_ROW/2*PITCH_ROW_MAS - np.abs(dr)*PITCH_ROW_MAS
    dy = OPEN_FRACTION_COL/2*PITCH_COL_MAS - np.abs(dc)*PITCH_COL_MAS

    # Inside: distance to the nearest edge. Outside: distance to the area.
    return np.where((dx >= 0) & (dy >= 0), np.minimum(dx, dy),
                    -np.hypot(np.minimum(dx, 0), np.minimum(dy, 0)))


def match_to_open_shutters(ra, dec, transforms, msa_dir=None,
                           model=None, margin_mas=0., error_margin=0.,
                           ids=None):
    """ Find which sky positions fall inside the open area of open shutters
    in which exposures.

    A position matches a shutter if it is at least
    margin_mas + error_margin*position_error_mas inside the shutter's open
    area, where position_error_mas is the uncertainty on the shutter
    positions of the exposure (see POSITION_ERROR_MAS). With the defaults,
    positions inside the best estimate of the open area match.

    Parameters
    ----------
    ra, dec : array-like
        Positions to test, in degrees, on the same astrometric frame as the
        catalogues used to design the MSA observations.

    transforms : pandas DataFrame
        Output of fit_exposure_transforms (and/or pointing_transforms).

    msa_dir : str, optional
        Directory containing the MSA files named in transforms.
        Defaults to the piratical cache (see piratical.cache).

    model : MSAShapeModel, optional
        Defaults to the shape model shipped with piratical.

    margin_mas : float, optional
        Required distance inside the open area in mas. Positive values are
        stricter, negative values also accept positions on the bars around
        the open area (each position is tested against its nearest shutter
        only, so values below about -30 mas may miss some matches).

    error_margin : float, optional
        Number of position errors added to margin_mas. Positive values are
        stricter for exposures with less certain shutter positions,
        negative values more lenient.

    ids : array-like, optional
        Identifiers for the positions, returned in the "input_index"
        column. Defaults to the index in ra/dec.

    Returns
    -------
    pandas DataFrame with one row per position per exposure where the
    position matches an open shutter. edge_distance_mas is the distance
    inside the open area of the shutter (negative if on the bars).
    """

    if msa_dir is None:
        msa_dir = cache.msa_dir()

    from astropy.coordinates import SkyCoord
    import astropy.units as u

    if model is None:
        model = load_default_shape_model()

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    if ids is None:
        ids = np.arange(len(ra))
    ids = np.asarray(ids)

    tr = transforms[transforms["fit_ok"].astype(bool)].reset_index(drop=True)
    columns = ["input_index", "ra", "dec"] + EXPOSURE_KEYS + [
        "shutter_quadrant", "shutter_row", "shutter_column", "slitlet_id",
        "shutter_source_id", "slitlet_source_id", "background",
        "x_in_shutter", "y_in_shutter", "edge_distance_mas",
        "position_error_mas", "astrometry", "fileSetName", "n_calibrators",
        "rms_mas"]

    if len(tr) == 0 or len(ra) == 0:
        return pd.DataFrame(columns=columns)

    # Pre-select candidate (position, exposure) pairs near field centres
    pos = SkyCoord(ra*u.deg, dec*u.deg)
    centres = SkyCoord(tr["centre_ra"].values*u.deg,
                       tr["centre_dec"].values*u.deg)
    max_radius = tr["radius_arcsec"].max() + 5.
    i_pos, i_exp, sep, _ = centres.search_around_sky(pos, max_radius*u.arcsec)
    near = sep.arcsec < tr["radius_arcsec"].values[i_exp] + 5.
    i_pos, i_exp = i_pos[near], i_exp[near]

    if len(i_pos) == 0:
        return pd.DataFrame(columns=columns)

    out = []
    for msa_file, file_rows in tr.iloc[np.unique(i_exp)].groupby("msa_file"):
        open_shutters = None

        for k, t in file_rows.iterrows():
            sel = i_pos[i_exp == k]
            quad, rowf, colf = sky_to_shutter(ra[sel], dec[sel], t, model)
            on_msa = quad > 0
            if not np.any(on_msa):
                continue

            sel, quad = sel[on_msa], quad[on_msa]
            row, col, x_in, y_in, dist = open_area_distance(rowf[on_msa],
                                                            colf[on_msa])
            err = t["position_error_mas"]
            inside = dist >= margin_mas + error_margin*err
            if not np.any(inside):
                continue

            if open_shutters is None:
                open_shutters = _open_shutter_table(
                    os.path.join(msa_dir, msa_file))

            cand = pd.DataFrame({
                "input_index": ids[sel], "ra": ra[sel], "dec": dec[sel],
                "msa_file": msa_file,
                "msa_metadata_id": t["msa_metadata_id"],
                "dither_point_index": t["dither_point_index"],
                "shutter_quadrant": quad, "shutter_row": row,
                "shutter_column": col, "x_in_shutter": x_in,
                "y_in_shutter": y_in, "edge_distance_mas": dist,
                "position_error_mas": err,
                "astrometry": t["astrometry"],
                "fileSetName": t["fileSetName"],
                "n_calibrators": t["n_calibrators"],
                "rms_mas": t["rms_mas"]})[inside]

            # Header pointing exposures are identified by their pattern
            # number, which doesn't always match dither_point_index. The
            # open shutters are the same for all dithers, so look them up
            # in the first dither if needed.
            dithers = open_shutters.loc[
                open_shutters["msa_metadata_id"] == t["msa_metadata_id"],
                "dither_point_index"]
            if len(dithers) and t["dither_point_index"] not in set(dithers):
                cand["dither_point_index"] = dithers.min()

            cand = cand.merge(open_shutters, how="inner",
                              on=["msa_metadata_id", "dither_point_index",
                                  "shutter_quadrant", "shutter_row",
                                  "shutter_column"])
            cand["dither_point_index"] = t["dither_point_index"]
            out.append(cand)

    if not out:
        return pd.DataFrame(columns=columns)

    return pd.concat(out, ignore_index=True)[columns]


def _open_shutter_table(msa_path):
    """ Open shutters in an MSA file, with the source assigned to each
    shutter and the primary source of its slitlet (0 if background only).
    """
    shutters, _ = read_msa_tables(msa_path)

    if "shutter_state" in shutters.columns:
        shutters = shutters[shutters["shutter_state"].astype(str).str.upper()
                            == "OPEN"]

    primary = shutters[shutters["primary_source"].astype(str) == "Y"]
    primary = primary.drop_duplicates(["msa_metadata_id",
                                       "dither_point_index", "slitlet_id"])
    primary = primary[["msa_metadata_id", "dither_point_index", "slitlet_id",
                       "source_id"]].rename(
        columns={"source_id": "slitlet_source_id"})

    shutters = shutters.rename(columns={"source_id": "shutter_source_id"})
    shutters = shutters.merge(primary, how="left",
                              on=["msa_metadata_id", "dither_point_index",
                                  "slitlet_id"])
    shutters["slitlet_source_id"] = (shutters["slitlet_source_id"]
                                     .fillna(0).astype(np.int64))

    cols = ["msa_metadata_id", "dither_point_index", "shutter_quadrant",
            "shutter_row", "shutter_column", "slitlet_id",
            "shutter_source_id", "slitlet_source_id", "background"]

    return shutters[cols].drop_duplicates(cols[:5])


# ------------------------------------------------------ primary sources

def _flag(values):
    """ MSA file Y/N flag column as a stripped upper case str array. """
    return np.char.upper(np.char.strip(np.asarray(
        [v.decode() if isinstance(v, bytes) else str(v) for v in values],
        dtype=str)))


def assign_primary_sources(metadata_id, slitlet_id, dither, source_id,
                           background, primary, targets):
    """ Choose the primary source of each slitlet in each dither, so that
    the jwst pipeline processes the targets of interest as the slit's
    source in every dither (nod) in which they're in the slitlet.

    jwst takes each slit's source from the shutter flagged primary_source
    for that dither. PIs often only flag a source as primary in some
    dithers (another source, or none, being primary in the others), or
    never (e.g. a second source in a long slitlet). In those dithers the
    pipeline uses the other source's position for the point source path
    loss and wavelength zero point corrections, and level 3 splits the
    slitlet's exposures into separate products by source name.

    A target is "in" a slitlet in a dither if a non-background shutter of
    the slitlet lists it. A slitlet can only have one primary source per
    dither, so slitlets containing several targets are processed in
    several passes, with the n-th target primary in pass n. Targets that
    are already primary in the most dithers go first.

    Parameters
    ----------
    metadata_id, slitlet_id, dither, source_id, background, primary :
        array-like, columns of the MSA file SHUTTER_INFO table (source_id
        with virtual sources made positive, background and primary the
        Y/N flags).

    targets : set of (msa_metadata_id, source_id) tuples

    Returns
    -------
    List of (rows, primary) per pass: indices of the rows to keep, in the
    order to write them (each slitlet's primary shutter first, as jwst
    takes the slit's shutter position from the first non-background
    shutter it finds), and the new primary_source flags for those rows.
    Each pass only keeps a slitlet in the dithers in which its target for
    that pass is present, so a target's products never include exposures
    in which it isn't in the slitlet. Pass 1 also keeps slitlets with no
    targets.
    """

    metadata_id = np.asarray(metadata_id).astype(np.int64)
    slitlet_id = np.asarray(slitlet_id).astype(np.int64)
    dither = np.asarray(dither).astype(np.int64)
    source_id = np.asarray(source_id).astype(np.int64)
    is_bkg = _flag(background) == "Y"
    is_prim = _flag(primary) == "Y"

    df = pd.DataFrame({"m": metadata_id, "sl": slitlet_id, "d": dither,
                       "s": source_id, "bkg": is_bkg, "prim": is_prim})
    df["target"] = [(m, s) in targets for m, s in zip(df["m"], df["s"])]

    # Ordered list of the targets in each slitlet
    present = df[df["target"] & ~df["bkg"]]
    order = {}
    for (m, sl), g in present.groupby(["m", "sl"]):
        stats = []
        for s, gs in g.groupby("s"):
            n_prim = gs.loc[gs["prim"], "d"].nunique()
            stats.append((-n_prim, -gs["d"].nunique(), s))
        order[(m, sl)] = [s for _, _, s in sorted(stats)]

    n_pass = max([len(v) for v in order.values()], default=1)

    passes = []
    for p in range(n_pass):
        new_prim = is_prim.copy()
        keep = np.ones(len(df), dtype=bool) if p == 0 else \
            np.zeros(len(df), dtype=bool)

        for (m, sl, d), idx in df.groupby(["m", "sl", "d"]).indices.items():
            targets_here = order.get((m, sl), [])
            if len(targets_here) <= p:
                continue

            t = targets_here[p]
            rows = df.iloc[idx]
            cand = idx[((rows["s"] == t) & ~rows["bkg"]).values]

            if len(cand):
                # Prefer the shutter already flagged for the target
                flagged = cand[is_prim[cand]]
                new_prim[idx] = False
                new_prim[flagged[0] if len(flagged) else cand[0]] = True
                keep[idx] = True
            elif p == 0:
                # Target not in the slitlet in this dither: drop it, so
                # the exposure isn't combined into the target's products
                keep[idx] = False

        rows = np.flatnonzero(keep)
        rows = rows[np.argsort(~new_prim[rows], kind="stable")]
        passes.append((rows, new_prim[rows]))

    return passes


def restrict_backgrounds(passes, metadata_id, slitlet_id, dither,
                         source_id, quadrant, row, column, background,
                         targets, occupied=(), y_in_shutter=None,
                         clearance=0.5):
    """ Check that the nods used to subtract the background of each target
    are clean, moving targets whose background needs some nods leaving out
    to passes of their own.

    jwst subtracts the background of an MSA exposure using the exposures
    at the other dither points (nods), so the background under a target
    comes from the shutter it's in, in the other nods. That only works if
    the shutter has no other source in it in those nods. The background
    nods of a target in a dither are the other dithers in which its
    shutter is open and the target isn't in it. One can be used if no
    other source is assigned to the shutter in it in the MSA file or
    listed for it in occupied (e.g. input catalogue sources found on it),
    and no other source is within clearance shutter pitches of the
    target's position along the slitlet (e.g. just across the bar in the
    next shutter). This assumes nod background subtraction: with master
    background subtraction, targets whose background nods are all dirty
    are dropped needlessly.

    Parameters
    ----------
    passes : list of (rows, primary) from assign_primary_sources.

    metadata_id, slitlet_id, dither, source_id, quadrant, row, column,
    background : array-like, columns of the SHUTTER_INFO table the passes
        index (source_id with virtual sources made positive, background the
        Y/N flag).

    targets : set of (msa_metadata_id, source_id) tuples. Fixed slit
        targets (negative slitlet IDs) are left as they are.

    occupied : dict of (msa_metadata_id, dither_point_index,
        shutter_quadrant, shutter_row, shutter_column) -> the source IDs of
        the sources found on that shutter (any ID not a target's own for
        unknown sources), as a set, or a dict of source ID -> position in
        the shutter along the slitlet (as estimated_source_in_shutter_y).
        A set of keys is also accepted, meaning unknown sources.

    y_in_shutter : array-like, optional
        estimated_source_in_shutter_y column of the SHUTTER_INFO table.
        Positions not given are taken as the shutter centre.

    clearance : float, optional
        Distance in shutter pitches along the slitlet (about 0.53 arcsec)
        within which other sources make a nod unusable as background, as
        well as in the same shutter. 0 only checks the shutter.

    Returns
    -------
    passes : the input passes, without the slitlets of targets in the
        dithers where their background needs restricting or can't be
        subtracted.

    restricted : list of (rows, primary, backgrounds) per extra pass, for
        the targets whose background needs restricting, where backgrounds
        maps (msa_metadata_id, dither_point_index) to the sorted tuple of
        dithers to use as background for that exposure. A slitlet and
        dither is only in one pass, and every target in an exposure in a
        pass uses the same background dithers.

    dropped : list of (msa_metadata_id, dither_point_index, source_id) for
        targets in dithers whose background nods are all dirty.
    """

    metadata_id = np.asarray(metadata_id).astype(np.int64)
    slitlet_id = np.asarray(slitlet_id).astype(np.int64)
    dither = np.asarray(dither).astype(np.int64)
    source_id = np.asarray(source_id).astype(np.int64)
    quadrant = np.asarray(quadrant).astype(np.int64)
    row = np.asarray(row).astype(np.int64)
    column = np.asarray(column).astype(np.int64)
    is_bkg = _flag(background) == "Y"

    y_in = (np.full(len(metadata_id), 0.5) if y_in_shutter is None
            else np.asarray(y_in_shutter, float))
    y_in = np.where(np.isfinite(y_in), y_in, 0.5)

    # Real (not virtual) sources assigned to each open shutter in each
    # dither, and the positions along the slitlet (in shutter pitches) of
    # the sources in each shutter row of each exposure
    shutters, positions = {}, {}

    def add_source(key, sid, y):
        shutters.setdefault(key, set()).add(sid)
        positions.setdefault(key[:4], []).append((key[4] + y, sid))

    for i in range(len(metadata_id)):
        if slitlet_id[i] < 0:
            continue
        key = (int(metadata_id[i]), int(dither[i]), int(quadrant[i]),
               int(row[i]), int(column[i]))
        shutters.setdefault(key, set())
        if 0 < source_id[i] < VIRTUAL_ID_OFFSET and not is_bkg[i]:
            add_source(key, int(source_id[i]), y_in[i])

    dithers = {}
    for m, d in zip(metadata_id, dither):
        dithers.setdefault(int(m), set()).add(int(d))

    if not isinstance(occupied, dict):
        occupied = {k: {-1} for k in occupied}
    found = {}
    for k, ids in occupied.items():
        k = tuple(int(v) for v in k)
        if not isinstance(ids, dict):
            ids = {sid: 0.5 for sid in ids}
        for sid, y in ids.items():
            y = float(y) if np.isfinite(y) else 0.5
            found.setdefault(k, set()).add(int(sid))
            positions.setdefault(k[:4], []).append((k[4] + y, int(sid)))
    targets = {(int(m), int(s)) for m, s in targets}

    def dirty(key, s, pos):
        """ Whether another source is on the shutter key, or within
        clearance of position pos along the slitlet, in its exposure. """
        if shutters.get(key, set()) - {s} or found.get(key, set()) - {s}:
            return True
        return any(sid != s and abs(p - pos) < clearance
                   for p, sid in positions.get(key[:4], []))

    out_passes, groups, dropped = [], [], []
    for rows, primary in passes:
        rows, primary = np.asarray(rows, int), np.asarray(primary, bool)
        keep = np.ones(len(rows), dtype=bool)
        group_of = {}
        for j, i in enumerate(rows):
            group_of.setdefault((metadata_id[i], slitlet_id[i], dither[i]),
                                []).append(j)

        for j in np.flatnonzero(primary):
            i = rows[j]
            m, d, s = int(metadata_id[i]), int(dither[i]), int(source_id[i])
            if (m, s) not in targets or slitlet_id[i] < 0:
                continue

            shutter = (int(quadrant[i]), int(row[i]), int(column[i]))
            pos = column[i] + y_in[i]
            others = {b for b in dithers[m] - {d}
                      if (m, b) + shutter in shutters
                      and s not in shutters[(m, b) + shutter]}
            clean = {b for b in others
                     if not dirty((m, b) + shutter, s, pos)}
            if clean == others:
                continue

            group = group_of[(metadata_id[i], slitlet_id[i], dither[i])]
            keep[group] = False
            if clean:
                groups.append((m, int(slitlet_id[i]), d,
                               tuple(sorted(int(b) for b in clean)),
                               rows[group], primary[group]))
            else:
                dropped.append((m, d, s))

        out_passes.append((rows[keep], primary[keep]))

    # Assign the restricted slitlets to extra passes
    restricted = []
    for m, sl, d, clean, rows, primary in groups:
        for p in restricted:
            if (p["backgrounds"].get((m, d), clean) == clean
                    and (m, sl, d) not in p["slitlets"]):
                break
        else:
            p = {"rows": [], "primary": [], "backgrounds": {},
                 "slitlets": set()}
            restricted.append(p)
        p["rows"].append(rows)
        p["primary"].append(primary)
        p["backgrounds"][(m, d)] = clean
        p["slitlets"].add((m, sl, d))

    out = []
    for p in restricted:
        rows = np.concatenate(p["rows"])
        primary = np.concatenate(p["primary"])
        order = np.argsort(~primary, kind="stable")
        out.append((rows[order], primary[order], p["backgrounds"]))

    return out_passes, out, dropped


def _is_real_source(name, source_id):
    """ Whether a jwst slit source is a real source rather than a
    background (BKG) or virtual (VRT) slitlet. """
    name = str(name)
    return (source_id is not None and int(source_id) > 0
            and "_BKG" not in name and "_VRT" not in name)


def unify_slit_sources(slit_keys, source_names, source_ids, source_aliases,
                       source_types=None, targets=()):
    """ Choose one source for the slits of each slitlet, so the level 3
    pipeline (which groups slits by source name) makes one product per
    slitlet rather than one per primary source when the primary source
    changes between dithers.

    slit_keys identify slitlets, e.g. (pass, msa_file, metadata_id,
    slitlet_id), with one entry per slit per exposure. Only slits with a
    real source (not background or virtual slitlets) and the same source
    type (e.g. POINT or EXTENDED, which the pipeline calibrates in
    different units) are given the same source. targets is a set of
    (msa_file, metadata_id, source_id) for matched sources, with the key's
    msa_file and metadata_id at positions 1 and 2: these are chosen if
    present, otherwise the source of the most slits.

    Returns a list with the (source_name, source_id, source_alias) of each
    slit. """

    n = len(slit_keys)
    if source_types is None:
        source_types = [None] * n
    sources = list(zip(source_names, source_ids, source_aliases))
    groups = [(k, t) if _is_real_source(name, sid) else None
              for k, t, (name, sid, _) in zip(slit_keys, source_types, sources)]

    counts = {}
    for group, src in zip(groups, sources):
        if group is not None:
            group_counts = counts.setdefault(group, {})
            group_counts[src] = group_counts.get(src, 0) + 1

    targets = set(targets)
    chosen = {}
    for group, group_counts in counts.items():
        key = group[0]

        def rank(item):
            (name, sid, alias), count = item
            target = (key[1], key[2], int(sid)) in targets
            return (not target, -count, str(name))

        chosen[group] = min(group_counts.items(), key=rank)[0]

    return [chosen[g] if g is not None else src
            for g, src in zip(groups, sources)]


# ------------------------------------------------- combining observations

def _observation_summary(msa_files, msa_dir, kept_dir, transforms, model):
    """ Roll angle, source positions and background/virtual slitlets of
    the MSA configurations of one observation. """

    rolls, sources, generic = [], [], set()
    for msa_file in msa_files:
        path = os.path.join(msa_dir, msa_file)
        if not os.path.exists(path):
            return None

        if msa_file not in transforms:
            transforms[msa_file] = fit_exposure_transforms([path], model)
        tr = transforms[msa_file]
        tr = tr[tr["fit_ok"].astype(bool)] if len(tr) else tr
        rolls += list(np.degrees(np.arctan2(tr["b"], tr["a"])))

        _, src = read_msa_tables(path)
        sources.append(src[src["source_id"] > 0][["source_id", "ra", "dec"]])

        # Slitlets the level 3 pipeline names by slitlet number rather
        # than source ID, which would be combined across configurations
        kept = os.path.join(kept_dir, msa_file) if kept_dir else path
        if not os.path.exists(kept):
            kept = path
        shut, _ = read_msa_tables(kept)
        prim = shut[shut["primary_source"].astype(str) == "Y"]
        prim_id = prim.groupby("slitlet_id")["source_id"].first()
        for slitlet in shut["slitlet_id"].unique():
            sid = prim_id.get(slitlet, 0)
            if sid == 0:
                generic.add(("BKG", int(slitlet)))
            elif sid < 0:
                generic.add(("VRT", int(slitlet)))

    if not rolls:
        return None

    sources = pd.concat(sources).drop_duplicates("source_id")
    roll = np.degrees(np.angle(np.mean(np.exp(1j*np.radians(rolls)))))
    return dict(roll=roll, sources=sources.set_index("source_id"),
                generic=generic)


def observations_compatible(a, b, max_roll_deg=1., max_sep_arcsec=0.1):
    """ Whether two observations (summaries from _observation_summary)
    can be combined by the level 3 pipeline: their slits must have the
    same orientation on the sky, source IDs they share must be the same
    objects, and they mustn't share background or virtual slitlet
    numbers. Returns (bool, reason). """

    if a is None or b is None:
        return False, "no MSA astrometry"

    droll = abs((a["roll"] - b["roll"] + 180.) % 360. - 180.)
    if droll > max_roll_deg:
        return False, f"roll angles differ by {droll:.1f} deg"

    shared = a["sources"].index.intersection(b["sources"].index)
    if len(shared) == 0:
        return False, "no source IDs in common"

    sa, sb = a["sources"].loc[shared], b["sources"].loc[shared]
    sep = np.hypot((sa["ra"] - sb["ra"])*np.cos(np.radians(sa["dec"])),
                   sa["dec"] - sb["dec"])*3600.
    if np.any(sep > max_sep_arcsec):
        return False, "source IDs refer to different objects"

    clash = a["generic"] & b["generic"]
    if clash:
        return False, f"{len(clash)} background/virtual slitlet IDs clash"

    return True, ""


def combinable_observation_groups(observations, msa_dir=None,
                                  kept_dir=None, max_roll_deg=1.,
                                  max_sep_arcsec=0.1, model=None,
                                  verbose=True):
    """ Group observations which can be combined into one level 3 product.

    Parameters
    ----------
    observations : dict
        Maps a key for each observation (e.g. visit + grating) to the list
        of its MSA file names. Only observations from the same program are
        combined.

    msa_dir : str, optional
        Directory containing the full MSA files. Defaults to the
        piratical cache (see piratical.cache).

    kept_dir : str, optional
        Directory containing the cut down MSA files actually used for
        processing, which are checked for clashing background or virtual
        slitlet numbers. Defaults to the full MSA files.

    max_roll_deg, max_sep_arcsec : float, optional
        Maximum difference in roll angle between observations, and
        maximum separation between sources sharing a source ID.

    Returns
    -------
    list of lists of keys, each list a group of observations to combine.
    Every key appears in exactly one group.
    """

    if msa_dir is None:
        msa_dir = cache.msa_dir()

    if model is None:
        model = load_default_shape_model()

    keys = list(observations)
    transforms = {}
    summary = {k: _observation_summary(observations[k], msa_dir, kept_dir,
                                       transforms, model) for k in keys}

    def program(k):
        files = observations[k]
        return files[0][2:7] if files else None

    # Greedily add observations to a group if compatible with all of it,
    # so clashes between any pair in a group are avoided
    groups = []
    for k in keys:
        for g in groups:
            if program(g[0]) != program(k):
                continue
            checks = [observations_compatible(summary[j], summary[k],
                                              max_roll_deg, max_sep_arcsec)
                      for j in g]
            if all(ok for ok, _ in checks):
                g.append(k)
                break
        else:
            groups.append([k])

    if verbose:
        for g in groups:
            if len(g) > 1:
                print("Piratical: combining observations " + ", ".join(g))

    return groups


# ---------------------------------------------------------------- header pointing

def parse_s_region(s_region):
    """ List of (n, 2) arrays of (ra, dec) vertices from a MAST s_region
    string made up of one or more ICRS polygons. """
    polygons = []
    if not isinstance(s_region, str):
        return polygons
    for part in s_region.split("POLYGON")[1:]:
        vals = [float(x) for x in part.split() if x.upper() not in
                ("ICRS", "FK5", "J2000")]
        if len(vals) >= 6 and len(vals) % 2 == 0:
            polygons.append(np.array(vals).reshape(-1, 2))
    return polygons


def slitlet_centres(shutters, msa_metadata_id, model):
    """ Focal plane centres and long-axis directions of the open slitlets
    of one MSA configuration. """
    sh = shutters[shutters["msa_metadata_id"] == msa_metadata_id]
    sh = sh[sh["dither_point_index"] == sh["dither_point_index"].min()]
    g = sh.groupby("slitlet_id").agg(q=("shutter_quadrant", "first"),
                                     row=("shutter_row", "mean"),
                                     cmin=("shutter_column", "min"),
                                     cmax=("shutter_column", "max"))
    rowf = g["row"].values.astype(float)
    colf = (g["cmin"].values + g["cmax"].values)/2.
    u, v = model.focal_plane(g["q"].values, rowf, colf)
    u1, v1 = model.focal_plane(g["q"].values, rowf, colf + 1.)
    return u, v, np.arctan2(v1 - v, u1 - u)


def fit_transform_to_polygons(polygons, shutters, msa_metadata_id, model,
                              tol_arcsec=0.15, min_fraction=0.8,
                              n_anchors=10):
    """ Fit an exposure's similarity transform to the sky outlines of its
    open slitlets (e.g. from the MAST s_region column), which encode the
    header pointing of the exposure.

    The outlines aren't labelled, so they're matched to slitlets by
    pattern matching: each of a few distinctive outlines is paired with
    each slitlet, using the long axis of the outline for the rotation, and
    the pairing which lines up the most slitlets is refined by least
    squares. Returns (params, ra0, dec0, n_matched, rms_mas), or None if
    fewer than min_fraction of the slitlets are matched. """

    from scipy.spatial import cKDTree

    u, v, ang = slitlet_centres(shutters, msa_metadata_id, model)
    if len(u) < 3 or len(polygons) < 3:
        return None

    cen = np.array([p.mean(0) for p in polygons])
    ra0, dec0 = _mean_radec(cen[:, 0], cen[:, 1])
    xi, eta = tangent_plane(cen[:, 0], cen[:, 1], ra0, dec0)

    poly_ang = np.zeros(len(polygons))
    for i, p in enumerate(polygons):
        x, y = tangent_plane(p[:, 0], p[:, 1], ra0, dec0)
        _, vec = np.linalg.eigh(np.cov(np.c_[x, y].T))
        poly_ang[i] = np.arctan2(vec[1, 1], vec[0, 1])

    tree = cKDTree(np.c_[xi, eta])

    def n_matched(p):
        X, Y = _apply_similarity(p, u, v)
        d, _ = tree.query(np.c_[X, Y], distance_upper_bound=tol_arcsec)
        return np.isfinite(d).sum()

    # Outlying polygons are the most distinctive anchors
    order = np.argsort(-np.hypot(xi - xi.mean(), eta - eta.mean()))
    best_n, best_p = 0, None
    for i in order[:n_anchors]:
        for j in range(len(u)):
            for flip in (0., np.pi):
                th = poly_ang[i] - ang[j] + flip
                a, b = np.cos(th), np.sin(th)
                p = [a, b, xi[i] - (a*u[j] - b*v[j]),
                     eta[i] - (b*u[j] + a*v[j])]
                n = n_matched(p)
                if n > best_n:
                    best_n, best_p = n, p

    if best_p is None or best_n < max(3, min_fraction*len(u)):
        return None

    p = best_p
    for it in range(3):
        X, Y = _apply_similarity(p, u, v)
        d, k = tree.query(np.c_[X, Y], distance_upper_bound=tol_arcsec)
        m = np.isfinite(d)
        p = np.linalg.lstsq(_similarity_design(u[m], v[m]),
                            np.r_[xi[k[m]], eta[k[m]]], rcond=None)[0]

    X, Y = _apply_similarity(p, u, v)
    d, _ = tree.query(np.c_[X, Y], distance_upper_bound=tol_arcsec)
    m = np.isfinite(d)
    if m.sum() < max(3, min_fraction*len(u)):
        return None

    return p, ra0, dec0, int(m.sum()), float(np.sqrt(np.mean(d[m]**2))*1000.)


_GRID = (np.repeat([1, 2, 3, 4], 25),
         np.tile(np.repeat(np.linspace(20, 345, 5), 5), 4),
         np.tile(np.linspace(10, 160, 5), 20))


def _grid_sky(t, model):
    return shutter_to_sky(*_GRID, t, model)


def _fit_transform_to_grid(ra, dec, model):
    """ Similarity transform reproducing sky positions of the _GRID. """
    ra0, dec0 = _mean_radec(ra, dec)
    xi, eta = tangent_plane(ra, dec, ra0, dec0)
    u, v = model.focal_plane(*_GRID)
    p = np.linalg.lstsq(_similarity_design(u, v), np.r_[xi, eta],
                        rcond=None)[0]
    return p, ra0, dec0


def _as_transform(p, ra0, dec0):
    return dict(a=p[0], b=p[1], tx=p[2], ty=p[3], ra0=ra0, dec0=dec0)


def _apply_visit_correction(t_header, ref_header, ref_true, model):
    """ Correct a header pointing transform by the offset between the
    header pointing and calibrated transforms of another exposure in the
    same visit. """
    ra_h, dec_h = _grid_sky(ref_header, model)
    ra_t, dec_t = _grid_sky(ref_true, model)
    ra0, dec0 = _mean_radec(ra_h, dec_h)
    xh, yh = tangent_plane(ra_h, dec_h, ra0, dec0)
    xt, yt = tangent_plane(ra_t, dec_t, ra0, dec0)
    C = np.linalg.lstsq(_similarity_design(xh, yh), np.r_[xt, yt],
                        rcond=None)[0]

    ra_k, dec_k = _grid_sky(t_header, model)
    xk, yk = tangent_plane(ra_k, dec_k, ra0, dec0)
    X, Y = _apply_similarity(C, xk, yk)
    return _fit_transform_to_grid(*inverse_tangent_plane(X, Y, ra0, dec0),
                                  model)


def pointing_transforms(transforms, s_regions, msa_dir=None,
                        model=None, max_reference_offset=1.):
    """ Header pointing transforms for exposures without enough
    calibrators.

    Parameters
    ----------
    transforms : pandas DataFrame
        Output of fit_exposure_transforms.

    s_regions : pandas DataFrame
        MAST exposure metadata with columns fileSetName, msametfl,
        msametid, patt_num and s_region, for the exposures to fix and for
        calibrated exposures in the same visits. Several rows per
        exposure (e.g. one per detector) are combined.

    max_reference_offset : float, optional
        A calibrated exposure is only used as a visit reference if its
        header pointing and calibrated transforms agree to within this many
        arcsec, which guards against mismatched dither positions.

    Returns
    -------
    pandas DataFrame of new transform rows, one per exposure, with
    astrometry "visit" or "header".
    """

    if msa_dir is None:
        msa_dir = cache.msa_dir()

    if model is None:
        model = load_default_shape_model()

    s_regions = s_regions.copy()
    s_regions["msametfl"] = s_regions["msametfl"].astype(str).str.strip()
    s_regions = s_regions[[isinstance(x, str) and "POLYGON" in x
                           for x in s_regions["s_region"]]]

    ok = transforms[transforms["fit_ok"].astype(bool)
                    & (transforms["astrometry"] == "calibrators")]
    bad = transforms[~transforms["fit_ok"].astype(bool)]
    bad_configs = set(zip(bad["msa_file"], bad["msa_metadata_id"]))

    tables = {}

    def msa_tables(msa_file):
        if msa_file not in tables:
            tables[msa_file] = read_msa_tables(
                os.path.join(msa_dir, msa_file))[0]
        return tables[msa_file]

    # Header pointing transform of every exposure we have outlines for
    header = {}
    for fs, g in s_regions.groupby("fileSetName"):
        msa_file = g["msametfl"].iloc[0]
        metid = int(g["msametid"].iloc[0])
        if not os.path.exists(os.path.join(msa_dir, msa_file)):
            continue
        polygons, seen = [], set()
        for s in g["s_region"]:
            for poly in parse_s_region(s):
                key = tuple(np.round(poly.mean(0), 7))
                if key not in seen:
                    seen.add(key)
                    polygons.append(poly)
        fit = fit_transform_to_polygons(polygons, msa_tables(msa_file),
                                        metid, model)
        if fit is None:
            continue
        p, ra0, dec0, n, rms = fit
        header[fs] = dict(msa_file=msa_file, metid=metid,
                          patt=int(g["patt_num"].iloc[0]),
                          t=_as_transform(p, ra0, dec0), rms=rms)

    # Calibrated references: match each to the calibrated dither whose
    # transform agrees with its header pointing
    refs = {}
    for fs, h in header.items():
        if (h["msa_file"], h["metid"]) in bad_configs:
            continue
        cands = ok[(ok["msa_file"] == h["msa_file"])
                   & (ok["msa_metadata_id"] == h["metid"])]
        best = None
        ra_h, dec_h = _grid_sky(h["t"], model)
        for _, c in cands.iterrows():
            ra_c, dec_c = _grid_sky(c, model)
            off = np.median(np.hypot((ra_c - ra_h)*np.cos(np.radians(dec_h)),
                                     dec_c - dec_h))*3600.
            if best is None or off < best[0]:
                best = (off, c)
        if best is not None and best[0] < max_reference_offset:
            refs[fs] = best[1]

    calibrated = set(zip(ok["msa_file"], ok["msa_metadata_id"],
                         ok["dither_point_index"]))

    rows = []
    for fs, h in header.items():
        if ((h["msa_file"], h["metid"]) not in bad_configs
                or (h["msa_file"], h["metid"], h["patt"]) in calibrated):
            continue

        # Prefer a reference in the same visit and MSA configuration
        visit = fs[:13]
        cands = [r for r in refs if r[:13] == visit]
        cands.sort(key=lambda r: (header[r]["metid"] != h["metid"],
                                  header[r]["msa_file"] != h["msa_file"]))

        if cands:
            ref = cands[0]
            p, ra0, dec0 = _apply_visit_correction(h["t"], header[ref]["t"],
                                                   refs[ref], model)
            astrometry = "visit"
        else:
            t = h["t"]
            p, ra0, dec0 = [t["a"], t["b"], t["tx"], t["ty"]], t["ra0"], \
                t["dec0"]
            astrometry = "header"

        row = dict(msa_file=h["msa_file"], msa_metadata_id=h["metid"],
                   dither_point_index=h["patt"], n_calibrators=0,
                   fileSetName=fs, rms_mas=h["rms"], n_used=0)
        row.update(_transform_record(p, ra0, dec0, model, astrometry))
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=EXPOSURE_KEYS[:2] + [
            "dither_point_index", "fit_ok", "astrometry", "fileSetName"])

    return pd.DataFrame(rows)


# ---------------------------------------------------------------- learning

def learn_msa_shape_model(msa_files, n_iter=10, min_calibrators=20,
                          deg_forward=3, deg_inverse=5, verbose=True):
    """ Learn the MSA shape model from the planned source positions in a
    set of MSA files, by alternating between fitting the per-exposure
    similarity transforms and the per-quadrant shape polynomials.

    Hundreds of MSA files spanning all four quadrants are recommended.
    """

    cal = []
    for msa_path in msa_files:
        try:
            shutters, sources = read_msa_tables(msa_path)
        except (OSError, KeyError):
            continue
        cal.append(get_calibrators(shutters, sources))
    cal = pd.concat(cal, ignore_index=True)

    cal["exp"] = cal.groupby(EXPOSURE_KEYS).ngroup()
    n_cal = cal.groupby("exp")["rowf"].transform("size")
    cal = cal[n_cal >= min_calibrators].reset_index(drop=True)

    if cal.empty:
        raise ValueError("No exposures with enough calibrators found.")

    # Tangent plane coordinates about each exposure's calibrators
    xi = np.zeros(len(cal))
    eta = np.zeros(len(cal))
    groups = cal.groupby("exp").indices
    for e, idx in groups.items():
        ra0, dec0 = _mean_radec(cal["ra"].values[idx], cal["dec"].values[idx])
        xi[idx], eta[idx] = tangent_plane(cal["ra"].values[idx],
                                          cal["dec"].values[idx], ra0, dec0)

    quad = cal["shutter_quadrant"].values
    rowf, colf = cal["rowf"].values, cal["colf"].values

    # Initial guess from the exposure with most calibrators in all quadrants
    counts = cal.groupby(["exp", "shutter_quadrant"]).size().unstack(
        fill_value=0)
    if counts.shape[1] < 4:
        raise ValueError("Calibrators are needed in all four quadrants.")
    ref = counts.min(axis=1).idxmax()
    in_ref = (cal["exp"] == ref).values

    forward = {}
    for q in range(1, 5):
        m = in_ref & (quad == q)
        A = _poly(*_norm_rc(rowf[m], colf[m]), min(2, deg_forward))
        forward[q] = [np.linalg.lstsq(A, t[m], rcond=None)[0]
                      for t in (xi, eta)]
    model = MSAShapeModel(forward, {})

    for it in range(n_iter):
        u, v = model.focal_plane(quad, rowf, colf)
        U, V = np.zeros(len(cal)), np.zeros(len(cal))
        resid = []
        for e, idx in groups.items():
            M = _similarity_design(u[idx], v[idx])
            y = np.r_[xi[idx], eta[idx]]
            p = np.linalg.lstsq(M, y, rcond=None)[0]
            resid.append(y - M @ p)
            U[idx], V[idx] = _apply_similarity_inverse(p, xi[idx], eta[idx])

        rms = np.sqrt(np.mean(np.concatenate(resid)**2))*1000.
        if verbose:
            print(f"Iteration {it + 1}: sky residual rms {rms:.2f} mas")

        for q in range(1, 5):
            m = quad == q
            A = _poly(*_norm_rc(rowf[m], colf[m]), deg_forward)
            model.forward[q] = [np.linalg.lstsq(A, t[m], rcond=None)[0]
                                for t in (U, V)]

    # The overall scale and orientation of (u, v) are degenerate with the
    # per-exposure transforms, they stay close to the reference exposure's.
    model.fit_inverse(deg=deg_inverse)

    model.meta = {"n_msa_files": len(msa_files),
                  "n_exposures": len(groups),
                  "n_calibrators": len(cal),
                  "rms_mas": float(rms),
                  "deg_forward": deg_forward, "deg_inverse": deg_inverse}

    return model
