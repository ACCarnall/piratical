""" NIRSpec fixed slits: their positions in the focal plane, matching sky
positions to them in MSA exposures (in which the fixed slits are always
open) and in fixed slit mode exposures.

Fixed slit positions are given in the focal plane frame (u, v) of the MSA
shape model (see msa_geometry.MSAShapeModel), so the per-exposure sky
transforms fitted to the MSA files also place the fixed slits on the sky.
Positions within a slit are in the jwst slit frame, where (x, y) run from
-0.5 to 0.5 across the open width and along the open length of the slit.
"""

import os
import json

import numpy as np
import pandas as pd

from .msa_geometry import (load_default_shape_model, tangent_plane,
                           inverse_tangent_plane, _apply_similarity,
                           _apply_similarity_inverse, _poly, _fit_similarity,
                           OPEN_FRACTION_ROW, OPEN_FRACTION_COL, N_ROWS,
                           N_COLS, EXPOSURE_KEYS)

__all__ = ["FIXED_SLITS", "MATCH_FIXED_SLITS", "FixedSlitGeometry",
           "load_fixed_slit_geometry", "learn_fixed_slit_geometry",
           "slit_edge_distance", "match_to_fixed_slits"]

FIXED_SLITS = ["S200A1", "S200A2", "S400A1", "S1600A1", "S200B1"]

# Fixed slits matched to by default
MATCH_FIXED_SLITS = ["S200A1", "S200A2", "S400A1", "S200B1"]

DEFAULT_GEOMETRY_PATH = os.path.join(os.path.dirname(__file__), "data",
                                     "fixed_slits.json")

# SIAF apertures of the fixed slits, whose "ideal" frames are the frames of
# the dither offsets (XOFFSET, YOFFSET) of fixed slit exposures
SIAF_APERTURES = {s: f"NRS_{s}_SLIT" for s in FIXED_SLITS}


class FixedSlitGeometry:
    """ Positions of the fixed slits in the MSA shape model focal plane.

    For each slit, slit_to_uv holds the affine map from the jwst slit frame
    (x, y) to the focal plane (u, v) in arcsec, as [[u0, du/dx, du/dy],
    [v0, dv/dx, dv/dy]], and ideal_to_uv the affine map from the slit's
    SIAF ideal frame (arcsec), in which dither offsets are given. """

    def __init__(self, slits, meta=None):
        self.slits = {name: {k: np.asarray(v, dtype=float)
                             for k, v in d.items()}
                      for name, d in slits.items()}
        self.meta = meta or {}

    def to_json(self, path):
        out = {"slits": {name: {k: v.tolist() for k, v in d.items()}
                         for name, d in self.slits.items()},
               "meta": self.meta}
        with open(path, "w") as f:
            json.dump(out, f, indent=1)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["slits"], d.get("meta"))

    @staticmethod
    def _affine(a, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return (a[0, 0] + a[0, 1]*x + a[0, 2]*y,
                a[1, 0] + a[1, 1]*x + a[1, 2]*y)

    @staticmethod
    def _affine_inverse(a, u, v):
        u, v = np.asarray(u, float) - a[0, 0], np.asarray(v, float) - a[1, 0]
        det = a[0, 1]*a[1, 2] - a[0, 2]*a[1, 1]
        return ((a[1, 2]*u - a[0, 2]*v)/det, (a[0, 1]*v - a[1, 1]*u)/det)

    def to_uv(self, slit, x, y):
        """ Slit frame (x, y) -> focal plane (u, v). """
        return self._affine(self.slits[slit]["slit_to_uv"], x, y)

    def to_slit(self, slit, u, v):
        """ Focal plane (u, v) -> slit frame (x, y). """
        return self._affine_inverse(self.slits[slit]["slit_to_uv"], u, v)

    def ideal_to_uv(self, slit, x_ideal, y_ideal):
        """ SIAF ideal frame of a slit (arcsec) -> focal plane (u, v). """
        return self._affine(self.slits[slit]["ideal_to_uv"], x_ideal,
                            y_ideal)

    def size(self, slit):
        """ Open (width, length) of a slit in arcsec. """
        a = self.slits[slit]["slit_to_uv"]
        return np.hypot(a[0, 1], a[1, 1]), np.hypot(a[0, 2], a[1, 2])

    def corners_uv(self, slit):
        """ Focal plane positions of the corners of a slit's open area. """
        x = np.array([-0.5, 0.5, 0.5, -0.5])
        y = np.array([-0.5, -0.5, 0.5, 0.5])
        return self.to_uv(slit, x, y)


def load_fixed_slit_geometry():
    """ Fixed slit geometry shipped with piratical. """
    return FixedSlitGeometry.from_json(DEFAULT_GEOMETRY_PATH)


def learn_fixed_slit_geometry(msa_ref, fore_ref, ote_ref, model=None,
                              n_per_quadrant=400, wavelength=2e-6, deg=4,
                              seed=1):
    """ Fixed slit positions in the MSA shape model focal plane, from the
    jwst msa, fore and ote reference files (CRDS), which give the
    positions of the shutters and fixed slits in V2V3. The shape model
    focal plane is mapped to V2V3 by a polynomial fitted to the positions
    of random points in the shutters of all four quadrants, which the
    fixed slits lie between. Positions vary by < 2 mas between the fore
    references for different filters, and with wavelength.

    Needs stdatamodels (part of the jwst pipeline) and pysiaf. """

    import pysiaf
    from stdatamodels.jwst.datamodels import MSAModel, FOREModel, OTEModel

    if model is None:
        model = load_default_shape_model()

    msa = MSAModel(msa_ref)
    with FOREModel(fore_ref) as f:
        fore = f.model
    with OTEModel(ote_ref) as f:
        ote = f.model

    def to_v23(quadrant, index, x, y):
        """ jwst slit frame positions -> V2V3 (arcsec). """
        q = getattr(msa, f"Q{quadrant}")
        _, xc, yc, xs, ys = q.data[index]
        xm, ym = q.model(np.asarray(x)*xs + xc, np.asarray(y)*ys + yc)
        lam = np.full(np.shape(xm), wavelength)
        xo, yo = (fore(xm, ym, lam) if fore.n_inputs == 3
                  else fore(xm, ym))[:2]
        v2, v3 = (ote(xo, yo, lam) if ote.n_inputs == 3
                  else ote(xo, yo))[:2]
        return np.asarray(v2, float), np.asarray(v3, float)

    # Random points in the open areas of shutters in every quadrant. The
    # jwst slit frame spans the open area of a shutter, the shape model's
    # fractional shutter coordinates the full pitch
    rng = np.random.default_rng(seed)
    u, v, v2, v3 = [], [], [], []
    for q in range(1, 5):
        rows = rng.integers(1, N_ROWS + 1, n_per_quadrant)
        cols = rng.integers(1, N_COLS + 1, n_per_quadrant)
        dx = rng.uniform(-0.5, 0.5, n_per_quadrant)
        dy = rng.uniform(-0.5, 0.5, n_per_quadrant)
        for r, c, x, y in zip(rows, cols, dx, dy):
            p2, p3 = to_v23(q, r + (c - 1)*N_ROWS - 1, x, y)
            v2.append(float(p2))
            v3.append(float(p3))
        uu, vv = model.focal_plane(np.full(n_per_quadrant, q),
                                   rows + OPEN_FRACTION_ROW*dx,
                                   cols + OPEN_FRACTION_COL*dy)
        u += list(uu)
        v += list(vv)
    u, v, v2, v3 = map(np.array, (u, v, v2, v3))
    ok = np.isfinite(u) & np.isfinite(v) & np.isfinite(v2) & np.isfinite(v3)
    u, v, v2, v3 = u[ok], v[ok], v2[ok], v3[ok]

    v2_0, v3_0 = v2.mean(), v3.mean()
    A = _poly((v2 - v2_0)/100., (v3 - v3_0)/100., deg)
    cu = np.linalg.lstsq(A, u, rcond=None)[0]
    cv = np.linalg.lstsq(A, v, rcond=None)[0]
    rms_mas = 1000.*np.sqrt(np.mean((A @ cu - u)**2 + (A @ cv - v)**2))

    def v23_to_uv(p2, p3):
        A = _poly((np.asarray(p2) - v2_0)/100., (np.asarray(p3) - v3_0)/100.,
                  deg)
        return A @ cu, A @ cv

    def fit_affine(x, y, uu, vv):
        D = np.c_[np.ones_like(x), x, y]
        return np.array([np.linalg.lstsq(D, t, rcond=None)[0]
                         for t in (uu, vv)])

    siaf = pysiaf.Siaf("NIRSpec")
    g = np.linspace(-0.5, 0.5, 5)
    x, y = (a.ravel() for a in np.meshgrid(g, g))

    slits = {}
    for i, name in enumerate(FIXED_SLITS):
        uu, vv = v23_to_uv(*to_v23(5, i, x, y))
        slit_to_uv = fit_affine(x, y, uu, vv)

        aperture = siaf[SIAF_APERTURES[name]]
        xi, yi = (a.ravel()*2. for a in np.meshgrid(g, g))
        uu, vv = v23_to_uv(*aperture.idl_to_tel(xi, yi))
        ideal_to_uv = fit_affine(xi, yi, uu, vv)

        slits[name] = {"slit_to_uv": slit_to_uv, "ideal_to_uv": ideal_to_uv}

    msa.close()

    meta = {"msa_ref": os.path.basename(msa_ref),
            "fore_ref": os.path.basename(fore_ref),
            "ote_ref": os.path.basename(ote_ref),
            "siaf_prd": str(getattr(siaf, "prd_version", "")),
            "uv_to_v2v3_rms_mas": float(rms_mas),
            "n_points": int(len(u))}

    return FixedSlitGeometry(slits, meta)


# ---------------------------------------------------------------- matching

def slit_edge_distance(geometry, slit, x, y):
    """ Distance (mas) from slit frame positions to the edge of a slit's
    open area, positive inside. """
    width, length = geometry.size(slit)
    dx = 1000.*(width/2 - np.abs(np.asarray(x))*width)
    dy = 1000.*(length/2 - np.abs(np.asarray(y))*length)
    return np.where((dx >= 0) & (dy >= 0), np.minimum(dx, dy),
                    -np.hypot(np.minimum(dx, 0), np.minimum(dy, 0)))


def sky_to_uv(ra, dec, transform):
    """ Sky positions -> focal plane (u, v) for one exposure, where
    transform is a row of a sky transform table (see
    msa_geometry.fit_exposure_transforms). """
    p = [transform["a"], transform["b"], transform["tx"], transform["ty"]]
    xi, eta = tangent_plane(np.asarray(ra, float), np.asarray(dec, float),
                            transform["ra0"], transform["dec0"])
    return _apply_similarity_inverse(p, xi, eta)


def uv_to_sky(u, v, transform):
    """ Inverse of sky_to_uv. """
    p = [transform["a"], transform["b"], transform["tx"], transform["ty"]]
    xi, eta = _apply_similarity(p, np.asarray(u, float),
                                np.asarray(v, float))
    return inverse_tangent_plane(xi, eta, transform["ra0"],
                                 transform["dec0"])


def match_to_fixed_slits(ra, dec, transforms, slits=None, geometry=None,
                         margin_mas=0., error_margin=0., ids=None):
    """ Find which sky positions fall inside the open area of the fixed
    slits in which MSA exposures, in which the fixed slits are always open.

    As for msa_geometry.match_to_open_shutters, a position matches if it
    is at least margin_mas + error_margin*position_error_mas inside the
    slit, and transforms is the table of exposure sky transforms.

    Returns a pandas DataFrame with one row per position per exposure per
    slit, with the slit frame position (x_slit, y_slit) and the distance
    inside the slit (edge_distance_mas). """

    from astropy.coordinates import SkyCoord
    import astropy.units as u

    if geometry is None:
        geometry = load_fixed_slit_geometry()
    if slits is None:
        slits = MATCH_FIXED_SLITS

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    ids = np.arange(len(ra)) if ids is None else np.asarray(ids)

    columns = ["input_index", "ra", "dec"] + EXPOSURE_KEYS + [
        "fixed_slit", "x_slit", "y_slit", "edge_distance_mas",
        "position_error_mas", "astrometry", "fileSetName", "n_calibrators",
        "rms_mas"]

    tr = transforms[transforms["fit_ok"].astype(bool)].reset_index(drop=True)
    if len(tr) == 0 or len(ra) == 0:
        return pd.DataFrame(columns=columns)

    # Sky positions of the slit centres in each exposure, to pre-select
    # (position, exposure, slit) candidates
    out = []
    pos = SkyCoord(ra*u.deg, dec*u.deg)
    for slit in slits:
        # Exposures in which this slit is read out (fixed slit mode
        # subarrays read out only some)
        if "slits" in tr.columns:
            has = np.array([slit in str(s).split(",") for s in tr["slits"]])
            tr_slit = tr[has].reset_index(drop=True)
        else:
            tr_slit = tr
        if len(tr_slit) == 0:
            continue

        width, length = geometry.size(slit)
        uc, vc = geometry.to_uv(slit, 0., 0.)
        centre = np.array([uv_to_sky(uc, vc, t)
                           for _, t in tr_slit.iterrows()])
        centres = SkyCoord(centre[:, 0]*u.deg, centre[:, 1]*u.deg)
        radius = (np.hypot(width, length)/2 + 1.)*u.arcsec
        i_pos, i_exp, _, _ = centres.search_around_sky(pos, radius)

        for k in np.unique(i_exp):
            t = tr_slit.iloc[k]
            sel = i_pos[i_exp == k]
            x, y = geometry.to_slit(slit, *sky_to_uv(ra[sel], dec[sel], t))
            dist = slit_edge_distance(geometry, slit, x, y)
            err = t["position_error_mas"]
            inside = dist >= margin_mas + error_margin*err
            if not np.any(inside):
                continue

            out.append(pd.DataFrame({
                "input_index": ids[sel], "ra": ra[sel], "dec": dec[sel],
                "msa_file": t["msa_file"],
                "msa_metadata_id": t["msa_metadata_id"],
                "dither_point_index": t["dither_point_index"],
                "fixed_slit": slit, "x_slit": x, "y_slit": y,
                "edge_distance_mas": dist, "position_error_mas": err,
                "astrometry": t["astrometry"],
                "fileSetName": t["fileSetName"],
                "n_calibrators": t["n_calibrators"],
                "rms_mas": t["rms_mas"]})[inside])

    if not out:
        return pd.DataFrame(columns=columns)

    return pd.concat(out, ignore_index=True)[columns]


# ------------------------------------------------ MSA file fixed slit rows

# jwst's fixed slit numbers (jwst.assign_wcs.nirspec.FIXED_SLIT_NUMS)
FIXED_SLIT_NUMS = {"S200A1": 1, "S200A2": 2, "S400A1": 3, "S1600A1": 4,
                   "S200B1": 5}

# Source IDs given to input sources added to MSA files in fixed slits are
# this plus their row in the input catalogue
FS_SOURCE_ID_OFFSET = 900000000


def fixed_slit_id(name):
    """ The slit ID (SLITID) jwst gives a fixed slit (nrs_fs_slit_id). """
    return -100 - FIXED_SLIT_NUMS[str(name).strip().upper()]


def _text(values):
    return np.char.strip(np.asarray(
        [v.decode() if isinstance(v, bytes) else str(v) for v in values],
        dtype=str))


def msa_slit_ids(shutters):
    """ Slitlet IDs of the rows of an MSA file SHUTTER_INFO table, with
    jwst's fixed slit IDs for fixed slit rows (whose slitlet_id is -1). """
    ids = np.asarray(shutters["slitlet_id"]).astype(np.int64).copy()
    if "fixed_slit" not in shutters.dtype.names:
        return ids
    fs = np.char.upper(_text(shutters["fixed_slit"]))
    for name in FIXED_SLIT_NUMS:
        ids[fs == name] = fixed_slit_id(name)
    return ids


def fixed_slit_passes(hits, occupied):
    """ Split sources to add to the fixed slits of an MSA file into level 2
    passes: jwst takes one source per fixed slit per dither, so sources
    sharing a fixed slit in a dither, with each other or with a source
    already there, go in separate passes.

    hits: DataFrame with source_id, msa_metadata_id, dither_point_index and
    fixed_slit columns, one row per source per dither per slit.
    occupied: dict of pass number -> set of (msa_metadata_id, dither,
    fixed_slit) slots already taken.

    Returns a dict of source_id -> pass number (from 1). """

    occupied = {p: set(s) for p, s in occupied.items()}
    passes = {}
    for sid, g in hits.groupby("source_id", sort=True):
        slots = set(zip(g["msa_metadata_id"].astype(int),
                        g["dither_point_index"].astype(int),
                        g["fixed_slit"].astype(str)))
        p = 1
        while slots & occupied.get(p, set()):
            p += 1
        occupied.setdefault(p, set()).update(slots)
        passes[int(sid)] = p
    return passes


def fixed_slit_shutter_rows(hits, columns):
    """ MSA file SHUTTER_INFO rows placing sources in fixed slits, as a
    dict of column -> array for the given columns. hits has one row per
    source per dither, with source_id, msa_metadata_id, dither_point_index,
    fixed_slit and slit frame position x_slit, y_slit columns. """

    n = len(hits)
    values = {
        "slitlet_id": np.full(n, -1),
        "msa_metadata_id": hits["msa_metadata_id"].astype(int).values,
        "shutter_quadrant": np.zeros(n, int),
        "shutter_row": np.zeros(n, int),
        "shutter_column": np.zeros(n, int),
        "source_id": hits["source_id"].astype(np.int64).values,
        "background": np.full(n, "N"),
        "shutter_state": np.full(n, "OPEN"),
        # jwst's position in the slit runs from 0 to 1
        "estimated_source_in_shutter_x": hits["x_slit"].values + 0.5,
        "estimated_source_in_shutter_y": hits["y_slit"].values + 0.5,
        "dither_point_index": hits["dither_point_index"].astype(int).values,
        "primary_source": np.full(n, "Y"),
        "fixed_slit": hits["fixed_slit"].astype(str).values}

    out = {}
    for c in columns:
        out[c] = values[c] if c in values else np.zeros(n)
    return out


def append_table_rows(hdu, rows):
    """ Copy of a FITS binary table HDU with rows (dict of column -> array)
    appended, adding any columns of rows the table doesn't have yet (e.g.
    fixed_slit in old MSA files). """

    from astropy.io import fits

    n_old = len(hdu.data)
    n_new = len(next(iter(rows.values()))) if rows else 0
    cols = list(hdu.columns)

    if "fixed_slit" in rows and "fixed_slit" not in hdu.columns.names:
        cols.append(fits.Column(name="fixed_slit", format="7A",
                                array=np.full(n_old, "NONE")))

    new = fits.BinTableHDU.from_columns(fits.ColDefs(cols),
                                        nrows=n_old + n_new,
                                        header=hdu.header, name=hdu.name)
    for c, v in rows.items():
        new.data[c][n_old:] = v
    return new


# ------------------------------------------------- fixed slit mode exposures

# Position errors (mas) of fixed slit mode exposure transforms: placing
# the target at its planned position, which a target acquisition achieves
# to ~20 mas, or from the header pointing, good to a few tenths of an
# arcsec
FS_POSITION_ERROR_MAS = {"target_acq": 20., "header": 300.}

# The slit outlines (s_region) of fixed slit cal products are the RA, Dec
# bounding boxes of the slits extended to +-OUTLINE_Y along their length
OUTLINE_Y = 0.55

# Fixed slits read out by each subarray (jwst get_open_fixed_slits), all
# of them for others (FULL, ALLSLITS)
SUBARRAY_SLITS = {"SUBS200A1": ["S200A1"], "SUBS200A2": ["S200A2"],
                  "SUBS400A1": ["S400A1"], "SUBS200B1": ["S200B1"],
                  "SUB2048": ["S1600A1"], "SUB512": ["S1600A1"],
                  "SUB512S": ["S1600A1"], "SUB1024A": ["S1600A1"],
                  "SUB1024B": ["S1600A1"]}


def subarray_slits(subarray):
    """ Fixed slits extracted by jwst for a fixed slit mode subarray. """
    return SUBARRAY_SLITS.get(str(subarray).strip().upper(), FIXED_SLITS)


def _outline_boxes(s_region, ra0, dec0):
    """ Centres and sizes (arcsec, in the tangent plane at ra0, dec0) of
    the slit outlines in an s_region, as an (n, 4) array of
    xi, eta, width, height. """
    from .msa_geometry import parse_s_region
    boxes = []
    for poly in parse_s_region(s_region):
        xi, eta = tangent_plane(poly[:, 0], poly[:, 1], ra0, dec0)
        boxes.append([(xi.max() + xi.min())/2, (eta.max() + eta.min())/2,
                      np.ptp(xi), np.ptp(eta)])
    return np.array(boxes).reshape(-1, 4)


def _slit_box_sizes(geometry, slits, phi):
    """ Bounding box sizes (arcsec) of the slit outlines for transform
    rotations phi (radians): array (n_phi, n_slits, 2). """
    x = np.array([-0.5, 0.5, 0.5, -0.5])
    y = OUTLINE_Y*np.array([-1, -1, 1, 1])
    c, s = np.cos(phi)[:, None, None], np.sin(phi)[:, None, None]
    uv = np.array([geometry.to_uv(sl, x, y) for sl in slits])  # (ns, 2, 4)
    u = uv[:, 0] - uv[:, 0].mean(axis=1, keepdims=True)
    v = uv[:, 1] - uv[:, 1].mean(axis=1, keepdims=True)
    xi, eta = c*u - s*v, s*u + c*v
    return np.stack([np.ptp(xi, axis=2), np.ptp(eta, axis=2)], axis=2)


def fit_fixed_slit_visit(exposures, geometry=None, max_match=2.,
                         sigma_centre=0.5, sigma_box=0.005,
                         max_header_offset=5.):
    """ Sky transforms (focal plane (u, v) -> sky, as for MSA exposures) of
    the exposures of one fixed slit mode visit (rows of
    get_nirspec_fixed_slit_exposures with the same target and primary
    slit, fxd_slit, taken at one roll).

    The planned target (targ_ra, targ_dec) is placed at its dither offset
    (xoffset, yoffset) in the SIAF ideal frame of the primary slit, as
    jwst assumes in extract_2d. After a target acquisition this is good to
    ~20 mas, better than the header pointing, which can be out by a few
    tenths of an arcsec. Without one the header pointing is used.

    The rotation comes from the slit outlines (s_region), the RA, Dec
    bounding boxes of the slits in the header pointing: from their centres
    where the visit has several slits or dither positions (the relative
    pointing of the dithers is good to a few mas), or else from their
    shape, which leaves a mirror ambiguity, resolved by the header
    pointing. Visits where this isn't clear get fit_ok False.

    Returns a DataFrame with one row per exposure: fileSetName, the
    transform (a, b, tx, ty, ra0, dec0), fit_ok, astrometry ("target_acq"
    or "header"), position_error_mas, n_outlines (outlines matched to
    slits), rms_mas (of the outline centres about the fit) and
    header_offset_mas (of the header pointing from the planned target
    position), with its components header_dxi_mas, header_deta_mas in
    the tangent plane at the target (header minus planned). """

    if geometry is None:
        geometry = load_fixed_slit_geometry()

    exp = exposures.drop_duplicates("fileSetName").reset_index(drop=True)
    out = pd.DataFrame({"fileSetName": exp["fileSetName"].values,
                        "a": np.nan, "b": np.nan, "tx": np.nan,
                        "ty": np.nan, "ra0": np.nan, "dec0": np.nan,
                        "fit_ok": False, "astrometry": "",
                        "position_error_mas": np.nan, "n_outlines": 0,
                        "rms_mas": np.nan, "header_offset_mas": np.nan,
                        "header_dxi_mas": np.nan,
                        "header_deta_mas": np.nan})

    primary = str(exp["fxd_slit"].iloc[0]).strip().upper()
    ra0 = float(exp["targ_ra"].iloc[0])
    dec0 = float(exp["targ_dec"].iloc[0])
    if (primary not in geometry.slits or not np.isfinite(ra0)
            or not np.isfinite(dec0)):
        return out

    # Target position (uv) in each exposure, and the outlines
    ut, vt = geometry.ideal_to_uv(
        primary, np.nan_to_num(exp["xoffset"].astype(float).values),
        np.nan_to_num(exp["yoffset"].astype(float).values))
    k_box, boxes = [], []
    for k, s_region in enumerate(exp["s_region"]):
        b = _outline_boxes(s_region, ra0, dec0)
        k_box += [k]*len(b)
        boxes.append(b)
    k_box, boxes = np.array(k_box, int), np.concatenate(boxes)
    if len(boxes) == 0:
        return out

    # Slit centres relative to the target in each outline's exposure
    slits = [s for s in FIXED_SLITS if s in geometry.slits]
    uv_s = np.array([geometry.to_uv(s, 0., 0.) for s in slits])
    du = uv_s[None, :, 0] - ut[k_box, None]        # (n_box, n_slits)
    dv = uv_s[None, :, 1] - vt[k_box, None]

    # Grid search over the rotation: match outlines to the nearest slit
    # (outlines further than max_match from any are ignored), score the
    # outline centres (allowing for a header pointing offset) and sizes
    phi = np.radians(np.arange(0., 360., 0.05))
    c, s = np.cos(phi)[:, None, None], np.sin(phi)[:, None, None]
    pxi, peta = c*du - s*dv, s*du + c*dv           # (n_phi, n_box, n_sl)
    rxi = boxes[None, :, 0, None] - pxi
    reta = boxes[None, :, 1, None] - peta

    # Header offset from the outline nearest its prediction
    dist = np.hypot(rxi, reta)
    best = dist.reshape(len(phi), -1).argmin(axis=1)
    off_xi = rxi.reshape(len(phi), -1)[np.arange(len(phi)), best]
    off_eta = reta.reshape(len(phi), -1)[np.arange(len(phi)), best]
    dist = np.hypot(rxi - off_xi[:, None, None], reta - off_eta[:, None, None])
    near = dist.argmin(axis=2)                       # (n_phi, n_box)
    d_near = np.take_along_axis(dist, near[..., None], axis=2)[..., 0]
    matched = d_near < max_match

    sizes = _slit_box_sizes(geometry, slits, phi)    # (n_phi, n_sl, 2)
    size_near = np.take_along_axis(sizes, near[..., None], axis=1)
    d_size = np.hypot(*(size_near - boxes[None, :, 2:]).transpose(2, 0, 1))

    chi2 = np.where(matched, (d_near/sigma_centre)**2
                    + (d_size/sigma_box)**2, (max_match/sigma_centre)**2
                    + 100.)
    chi2 = chi2.sum(axis=1) + (np.hypot(off_xi, off_eta)/2.)**2
    i_best = int(np.argmin(chi2))

    # Distinct alternative rotations shouldn't fit nearly as well
    sep = np.abs((phi - phi[i_best] + np.pi) % (2*np.pi) - np.pi)
    alt = chi2[sep > np.radians(2.)]
    if len(alt) and alt.min() - chi2[i_best] < 9.:
        return out

    m = matched[i_best]
    near_b = near[i_best][m]
    u_pts = du[m, near_b]
    v_pts = dv[m, near_b]
    xi_pts, eta_pts = boxes[m, 0], boxes[m, 1]
    if len(set(zip(np.round(u_pts, 3), np.round(v_pts, 3)))) >= 2:
        # Rotation (and scale) from the outline centres
        q, rms, n = _fit_similarity(u_pts, v_pts, xi_pts, eta_pts,
                                    n_clip=0)
        a, b = q[0], q[1]
    else:
        a, b = np.cos(phi[i_best]), np.sin(phi[i_best])

    res_xi = xi_pts - (a*u_pts - b*v_pts)
    res_eta = eta_pts - (b*u_pts + a*v_pts)
    d_xi, d_eta = res_xi.mean(), res_eta.mean()
    header_offset = np.hypot(d_xi, d_eta)
    if header_offset > max_header_offset:
        return out

    ta = bool(exp["ta"].iloc[0]) if "ta" in exp.columns else False
    astrometry = "target_acq" if ta else "header"
    shift = (0., 0.) if ta else (d_xi, d_eta)

    out["a"], out["b"] = a, b
    out["tx"] = -(a*ut - b*vt) + shift[0]
    out["ty"] = -(b*ut + a*vt) + shift[1]
    out["ra0"], out["dec0"] = ra0, dec0
    out["fit_ok"] = True
    out["astrometry"] = astrometry
    out["position_error_mas"] = FS_POSITION_ERROR_MAS[astrometry]
    out["n_outlines"] = np.bincount(k_box[m], minlength=len(exp))
    out["rms_mas"] = 1000.*np.sqrt(np.mean((res_xi - d_xi)**2
                                           + (res_eta - d_eta)**2))
    out["header_offset_mas"] = 1000.*header_offset
    out["header_dxi_mas"] = 1000.*d_xi
    out["header_deta_mas"] = 1000.*d_eta
    return out


def fixed_slit_mode_transforms(exposures, geometry=None):
    """ Sky transforms of fixed slit mode exposures (a table from
    get_nirspec_fixed_slit_exposures), one row per exposure, in the format
    match_to_fixed_slits takes, with the slits extracted from each
    (slits, comma separated). Exposures are fitted together by visit,
    target and primary slit (see fit_fixed_slit_visit). """

    if geometry is None:
        geometry = load_fixed_slit_geometry()

    exp = exposures.drop_duplicates("fileSetName").reset_index(drop=True)
    exp["visit"] = exp["fileSetName"].str[:13]
    keys = [exp["visit"], exp["fxd_slit"].str.strip(),
            exp["targ_ra"].round(7), exp["targ_dec"].round(7)]

    fits = [fit_fixed_slit_visit(g, geometry)
            for _, g in exp.groupby(keys, sort=False, dropna=False)]
    columns = ["fileSetName", "a", "b", "tx", "ty", "ra0", "dec0", "fit_ok",
               "astrometry", "position_error_mas", "n_outlines", "rms_mas",
               "header_offset_mas", "header_dxi_mas", "header_deta_mas"]
    tr = pd.concat(fits, ignore_index=True) if fits else \
        pd.DataFrame(columns=columns)

    info = exp.set_index("fileSetName")
    tr["msa_file"] = ""
    tr["msa_metadata_id"] = 0
    tr["dither_point_index"] = info.loc[tr["fileSetName"],
                                        "patt_num"].astype(int).values
    tr["n_calibrators"] = 0
    tr["slits"] = [",".join(subarray_slits(sub)) for sub in
                   info.loc[tr["fileSetName"], "subarray"]]
    return tr


def header_frame_position(ra, dec, transform):
    """ Where the header pointing (WCS) of a fixed slit mode exposure puts
    a sky position, given its transform (fixed_slit_mode_transforms):
    shifted by the header pointing offset where the transform places the
    target from a target acquisition rather than the header. """
    if transform["astrometry"] != "target_acq":
        return ra, dec
    xi, eta = tangent_plane(np.asarray(ra, float), np.asarray(dec, float),
                            transform["ra0"], transform["dec0"])
    return inverse_tangent_plane(xi + transform["header_dxi_mas"]/1000.,
                                 eta + transform["header_deta_mas"]/1000.,
                                 transform["ra0"], transform["dec0"])
