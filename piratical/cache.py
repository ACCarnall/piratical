""" Cache of archive-wide files shared between piratical runs in different
directories: the MSA metadata files and the tables of all public NIRSpec
exposures, MSA sources and MSA astrometry built from MAST queries.

The cache folder is, in order of preference, the cache_dir passed to
piratical_pipeline (see set_cache_dir), the PIRATICAL_CACHE environment
variable, or ~/.cache/piratical. When each table was last updated from
MAST is recorded in cache_info.json in the cache folder. """

import contextlib
import datetime
import json
import os
import shutil

try:
    import fcntl
except ImportError:  # Windows: no locking between runs
    fcntl = None

CACHE_ENV = "PIRATICAL_CACHE"
DEFAULT_CACHE_DIR = os.path.join("~", ".cache", "piratical")
INFO_FILE = "cache_info.json"

EXPOSURES = "NIRSpec_all_exposures.fits"
OBJECTS = "NIRSpec_all_objects.fits"
TRANSFORMS = "NIRSpec_all_msa_transforms.fits"
FIXED_SLIT_EXPOSURES = "NIRSpec_fixed_slit_exposures.fits"
TABLES = [EXPOSURES, OBJECTS, TRANSFORMS, FIXED_SLIT_EXPOSURES]

# Versions of the exposure tables' contents (e.g. which columns they keep).
# A cached table recorded with another version (or none) is updated from
# MAST at the next run. Increase one when its columns change.
TABLE_VERSIONS = {EXPOSURES: 2, FIXED_SLIT_EXPOSURES: 2}

_cache_dir = None


def set_cache_dir(path=None):
    """ Set (and create) the cache folder: path if given, otherwise the
    PIRATICAL_CACHE environment variable, otherwise ~/.cache/piratical.
    Returns its absolute path. """

    global _cache_dir
    path = path or os.environ.get(CACHE_ENV) or DEFAULT_CACHE_DIR
    _cache_dir = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.join(_cache_dir, "msa_files"), exist_ok=True)
    return _cache_dir


def cache_dir():
    """ The cache folder (set with set_cache_dir, or the default). """
    if _cache_dir is None:
        set_cache_dir()
    return _cache_dir


def msa_dir():
    """ Folder of the cached (original, not cut down) MSA files. """
    return os.path.join(cache_dir(), "msa_files")


def path(name):
    """ Path of a file in the cache folder. """
    return os.path.join(cache_dir(), name)


def _read_info():
    try:
        with open(path(INFO_FILE)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _now():
    return datetime.datetime.now(datetime.timezone.utc)


def last_updated(name):
    """ When a cached table was last updated from MAST (a timezone aware
    datetime), or None if it isn't in the cache. Falls back on the file's
    modification time for tables not recorded in cache_info.json. """

    if not os.path.exists(path(name)):
        return None
    stamp = _read_info().get(name, {}).get("updated")
    if stamp:
        return datetime.datetime.fromisoformat(stamp)
    mtime = os.path.getmtime(path(name))
    return datetime.datetime.fromtimestamp(mtime, datetime.timezone.utc)


def info(name, key, default=None):
    """ Other information recorded for a cached table (e.g. version). """
    return _read_info().get(name, {}).get(key, default)


def age_days(name):
    """ Days since a cached table was last updated, None if not cached. """
    updated = last_updated(name)
    if updated is None:
        return None
    return (_now() - updated).total_seconds()/86400.


def outdated(name):
    """ Whether a cached table was made by a version of piratical whose
    table has different contents (see TABLE_VERSIONS). """
    return (name in TABLE_VERSIONS and os.path.exists(path(name))
            and info(name, "version") != TABLE_VERSIONS[name])


def needs_update(name, max_age_days):
    """ Whether a cached table is missing, older than max_age_days, or
    made by a version of piratical with different table contents. """
    age = age_days(name)
    return (age is None or outdated(name)
            or (max_age_days is not None and age > max_age_days))


def record_update(name, **extra):
    """ Record that a cached table has just been updated from MAST. """
    data = _read_info()
    if name in TABLE_VERSIONS:
        extra = {"version": TABLE_VERSIONS[name], **extra}
    data[name] = {"updated": _now().isoformat(timespec="seconds"), **extra}
    tmp = path(INFO_FILE) + f".{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path(INFO_FILE))


def write_table(table, name):
    """ Write an astropy Table to the cache, via a temporary file which is
    renamed into place, so other runs never read a partly written table.
    """
    out = path(name)
    tmp = f"{out}.{os.getpid()}.tmp.fits"
    table.write(tmp, overwrite=True)
    os.replace(tmp, out)


@contextlib.contextmanager
def lock():
    """ Hold an exclusive lock on the cache, so only one run at a time
    updates it (others wait until it's done). """
    if fcntl is None:
        yield
        return
    with open(path(".lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def seed_from_directory(directory="."):
    """ Start the cache off from the files of a run made before the cache
    existed (in directory), so they aren't downloaded again: tables the
    cache doesn't have yet and MSA files missing from it are hard linked
    (or copied) in. Returns the number of files added. """

    if os.path.abspath(directory) == cache_dir():
        return 0

    n = 0
    for name in TABLES:
        src = os.path.join(directory, name)
        if os.path.isfile(src) and not os.path.exists(path(name)):
            _link_or_copy(src, path(name))
            n += 1

    src_dir = os.path.join(directory, "msa_files")
    if os.path.isdir(src_dir):
        have = set(os.listdir(msa_dir()))
        for f in os.listdir(src_dir):
            if (f.endswith("_msa.fits") and f not in have
                    and os.path.isfile(os.path.join(src_dir, f))):
                _link_or_copy(os.path.join(src_dir, f),
                              os.path.join(msa_dir(), f))
                n += 1
    return n


def describe(max_age_days):
    """ One line saying where the cache is and when it was last updated
    (from the exposure table, which all the others follow). """

    updated = last_updated(EXPOSURES)
    if updated is None:
        return f"Piratical: cache at {cache_dir()} is empty."
    local = updated.astimezone().strftime("%Y-%m-%d %H:%M")
    age = age_days(EXPOSURES)
    if age < 1:
        ago = f"{age*24:.0f} hours ago"
    else:
        ago = f"{age:.1f} days ago"
    line = (f"Piratical: cache at {cache_dir()} was last updated from MAST "
            f"on {local} ({ago}).")
    if max_age_days is not None:
        line += f" It's updated when older than {max_age_days:g} days"
        line += " or when force_mast_update=True."
    return line
