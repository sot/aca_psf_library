"""Make an ACA PSF library from flight data.

The library is a set of 8x8 pixel images of the integrated (pixelated) ACA PSF on a
``NBINS`` x ``NBINS`` grid of sub-pixel centroid positions covering the central pixel of
the 8x8 image, padded by one bin on each side for interpolation. Library files written
by this module are read by ``chandra_aca.aca_image.AcaPsfLibrary``.
"""

import logging
import subprocess
from collections import defaultdict
from pathlib import Path

import astropy.stats
import astropy.units as u
import numpy as np
from astropy.table import Table
from chandra_aca.aca_image import centroid_fm
from chandra_aca.dark_subtract import get_dark_current_imgs as get_dark_current_imgs_dn
from chandra_aca.dark_subtract import get_tccd_data
from cxotime import CxoTime
from kadi import events
from kadi.commands import states
from mica.archive import aca_dark, aca_l0
from mica.stats import guide_stats

# The centroids we want are between the middle of the 4th pixel [idx 3] and middle of the
# 5th pixel [idx 4]
LOW = 3
HI = 4
# Sampling this in 10 x 10 bins
NBINS = 10

EIGHT_LABELS = np.array([['A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G1', 'H1'],
                         ['I1', 'J1', 'K1', 'L1', 'M1', 'N1', 'O1', 'P1'],
                         ['A2', 'B2', 'C2', 'D2', 'E2', 'F2', 'G2', 'H2'],
                         ['I2', 'J2', 'K2', 'L2', 'M2', 'N2', 'O2', 'P2'],
                         ['A3', 'B3', 'C3', 'D3', 'E3', 'F3', 'G3', 'H3'],
                         ['I3', 'J3', 'K3', 'L3', 'M3', 'N3', 'O3', 'P3'],
                         ['A4', 'B4', 'C4', 'D4', 'E4', 'F4', 'G4', 'H4'],
                         ['I4', 'J4', 'K4', 'L4', 'M4', 'N4', 'O4', 'P4']])


BGDPIX = ['A1', 'B1', 'G1', 'H1', 'I4', 'J4', 'O4', 'P4']

logger = logging.getLogger(__name__)

# Remote mica ACA L0 archive on HEAD (see ska_trend.centroid_dashboard.app)
ACA_L0_REMOTE_ROOT = "kady:/proj/sot/ska/data/mica/archive/aca0/"


def get_missing_aca_l0_files(start, stop, slot, imgsize=None):
    """Get mica ACA L0 image files for ``start`` to ``stop`` that are not on local disk.

    Uses the local ``archfiles.db3`` index to determine which files are needed.

    Parameters
    ----------
    start : CxoTimeLike
        Start time.
    stop : CxoTimeLike
        Stop time.
    slot : int
        ACA slot.
    imgsize : list of int, optional
        Image sizes to include (default [4, 6, 8]).

    Returns
    -------
    list of str
        Paths of missing files relative to the ACA L0 archive root.
    """
    data_root = Path(aca_l0.CONFIG["data_root"])
    files = aca_l0.get_files(start=start, stop=stop, slots=[slot], imgsize=imgsize)
    return [str(Path(f).relative_to(data_root)) for f in files if not Path(f).exists()]


def sync_aca_l0_files(start, stop, slot, imgsize=None):
    """Copy any missing mica ACA L0 image files for ``start`` to ``stop`` from HEAD.

    Requires passwordless ssh access to the remote host (``ACA_L0_REMOTE_ROOT``).

    Parameters
    ----------
    start : CxoTimeLike
        Start time.
    stop : CxoTimeLike
        Stop time.
    slot : int
        ACA slot.
    imgsize : list of int, optional
        Image sizes to include (default [4, 6, 8]).

    Returns
    -------
    list of str
        Paths of the copied files relative to the ACA L0 archive root.
    """
    missing = get_missing_aca_l0_files(start, stop, slot, imgsize)
    rsync_aca_l0_files(missing)
    return missing


def rsync_aca_l0_files(paths):
    """Copy ACA L0 files from HEAD in a single rsync call.

    Files are copied from ``ACA_L0_REMOTE_ROOT`` into the local mica ACA L0 archive.
    Nothing is done if ``paths`` is empty.

    Parameters
    ----------
    paths : list of str
        Paths relative to the ACA L0 archive root.

    Raises
    ------
    RuntimeError
        If rsync returns a non-zero exit status.
    """
    if not paths:
        return
    data_root = Path(aca_l0.CONFIG["data_root"])
    print(f"Copying {len(paths)} ACA L0 files from {ACA_L0_REMOTE_ROOT}")
    cmds = [
        "rsync",
        "-a",
        "--files-from=-",
        ACA_L0_REMOTE_ROOT,
        f"{data_root}/",
    ]
    proc = subprocess.run(cmds, input="\n".join(paths), text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"rsync of ACA L0 files failed (returncode={proc.returncode}): "
            f"{' '.join(cmds)}"
        )


# generalize this so we can use gaussian later
centroid = centroid_fm


def get_dark_current_imgs(images, select="nearest"):
    """Get the dark current (DN) for each 8x8 ACA L0 image in ``images``.

    The dark calibration is selected relative to the time of the first image. For each
    image, the dark cal 8x8 cutout at the image IMGROW0/IMGCOL0 is scaled from the
    dark cal CCD temperature to the CCD temperature at the image time (AACCCDPT from
    cheta, smoothed), then converted from e-/s to DN using the image integration time.

    Parameters
    ----------
    images : list of ACAImage
        8x8 images from ``mica.archive.aca_l0.get_l0_images``.
    select : str, optional
        Dark cal selection relative to the first image: "before", "nearest" (default)
        or "after".

    Returns
    -------
    numpy.ndarray
        Array of shape (N, 8, 8) with the dark current in DN for each image.
    """
    times = np.array([img.meta["TIME"] for img in images])
    img_table = Table(
        {
            "IMGROW0_8X8": np.array([img.row0 for img in images], dtype=np.int64),
            "IMGCOL0_8X8": np.array([img.col0 for img in images], dtype=np.int64),
            "INTEG": np.array([img.meta["INTEG"] for img in images]),
        }
    )
    dark = aca_dark.get_dark_cal_props(times[0], select=select, include_image=True)
    t_ccds = get_tccd_data(times, source="cheta")
    return get_dark_current_imgs_dn(img_table, dark["image"], dark["ccd_temp"], t_ccds)


def obs_slot_psf(obsid, slot, remote_copy=True, dark_subtract=True):
    """Make mean PSF images for one star (obsid and slot) on the sub-pixel centroid grid.

    The 8x8 images over the observation dwell are binned by first moment centroid on an
    ``NBINS`` x ``NBINS`` grid covering the central pixel (``LOW`` to ``HI`` in row and
    col). In each bin, images with a total within 1% of the median are kept,
    sigma-clipped pixel by pixel and averaged, and the mean image is normalized to a
    sum of 1. Bins with fewer than 10 images, or with fewer than 5 unclipped samples
    in any pixel, are skipped, so the returned dict may have fewer than ``NBINS**2``
    entries. Images with a non-finite or non-positive total flux are ignored. Bins
    are also skipped if their clipped mean cannot be normalized to a positive flux.

    Parameters
    ----------
    obsid : int
        Observation ID.
    slot : int
        ACA slot.
    remote_copy : bool, optional
        If True (default), first copy any missing mica ACA L0 files from HEAD.
    dark_subtract : bool, optional
        If True (default), subtract the temperature-scaled dark current from the
        nearest dark calibration from each image before centroiding and stacking.

    Returns
    -------
    psf_images : dict
        Mean normalized 8x8 PSF image for each filled bin, keyed by (row_bin, col_bin).
    counts : numpy.ndarray
        ``NBINS`` x ``NBINS`` integer histogram of the image centroids.
    rs : list of float
        Row centroids of the images used.
    cs : list of float
        Column centroids of the images used.

    Raises
    ------
    ValueError
        If there are no 8x8 images for the observation and slot.
    """
    # Should we cut off the beginning and end of the dwell?
    dwell = events.dwells.filter(obsid=obsid)[0]
    if remote_copy:
        sync_aca_l0_files(dwell.start, dwell.stop, slot, imgsize=[8])
    images_l0 = aca_l0.get_l0_images(dwell.start, dwell.stop, slot=slot, imgsize=[8])
    if len(images_l0) == 0:
        raise ValueError(f"No 8x8 images for obsid {obsid} slot {slot}")

    images = np.array([np.array(img, dtype=float) for img in images_l0])
    if dark_subtract:
        # Do not clip negative values, to avoid biasing the mean PSF in the wings
        images = images - get_dark_current_imgs(images_l0)

    psf_map = defaultdict(list)
    bin_edges = np.linspace(LOW, HI, NBINS + 1)
    mid = (LOW + HI) / 2.
    rs = []
    cs = []
    for img, image_norm in zip(images, images.sum(axis=(1, 2)), strict=True):
        if not np.isfinite(image_norm) or image_norm <= 0:
            continue
        try:
            r, c, _ = centroid(np.array(img))
        except ValueError:
            # Non-positive norm, e.g. a bad or empty image after dark subtraction
            continue
        # Skip any that fall outside the inner half-pixel box
        if (abs(r - mid) >= .5) or (abs(c - mid) >= .5):
            continue
        # Save these for distribution map
        rs.append(r)
        cs.append(c)
        # Not sure about the best way to index these, but digitize give the
        # in index of the right edge, so subtracting 1 for now to give range 0 to 9
        rb = np.digitize([r], bin_edges)[0] - 1
        cb = np.digitize([c], bin_edges)[0] - 1
        psf_map[(rb, cb)].append(img)

    # Bin the centroid locations in the middle up in a 10x10 array just to see distribution
    H, xedges, yedges = np.histogram2d(rs, cs, bins=[NBINS, NBINS], range=[[LOW, HI], [LOW, HI]])

    # Make psf images
    psf_images = {}
    for loc in psf_map:
        # N x 64 stack of pixels
        loc_images = np.array(psf_map[loc])
        if len(loc_images) < 10:
            continue
        # use the sum over two axes to sum up all the pixels in each 8x8 image
        norms = np.sum(loc_images, axis=(1, 2)).clip(1, None)
        # clip to just use images within 1% of median sum
        # This would be too restrictive on anything but bright star data
        loc_images = loc_images[(abs(norms - np.median(norms)) / np.median(norms)) < .01]
        # May also decide to only use N images or other filters.  Also not sure
        # if we want the mean or the median pixel value for each pixel at this
        # point.

        # Sigma clip these in pixel stacks (the axis=0 bit)
        loc_images = astropy.stats.sigma_clip(loc_images, axis=0, sigma=2)
        # Are enough samples left around?
        if np.any(np.sum(~loc_images.mask, axis=0) < 5):
            continue
        # Get the mean image of the sigma-clip/masked data, throw out the mask
        mean_image = np.mean(loc_images, axis=0).data
        mean_norm = mean_image.sum()
        if not np.isfinite(mean_norm) or mean_norm <= 0:
            continue
        psf_images[loc] = mean_image / mean_norm

    return psf_images, H.astype(int), rs, cs


def get_obs_slots(
    start=None,
    stop=None,
    t_ccd_max=-10.0,
    mag_max=6.75,
    dither_min=16.0,
    dur_min=10000,
    er_only=False,
    n100_warm_frac_max=None,
):
    """Get a table of bright, well-tracked 8x8 guide stars for making a PSF library.

    Selects guide stars from the mica guide stats database with:

    - Kalman start between ``start`` and ``stop`` (default: last two years)
    - 8x8 images, mean magnitude < ``mag_max``
    - Observation duration (Kalman start to NPNT stop) > ``dur_min`` (sec)
    - f_track > 0.99 and dy_std, dz_std < 0.2 arcsec
    - Mean CCD temperature < ``t_ccd_max`` (degC), unless None
    - Commanded dither enabled with amplitude >= ``dither_min`` (arcsec) in both pitch
      and yaw at Kalman start, unless None
    - ER observations only (obsid > 38000) if ``er_only`` is True
    - n100_warm_frac < ``n100_warm_frac_max``, unless None

    The selection used for the original 2017 library (``aca_psf_lib.dat``) is given
    by ``ORIG_LIB_SELECTION``.

    Parameters
    ----------
    start : CxoTimeLike, optional
        Start time (default: two years before ``stop``).
    stop : CxoTimeLike, optional
        Stop time (default: now).
    t_ccd_max : float or None, optional
        Maximum mean CCD temperature (degC), or None for no cut.
    mag_max : float, optional
        Maximum mean ACA magnitude.
    dither_min : float or None, optional
        Minimum commanded dither amplitude (arcsec), or None for no cut.
    dur_min : float, optional
        Minimum observation duration (sec).
    er_only : bool, optional
        If True, select only ER observations (obsid > 38000).
    n100_warm_frac_max : float or None, optional
        Maximum n100_warm_frac, or None for no cut.

    Returns
    -------
    astropy.table.Table
        Guide stats rows for the selected stars, with an added ``dur`` column.
    """
    stop = CxoTime(stop)
    start = stop - 2 * 365 * u.day if start is None else CxoTime(start)
    gs = Table(guide_stats.get_stats())
    gs["dur"] = gs["npnt_tstop"].astype(float) - gs["kalman_tstart"]
    ok = (
        (gs["kalman_tstart"] >= start.secs)
        & (gs["kalman_tstart"] < stop.secs)
        & (gs["dur"] > dur_min)
        & (gs["sz"] == "8x8")
        & (gs["aoacmag_mean"] < mag_max)
        & (gs["f_track"] > 0.99)
        & (gs["dy_std"] < 0.2)
        & (gs["dz_std"] < 0.2)
    )
    if t_ccd_max is not None:
        ok &= gs["tccd_mean"] < t_ccd_max
    if er_only:
        ok &= gs["obsid"] > 38000
    if n100_warm_frac_max is not None:
        ok &= gs["n100_warm_frac"] < n100_warm_frac_max
    gs = gs[ok]

    if dither_min is not None and len(gs) > 0:
        # Commanded dither state at Kalman start (+300 s to be past any transition).
        # Commanded amplitudes are e.g. 15.998 for 16 arcsec, so allow 0.1 arcsec slop.
        dith = states.get_states(
            start, stop, state_keys=["dither", "dither_ampl_pitch", "dither_ampl_yaw"]
        )
        idx = np.searchsorted(dith["tstart"], gs["kalman_tstart"] + 300, side="right") - 1
        dith = dith[idx]
        ok = (
            (dith["dither"] == "ENAB")
            & (dith["dither_ampl_pitch"] > dither_min - 0.1)
            & (dith["dither_ampl_yaw"] > dither_min - 0.1)
        )
        gs = gs[ok]

    return gs


# Star selection for the original (2017) library aca_psf_lib.dat, which covers
# 2003-2011 ER observations. That library was made without dark subtraction.
ORIG_LIB_SELECTION = {
    "start": "1999:204",
    "t_ccd_max": None,
    "mag_max": 6.5,
    "dither_min": None,
    "dur_min": 26000,
    "er_only": True,
    "n100_warm_frac_max": 0.10,
}


def combine_obs_psfs(psfs):
    """Combine PSF libraries from multiple stars into one library.

    Each bin of the output is the mean over the stars that have that bin, normalized
    to a sum of 1.

    Parameters
    ----------
    psfs : list of dict
        PSF images for each star keyed by (row_bin, col_bin), as returned by
        ``obs_slot_psf``.

    Returns
    -------
    dict
        Combined 8x8 PSF image for each bin, keyed by (row_bin, col_bin).
    """
    # Get the mean of the means on these PSF images (do these need to be sigma clipped too?)
    # Each star may be missing some bins, so average over the stars that have each bin.
    psf = {}
    locs = sorted(set().union(*psfs))
    for loc in locs:
        new_img = np.mean(np.array([p[loc] for p in psfs if loc in p]), axis=0)
        # And I think since this was the pixel stack mean, we need to renormalize
        psf[loc] = new_img / np.sum(new_img)
    return psf


def make_library(guide_stars, remote_copy=True, dark_subtract=True):
    """Make a PSF library from a table of guide stars.

    Makes the PSF images for each star with ``obs_slot_psf`` and combines them with
    ``combine_obs_psfs``. Stars that raise ``ValueError`` or fill no bins are skipped.
    Progress, including skipped stars and bins, is printed.

    Parameters
    ----------
    guide_stars : astropy.table.Table
        Guide stars with ``obsid`` and ``slot`` columns, e.g. from ``get_obs_slots``.
    remote_copy : bool, optional
        If True (default), first copy all missing mica ACA L0 files from HEAD in a
        single rsync.
    dark_subtract : bool, optional
        If True (default), subtract the dark current from each image.

    Returns
    -------
    master_psf : dict
        Combined 8x8 PSF image for each bin, keyed by (row_bin, col_bin).
    distributions : list of numpy.ndarray
        Histogram of image centroids on the bin grid for each star used.
    row_centroids : list of list of float
        Row centroids of the images used, for each star.
    col_centroids : list of list of float
        Column centroids of the images used, for each star.

    Raises
    ------
    ValueError
        If none of the stars could be used.
    """
    if remote_copy:
        # Copy all missing ACA L0 files up front in a single rsync (one ssh connection)
        missing = []
        for obs in guide_stars:
            dwell = events.dwells.filter(obsid=obs['obsid'])[0]
            missing.extend(
                get_missing_aca_l0_files(dwell.start, dwell.stop, obs['slot'], imgsize=[8])
            )
        rsync_aca_l0_files(sorted(set(missing)))

    multi_obs_psfs = []
    distributions = []
    row_centroids = []
    col_centroids = []
    for obs in guide_stars:
        try:
            slot_psf, distribution, rs, cs = obs_slot_psf(
                obs['obsid'], obs['slot'], remote_copy=False,
                dark_subtract=dark_subtract,
            )
        except ValueError as err:
            print("Not using {} {}: {}".format(obs['obsid'], obs['slot'], err))
            continue
        if len(slot_psf) == 0:
            print("Not using {} {}: no bins filled".format(obs['obsid'], obs['slot']))
            continue
        n_skip = NBINS**2 - len(slot_psf)
        if n_skip > 0:
            print("{} {}: skipped {} under-filled bins".format(
                obs['obsid'], obs['slot'], n_skip))
        multi_obs_psfs.append(slot_psf)
        distributions.append(distribution)
        row_centroids.append(rs)
        col_centroids.append(cs)

    if len(multi_obs_psfs) == 0:
        raise ValueError("No usable star/slots")
    master_psf = combine_obs_psfs(multi_obs_psfs)
    n_stars = {loc: sum(loc in p for p in multi_obs_psfs) for loc in master_psf}
    print("Stars per bin: min {} max {}; bins filled {} of {}".format(
        min(n_stars.values()), max(n_stars.values()), len(master_psf), NBINS**2))
    return master_psf, distributions, row_centroids, col_centroids


def make_super_psf(psf):
    """Interleave the grid of 8x8 PSF images into one super-resolved PSF image.

    Bin (rb, cb) holds images of a star centred at
    ``LOW + (rb + 0.5) / NBINS, LOW + (cb + 0.5) / NBINS`` (pixel centres at integer
    coordinates). Pixel (i, j) in that image therefore samples the pixel-integrated
    (effective) PSF at offset ``i - LOW - (rb + 0.5) / NBINS`` in row (likewise col).
    Each image pixel and bin maps to a unique sample in a (8 * NBINS)^2 grid at a
    spacing of 1 / NBINS pixel.

    The result is the effective PSF (optical PSF convolved with the pixel response),
    which is what the ACA pixels actually sample; it is not deconvolved.

    Parameters
    ----------
    psf : dict
        8x8 PSF images keyed by (row_bin, col_bin), as returned by ``make_library``.
        Only bins 0 to NBINS - 1 are used; padding bins are ignored.

    Returns
    -------
    img : numpy.ndarray
        The (8 * NBINS) x (8 * NBINS) effective PSF, normalized so each 8x8 subsample
        sums to ~1 (i.e. ``img.sum() ~ NBINS**2``). NaN where a bin is missing.
    offsets : numpy.ndarray
        Row / col offsets (pixels) from the star centre for the image axes.
    """
    n = 8 * NBINS
    img = np.full((n, n), np.nan)
    pix = np.arange(8)
    for rb in range(NBINS):
        for cb in range(NBINS):
            if (rb, cb) not in psf:
                continue
            rows = pix * NBINS + (NBINS - 1 - rb)
            cols = pix * NBINS + (NBINS - 1 - cb)
            img[np.ix_(rows, cols)] = psf[rb, cb]
    offsets = -LOW - (NBINS - 0.5) / NBINS + np.arange(n) / NBINS
    return img, offsets


def psf_stats(img, offsets, rmax=2.5):
    """Get size and shape statistics of a super-resolved PSF from ``make_super_psf``.

    Second moments are computed within radius ``rmax`` (pixels) of the PSF center.
    The angle of the major axis is measured from +row toward +col in degrees (0-180).
    Encircled energy is relative to the total within the 8x8 window.

    Parameters
    ----------
    img : numpy.ndarray
        Super-resolved PSF image.
    offsets : numpy.ndarray
        Row / col offsets (pixels) of the image axes.
    rmax : float, optional
        Maximum radius (pixels) for the second moments (default 2.5).

    Returns
    -------
    dict
        Statistics with keys ``sigma_major`` and ``sigma_minor`` (pixels), ``angle``
        (deg), ``peak``, and ``ee50`` and ``ee80`` (50% and 80% encircled energy radii
        in pixels).
    """
    rr, cc = np.meshgrid(offsets, offsets, indexing="ij")
    radius = np.hypot(rr, cc)
    img = np.nan_to_num(img)
    w = np.where(radius <= rmax, img, 0)
    norm = w.sum()
    r0 = (w * rr).sum() / norm
    c0 = (w * cc).sum() / norm
    m_rr = (w * (rr - r0) ** 2).sum() / norm
    m_cc = (w * (cc - c0) ** 2).sum() / norm
    m_rc = (w * (rr - r0) * (cc - c0)).sum() / norm
    evals, evecs = np.linalg.eigh([[m_rr, m_rc], [m_rc, m_cc]])
    ee_radii = np.linspace(0, 3.9, 80)
    ee = np.array([img[radius <= r].sum() for r in ee_radii]) / img.sum()
    return {
        "sigma_major": np.sqrt(evals[1]),
        "sigma_minor": np.sqrt(evals[0]),
        "angle": np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1])) % 180,
        "peak": img.max(),
        "ee50": np.interp(0.5, ee, ee_radii),
        "ee80": np.interp(0.8, ee, ee_radii),
    }


def make_psf_table(psf):
    """Convert a PSF library to a table in the library file format.

    Parameters
    ----------
    psf : dict
        8x8 PSF images keyed by (row_bin, col_bin).

    Returns
    -------
    astropy.table.Table
        One row per bin with columns ``row_bin_idx``, ``col_bin_idx``, the bin edges in
        pixels relative to the pixel center (``row_bin_left_edge`` etc.), and the 64
        pixel values labeled by ``EIGHT_LABELS``.
    """
    rows = []
    for loc in sorted(psf):
        row = {'row_bin_idx': loc[0],
               'col_bin_idx': loc[1],
               'row_bin_left_edge': -0.5 + (loc[0] / NBINS),
               'row_bin_right_edge': -0.5 + (loc[0] / NBINS) + (1 / NBINS),
               'col_bin_left_edge': -0.5 + (loc[1] / NBINS),
               'col_bin_right_edge': -0.5 + (loc[1] / NBINS) + (1 / NBINS)}
        for pix_label in EIGHT_LABELS.flatten():
            row[pix_label] = psf[loc][EIGHT_LABELS == pix_label][0]
        rows.append(row)
    cols = ['row_bin_idx', 'col_bin_idx',
            'row_bin_left_edge', 'row_bin_right_edge',
            'col_bin_left_edge', 'col_bin_right_edge']
    # Put these in the iteration order
    cols.extend(EIGHT_LABELS.flatten().tolist())
    table = Table(rows)[cols]
    for col in ['row_bin_left_edge', 'row_bin_right_edge',
                'col_bin_left_edge', 'col_bin_right_edge']:
        table[col].format = "3.1f"
    for col in EIGHT_LABELS.flatten().tolist():
        table[col].format = "8.6f"
    return table


def table_to_psf(t):
    """Convert a table in the library file format to a PSF library.

    This is the inverse of ``make_psf_table``.

    Parameters
    ----------
    t : astropy.table.Table
        Library table, e.g. read from a library ``.dat`` file.

    Returns
    -------
    dict
        8x8 PSF images keyed by (row_bin_idx, col_bin_idx).
    """
    psf = {}
    for row in t:
        img = np.zeros((8, 8))
        for pix_label in EIGHT_LABELS.flatten():
            img[EIGHT_LABELS == pix_label] = row[pix_label]
        psf[(row['row_bin_idx'], row['col_bin_idx'])] = img
    return psf


def pad_psf_library(psfs):
    """Pad the PSF library in place by an extra bin around the edge.

    This uses the corresponding "translated" PSF from 1.0 pixels over. To generate
    the PSF at r, c = -0.05, 0.5, use the one from 0.95, 0.5 and then shift the PSF
    image pixels by 1 pixel in row. Bins already in the library are not changed.

    Parameters
    ----------
    psfs : dict
        8x8 PSF images keyed by (row_bin, col_bin) for bins 0 to NBINS - 1. Bins -1
        and NBINS are added.

    Raises
    ------
    ValueError
        If any measured bins are missing. The library is left unchanged.
    """
    missing = [
        (row, col)
        for row in range(NBINS)
        for col in range(NBINS)
        if (row, col) not in psfs
    ]
    if missing:
        raise ValueError(f"Cannot pad PSF library with {len(missing)} missing bins: {missing}")

    def get_slices(idx):
        """Get input and output slices to shift an image axis for padding bin ``idx``.

        Parameters
        ----------
        idx : int
            Bin index along one axis, from -1 to NBINS.

        Returns
        -------
        slice_in : slice
            Slice of the input image axis.
        slice_out : slice
            Slice of the output image axis.
        """
        if idx == -1:
            slice_in = slice(1, None)
            slice_out = slice(None, -1)
        elif idx == NBINS:
            slice_in = slice(None, -1)
            slice_out = slice(1, None)
        else:
            slice_in = slice(None, None)
            slice_out = slice(None, None)
        return slice_in, slice_out

    for ii_out in range(-1, NBINS + 1):
        ii_in = np.mod(ii_out, NBINS)
        ii_slice_in, ii_slice_out = get_slices(ii_out)

        for jj_out in range(-1, NBINS + 1):
            if (ii_out, jj_out) in psfs:
                continue

            jj_in = np.mod(jj_out, NBINS)
            jj_slice_in, jj_slice_out = get_slices(jj_out)

            psf = np.zeros(shape=(8, 8), dtype=float)
            psf[ii_slice_out, jj_slice_out] = psfs[ii_in, jj_in][ii_slice_in, jj_slice_in]
            psfs[ii_out, jj_out] = psf


def create_psf_library():
    """Make and write the original (2003-2011) library aca_psf_lib.dat.

    Uses the star selection in ``ORIG_LIB_SELECTION`` with no dark subtraction, and
    writes ``aca_psf_lib.dat`` in the current directory, overwriting any existing file.
    """
    guide_stars = get_obs_slots(**ORIG_LIB_SELECTION)
    psf, distrib, row_cen, col_cen = make_library(guide_stars, dark_subtract=False)
    pad_psf_library(psf)
    table = make_psf_table(psf)
    table.write("aca_psf_lib.dat", format='ascii', overwrite=True)
