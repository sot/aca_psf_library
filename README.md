# ACA PSF library

Tools and notebooks to make the ACA PSF library from flight data. The library is a set
of 8x8 pixel images of the integrated (pixelated) ACA point spread function on a 10x10
grid of sub-pixel centroid positions covering the central pixel, padded by one bin on
each side to allow interpolation (144 images in all).

The library data files made here are used by `chandra_aca.aca_image.AcaPsfLibrary`:

| chandra_aca version | File                   | Data                     |
| ------------------- | ---------------------- | ------------------------ |
| `"2026"` (default)  | `aca_psf_lib_2026.dat` | 2025-2026 flight data    |
| `"2011"`            | `aca_psf_lib_2011.dat` | 2003-2011 ER flight data |

Before 2026, chandra_aca shipped only the original library, `aca_psf_lib.dat`, which is
now `aca_psf_lib_2011.dat` there.

The 2026 library was needed because the ACA PSF has broadened since early in the
mission. The peak pixel fraction dropped from 0.135 to 0.120 and the 50% encircled
energy radius grew from 1.22 to 1.35 pixels, mostly by elongation along a fixed axis.
Over the same period the ACA housing temperature rose from about 16 C to about 30 C
during the observations used.

## Files

### Library data files

All have the same format, an ASCII table with one row per sub-pixel bin:

- `row_bin_idx`, `col_bin_idx`: bin index, -1 to 10 (0 to 9 are the measured bins,
  -1 and 10 are padding).
- `row_bin_left_edge`, `row_bin_right_edge`, `col_bin_left_edge`,
  `col_bin_right_edge`: bin edges in pixels relative to the pixel center.
- `A1` ... `P4`: the 64 pixel values of the 8x8 PSF image, using the standard ACA 8x8
  pixel labels (see `EIGHT_LABELS` in `aca_psf_library.py`). Each image is normalized to
  a sum of 1.

| File                   | Description                                                                                                                                   |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `aca_psf_lib.dat`      | Original library made in 2017 from 28 ER guide stars (2003-2011), with no dark current subtraction.                                          |
| `aca_psf_lib_2011.dat` | The original library regenerated with the current code by `aca_psf_lib_2011.ipynb`. Matches `aca_psf_lib.dat` to the 6-digit file precision. |
| `aca_psf_lib_2026.dat` | Library from 27 guide star observations between 2024:326 and 2026:326, with dark current subtraction. Made by `aca_psf_lib_2026.ipynb`.      |

### Code

`aca_psf_library.py` contains the functions used by the notebooks. The main ones are:

- `get_obs_slots()`: select bright, well-tracked 8x8 guide stars from the mica guide
  star statistics database. Keyword arguments control each cut (time range, CCD
  temperature, magnitude, dither, duration, and others). The defaults select the last
  two years of data. `ORIG_LIB_SELECTION` holds the arguments that reproduce the
  original 2017 selection.
- `make_library()`: make the 10x10 PSF library from a table of guide stars. For each
  star it reads the ACA L0 8x8 images and optionally subtracts the dark current. It
  then bins the images by first moment centroid and averages them into a mean PSF
  image per bin. Finally it averages the stars for each bin, skipping bins where a star
  has too few images.
- `pad_psf_library()`, `make_psf_table()`: pad the library and convert it to the table
  that is written to a `.dat` file. `table_to_psf()` does the reverse.
- `get_dark_current_imgs()`: get the dark current in DN for ACA L0 images. It uses the
  dark calibration nearest the observation, scaled to the CCD temperature at the time
  of each image.
- `sync_aca_l0_files()`, `rsync_aca_l0_files()`: copy missing mica ACA L0 files from
  HEAD. `make_library()` does this automatically, in a single rsync for all stars.
- `make_super_psf()`: interleave the 10x10 grid of 8x8 images into one 80x80
  super-resolved image of the effective (pixel-integrated) PSF at 0.1 pixel sampling.
- `psf_stats()`: size and shape statistics of a super-resolved PSF (second moment
  major and minor axes, orientation, peak, encircled energy radii).

To read a library file and interpolate PSF images, use `chandra_aca.aca_image.AcaPsfLibrary`,
for example `AcaPsfLibrary(filename="aca_psf_lib_2026.dat")`.

### Notebooks

| Notebook                        | Description                                                                                                                                                                                                                     |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `aca_psf_lib_2026.ipynb`        | Makes `aca_psf_lib_2026.dat`. Includes checks of the PSF centroids and of the centroid sampling, and a super-resolved comparison with the original library.                                                                      |
| `aca_psf_lib_2011.ipynb`        | Regression check. Regenerates the original library as `aca_psf_lib_2011.dat` with the current code and validates it against `aca_psf_lib.dat`.                                                                                   |
| `aca_psf_field_2004.ipynb`      | Variation of the PSF across the CCD, using 146 stars from 2004-2006 split into a 3x3 grid of CCD positions. Size is uniform across the CCD. Shape is a constant elongation plus a smaller radially oriented term that grows off-axis. |
| `aca_psf_lib_review_full.ipynb` | The original 2017 notebook used to develop and review the first library, kept for reference.                                                                                                                                    |

## Running the notebooks

The notebooks need the Ska3 environment with local copies of these data:

- The mica ACA L0 archive index (`$SKA/data/mica/archive/aca0/archfiles.db3`) and mica
  guide star statistics.
- Mica dark calibrations (`$SKA/data/mica/archive/aca_dark`).
- cheta (CCD and ACA housing temperatures) and kadi (dwells and commanded dither
  states).

ACA L0 image files that are not on local disk are copied from
`kady:/proj/sot/ska/data/mica/archive/aca0/` with rsync. This needs passwordless ssh to
`kady`, and VPN when offsite. After the first run all files are local and no network
access is needed.

`aca_psf_lib_2026.ipynb` selects stars from a fixed date range, so re-running it
reproduces `aca_psf_lib_2026.dat`. It uses the dark calibration nearest each
observation, so the result could only change if a dark calibration were added that is
closer to one of the observations than those available now. The last observation is on
2026:305, and the 2026:302 calibration is already in the archive.
