# asispectralinversion
Inverting precipitation spectra (Q and E0) from RGB all-sky imagery

## Portable GNEISS quick start

The repository contains source code and small fixtures only. Camera TIFFs,
starmaps, trajectories, generated GLOW tables, compiled Fortran executables,
and inversion outputs are local data products and are intentionally not stored
in ordinary Git.

The current lab migration keeps shared GLOW reference tables under
`$LAB317_DATA_ROOT/reference/glow/asispectralinversion`, legacy example data
under `$LAB317_DATA_ROOT/raw/asi/asispectralinversion`, and generated products
under `$LAB317_OUTPUT_ROOT/asispectralinversion`. See `data-manifests/` for the
verified checksum catalogs. Select these locations in `config.toml` or with
the existing `ASI_*_ROOT` overrides.

```bash
git clone --recurse-submodules https://github.com/317Lab/asispectralinversion.git
cd asispectralinversion
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[gneiss]"
cp config.example.toml config.toml
```

Edit the paths in `config.toml`, then validate them:

```bash
asispectral-config --check
```

Run a configuration-only check or execute the launch series:

```bash
gneiss-run --dry-run
gneiss-run
```

The notebook uses the same `config.toml`; no absolute user paths or sibling
`asi_mapping` checkout are required. On a cluster, paths can instead be
overridden with `ASI_IMAGE_ROOT`, `ASI_STARMAP_ROOT`, `ASI_GLOW_ROOT`,
`ASI_OUTPUT_ROOT`, and `ASI_TRAJECTORY_ROOT`.

### Red/green GNEISS inversion

Run `python gneiss_rg.py`, or submit `sbatch run_rg_inversion.sh` on Discovery.
The launcher defaults to `$HOME/.conda/envs/gneiss-rg/bin/python`; override
`PYTHON_BIN` to use another environment with the project's `gneiss` dependencies.
For example, locally: `PYTHON_BIN=/Users/anniepflaum/lab317/.venv/bin/python bash run_rg_inversion.sh`.

The script uses `config.toml` beside it (or `ASISPECTRAL_CONFIG`) and the same RG
solver as `gneiss_rg.ipynb`, skipping plots and diagnostic scans. It uses the
current VEE starmaps, the nearest red frame and three nearest green frames across TIFF stacks,
shared background/calibration policies, and the
shared TIFF page-count cache. Blue images and blue starmaps are not required.
`[gneiss].timestamp_workers` controls separate timestamp processes; only the
parent writes HDF5. RG retains independent site inversions and `ownership_count`.

Outputs are named `gneiss_rg_*_fixed_ownership.h5` and store `time_utc` with
microseconds and a `Z` suffix. Compatible completed timestamps are skipped. Outputs from the former single-stack
selectors are automatically recomputed on resume;
old or incompatible processing settings, timestamps, ownership, or coordinates
are rejected. To recompute, choose a fresh `ASI_OUTPUT_ROOT` or explicitly set
`overwrite_output=True` in the script/notebook. Keep their processing functions
in sync; `tests/test_rg_series.py` checks parity and worker/output behavior.

### Three-color GNEISS inversion

Run the RGB notebook to use calibrated blue brightness for Q and red/green for E0:

```bash
gneiss-run --notebook gneiss_rgb.ipynb --executed-notebook outputs/gneiss-rgb-executed.ipynb
```

Or run the equivalent standalone script:

```bash
python gneiss_rgb.py
```

The script reads `config.toml` beside the script (or `ASISPECTRAL_CONFIG`),
writes the same HDF5 inversion products without generating inspection plots. It preserves `overwrite_output=True`, so running it replaces the matching
output file. The script is a snapshot of the notebook processing workflow;
processing changes should be kept in sync.

Blue factors are ARV=100, VEE=40, BVR=10, applied after background subtraction
and division by the exposure from each camera's acquisition log. RGB products
use separate output filenames. See [blue inversion setup](docs/blue-inversion.md)
for starmaps and the verified ARV wavelength-label override.

RGB series timestamps run in separate processes, controlled by
`[gneiss].timestamp_workers` in `config.toml` (default `2`; `1` is sequential).
Sites run sequentially within each worker; HDF5 saving stays in the notebook
process. More workers use more memory. Restart the kernel after updating.

### Shared mapping utilities

Calibration constants, overlap masks, trajectory helpers, and generic az/el
starmap projection now live in the installable `asi_shared` package under
`src/asi_shared`. Both mapping and inversion projects should import this
package rather than copying modules or manipulating `sys.path`.

### Small example-data check

After this branch is pushed, download the checksum-verified tiny fixture with:

```bash
asispectral-download-example
```

This fixture tests configuration and trajectory parsing. Full mission imagery,
starmaps, and GLOW lookup tables must be obtained from the project data archive
and placed at the paths selected in `config.toml`.
See [`docs/data-layout.md`](docs/data-layout.md) for the expected layout and
[`docs/repository-maintenance.md`](docs/repository-maintenance.md) for the
large-data and history policy.

## Installation

1. Clone this repo
```
git clone https://github.com/317Lab/asispectralinversion.git
```

2. Enter the repo root
```
cd asispectralinversion
```

3. Install with pip
```
pip install .
```

### Dependencies

The following dependiences should be installed automatically.  If errors occur, follow the package-specific installation instructions.
- [numpy](https://numpy.org)
- [scipy](https://scipy.org)
- [h5py](https://docs.h5py.org/en/latest/index.html)
- [matplotlib](https://matplotlib.org)
- [pandas](https://pandas.pydata.org)
- [pillow](https://pillow.readthedocs.io/en/stable/)
- [scikit-image](https://scikit-image.org)
- [skyfield](https://rhodesmill.org/skyfield/)
- [apexpy](https://apexpy.readthedocs.io/en/latest/)
- [PyWavelets](https://pywavelets.readthedocs.io/en/latest/index.html)
- [importlib_resources](https://importlib-resources.readthedocs.io/en/latest/index.html)

## Usage

The script `example_runscript.py` preserves the legacy Poker Flat RGB API. Its
large 2023 example images and lookup tables are stored outside Git, so their
locations are supplied explicitly:

```bash
python example_runscript.py \
  --data-dir /path/to/test_data_20230314 \
  --lookup-dir /path/to/legacy_glow_tables \
  --output-dir /path/to/output
```

It demonstrates both a single inversion and a short inversion series. Generate
or obtain the appropriate GLOW lookup tables before running it.

### Single Inversion
A single inversion can be performed by calling the `feed_data` function. Input for this function includes:

- date, as a `datetime.date` object
- list of specific red input png files
- list of specific green input png files
- list of specific blue input png files
- path to directory holding the GLOW lookup tables
- output filename

Because input files are passed into this function explicity, it does not matter where they are stored or what they are named so long as the full file paths are provided.  Additional optional parameters can be specified to customize how the inversion is performed and whether or not plots are generated.

### Multiple Inversions
A series of inversions for all images over the course of an evant can be performed with the `file_data` and `process_grouped_files` functions.  The `file_data` function downloads and organizes input image files.  Input for this function incudes:

- date, as a `datetime.date` object
- start time as a `datetime.time` object
- end time as a `datetime.time` object
- path to directory to save downloaded image files


The `process_grouped_files` function runs through automatically calling `feed_data` to process groups of files in multiple inversions.  Inputs include:

- time stamps of each file group as `datetime.datetime` objects
- list of red input png file groups
- list of green input png file groups
- list of blue input png file groups
- path to directory holding the GLOW lookup tables
- path to directory to save output files

The first four inputs can taken directly from the output of `file_data`.

### Inversions at Other Sites
By default, this code has been designed to work on the Poker Flat Digital All-Sky Camera (PKR DASC).  The inversion method itself is general, but the built in utilities to download and organize images are specific to this site.  To use this package with a different site, you can only use the "Single Inversion" option discussed above.  Furthermore, you will have to specify a site-specific skymap file that maps image pixels to geographic locations using the optional `skymap_file` parameter in `feed_data`.


## Data products obtained using the asispectralinversion library

1. Imagery from ASI (if automatically downloaded)
   
   ![red_imagery](https://github.com/user-attachments/assets/854905a8-28ba-4c9f-aa56-1618f97833d8) ![green_imagery](https://github.com/user-attachments/assets/667b9b68-1fb1-48fd-afdc-31482b0d84b1) ![blue_imagery](https://github.com/user-attachments/assets/b6bff157-d891-4bda-a6fb-d2f8da3a0cb4)

2. 2D Maps of Characteristic Energy
   
   ![E0_geomag](https://github.com/user-attachments/assets/d39c8273-d570-4cc3-9d4d-d5b42c5791cb) ![E0_geod_reg_{time_str}](https://github.com/user-attachments/assets/7e365d08-9e2b-4df2-acde-eca053b8024d)

3. 2D Maps of Energy Flux
   
   ![Q_geomag](https://github.com/user-attachments/assets/6c451c56-4193-4592-a13e-08839d972e3a) ![Q_geod_reg_{time_str}](https://github.com/user-attachments/assets/1cf513ec-6a70-4359-b611-85126ae9b03e)

4. 2D Maps of Pedersen Conductance
   
   ![SigP_geomag](https://github.com/user-attachments/assets/5a0631eb-946b-44bf-b80a-aab9807d1c2a)

5. 2D Maps of Hall Conductance
    
   ![SigH_geomag](https://github.com/user-attachments/assets/a4cbc41c-2361-4ac2-acec-b58d2654ab7f)

6. Output files with mapped information to plug into external libraries (Lompe, GEMINI) in .h5 format


All maps are given in both geodetic and geomagnetic coordinates.


## Using this library to format maps to plug into GEMINI

The gemini_mapping.py script located in asispectralinversion/src/ takes the 2D maps achieved by running asispectralinversion_runscript.py and formats them in a way that the GEMINI model can use to generate model precipitation inputs.


## Obtaining GLOW Lookup Tables

GLOW lookup tables are required to perform the inversion.  These are generated by Fortran routines that are included in this repo.  The [NCAR GLOW](https://github.com/NCAR/GLOW) model is independently maintained, but has been added as a linked submodule so should be automatically included when cloning this repo.

You will need a [fortran compiler](https://fortran-lang.org/compilers/) to build this code.  If you do not already have a fotran compiler on your system, we recommend installing [gfortran](https://fortran-lang.org/learn/os_setup/install_gfortran/).

### Building Executable
Note: Presuming no changes in the look-up table source code, you should only have to do this part ONCE.  After the executables are build and available on your system, you can use all to generate all look-up tables regardless of time and locaiton.

1. Confirm that you have a [fortran compiler](https://fortran-lang.org/compilers/) installed on your system.

2. Initialize the GLOW submodule, then enter the `glow_invert` source code
directory. From the root of this repo, run these commands on separate lines:
```
git submodule update --init --recursive
cd src/glow_invert
```
If you are already in `src/glow_invert`, do not repeat the `cd` command.

3. Run the `makefile` to generate the executables.  This can be done with the `make` command.
```
make tables airglow
```
This generates local executables `glow_invert_tables.exe` and
`glow_invert_airglow.exe`. They are platform-specific build artifacts and are
not tracked by Git.

4. Make sure the shell script `generate_tables.sh` has execution permissions.  This can ususally be done by running
```
chmod +x generate_tables.sh
```

#### Troubleshooting
The GLOW submodule uses the original upstream v0.981 revision
`6cb880d0e112810dbe9a79203f0183f9b07e3473`. An earlier checkout pinned
`ea1672d07b953dd51326f9a8c9b918ad9b2def00`, which is unavailable from NCAR/GLOW
and causes `upload-pack: not our ref`. The submodule reference must be corrected
to the available revision; reinstalling the compiler will not resolve that error.

You may have to edit the makefile for it to work on your particular system.  For instance, by default the makefile specifies gfortran as the compiler with the line:
```
FC = gfortran
```
If you are using a different compiler, it will have to be specified here.  Some of the other flags and options listed in the makefile may also need to be customized for different systems.

If you are running the `make` command multiple times, it may be helpful to run `make clean` in between each build attempt to avoid attempting to build with mismatched compile options.

### Generate Lookup Tables
A new lookup table will need to be generated anytime the input paramters change.

1. Make sure you are in the `glow_invert` source code directory.
```
cd path/to/asispectralinversion/src/glow_invert
```
2. Generate site-specific input files from `config.toml`. When starting in
`src/glow_invert`, specify the config and destination explicitly:

```bash
../../.venv/bin/asispectral-glow-inputs --config ../../config.toml --destination inputs
```

The generated files are written under `src/glow_invert/inputs/` and contain
one row of parameters per site configured in `[glow.sites.*]`, for example
`in.invert.ARV`, `in.invert.VEE`, and `in.invert.BVR`. This step creates input
files, not lookup tables. Each site's table output directory comes from
`[paths].glow_root` plus the site name and ends in `/`, as required by the
Fortran writers. The input files are intentionally ignored by Git.

If using a different Python environment, replace `../../.venv/bin/asispectral-glow-inputs`
with the helper installed in that environment. From the repository root, use
`--config config.toml --destination src/glow_invert/inputs` instead.

3. Modify your copy of `in.invert` to specify the appropriate parameters.  Parameters should be listed in a single row with white space seperating each.

   The following example is for a file for March 19, 2023 (assuming you name the file in.invert.<YYDOY>, in.invert.23078)

   - YYDOY: 23078
   - ut time (seconds): 29760
   - glat (degrees): 65.12
   - glon (degrees): 212.8
   - f10.7a (average solar flux): 159.9
   - f10.7 (solar flux for this particular day): 143.0
   - f10.7p (solar flux for the previous day): 140.0
   - Ap: 10.0
   - output directory: path/to/output/directory/for/lookup/tables

4. Run the shell script `generate_tables.sh` with your customized `in.invert` file as a command line argument to generate all lookup tables required for the ASI inversion code

```./generate_tables.sh path/to/in.invert```

   Depending on your machine, this may take a while. It takes my machine about 20 minutes to generate one set oftables.

5. Check your output directory (specified in in.invert)

   There should be 11 files that are generated and stored in this folder, pluss the subfolder `airglow` with 11 more files contained within:

   - edens3d_23078_29760.bin
   - eta4278_23078_29760.bin
   - eta5577_23078_29760.bin
   - eta6300_23078_29760.bin
   - eta8446_23078_29760.bin
   - hall3d_23078_29760.bin
   - I4278_23078_29760.bin
   - I5577_23078_29760.bin
   - I6300_23078_29760.bin
   - I8446_23078_29760.bin
   - ped3d_23078_29760.bin
   - airglow/edens3d_23078_29760.bin
   - airglow/eta4278_23078_29760.bin
   - airglow/eta5577_23078_29760.bin
   - airglow/eta6300_23078_29760.bin
   - airglow/eta8446_23078_29760.bin
   - airglow/hall3d_23078_29760.bin
   - airglow/I4278_23078_29760.bin
   - airglow/I5577_23078_29760.bin
   - airglow/I6300_23078_29760.bin
   - airglow/I8446_23078_29760.bin
   - airglow/ped3d_23078_29760.bin

### Missing inversion pixels

Open `nan_analysis.ipynb` and set `run_path` to a saved fixed-owner inversion HDF5 file. It maps missing products, summarizes completed frames by site, and distinguishes geometric gaps from owner inversion and conductance failures. Its RGB replay section reproduces a selected timestamp, verifies agreement with saved Q/E0, and separates invalid inputs, blue lookup range failures, and E0 ratio or ambiguity failures. Saved files remain read-only.
