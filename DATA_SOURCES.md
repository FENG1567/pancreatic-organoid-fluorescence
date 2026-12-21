# Source archives and raw-input stages

Supply external files at the command line. The examples below use an `inputs/` directory, which Git ignores. The documented `outputs/` directories are created as needed. Archive use remains subject to each source's original terms. The repository code consumes inputs without altering them.

| Source | Input for reproduction | Citation and access |
|---|---|---|
| OrganoID gemcitabine series | `Dataset.zip` at OSF. Extract the C1 brightfield, C1_labeled structural labels and C3 PI stacks specified by the package TIFF manifest. Each file is from Z3. Put the required basenames in one directory. | Matthews et al., *OrganoID: A versatile deep learning platform for tracking and analysis of single-organoid dynamics*. [Article DOI](https://doi.org/10.1371/journal.pcbi.1010584) · [OSF xmes4](https://osf.io/xmes4/) · [Required names and CRC32](data/metadata/fixed_union_source_crc.tsv) |
| OrganoID MTS | Original `Publication/Figure3/MTSAssay.csv`, with columns `Dosage, Replicate, Viability`. This is a separate assay export and has no verified image/well crosswalk. | [Figure 3 directory](https://github.com/jono-m/OrganoID/tree/master/Publication/Figure3) · [Original CSV](https://raw.githubusercontent.com/jono-m/OrganoID/master/Publication/Figure3/MTSAssay.csv) |
| DeathPro | Computer Code EV1 ZIP. Locate `DeathPro/plate_layout.csv` and `DeathPro/example_images/` after extraction. The images are channel-0 Hoechst and channel-1 PI projections at 0 and 72 h. A compound-specific solvent mapping is unavailable. | Jabs et al., *Screening drug effects in patient-derived cancer cells links organoid responses to genome alterations*. [Article and Computer Code EV1](https://doi.org/10.15252/msb.20177697) |
| OrganoSeg2 | Extract `BCO149_C02_Fluorescence_4.mat` and `BCO149_C03_Fluorescence_4.mat` from the Figure 6 archive linked in the upstream repository. The arrays are exported display pixels, with one well per condition. | Wells et al., *Fast learning-free organoid quantification and tracking with OrganoSeg2*. [Article DOI](https://doi.org/10.1038/s41598-026-37526-7) · [Figure 6 source and archive links](https://github.com/JanesLab/WellsCJ_OrganoSeg2/tree/main/Figure%206) |
| Reference OME-Zarr | Extract the level-0 array at `001-small/deconv.ome.zarr/labels/lumen/0`. Project all nonzero voxels, including labels 1 (lumen) and 2 (epithelium). | Hess et al., *Reference OME-Zarr for 3D time-lapse light-sheet microscopy with nuclei tracking*. [Zenodo data DOI](https://doi.org/10.5281/zenodo.22078388) |

## OrganoID image reanalysis

```bash
python code/frame_readouts.py --raw inputs/organoidid/gem --out outputs/primary
python code/full_pixel_sensitivity.py --raw inputs/organoidid/gem --manifest data/metadata/fixed_union_source_crc.tsv --trajectory data/derived/image_19frame_readouts.tsv --output outputs/primary/sensitivity
python code/fixed_union_analysis.py --raw inputs/organoidid/gem --manifest data/metadata/fixed_union_source_crc.tsv --fields data/derived/field_endpoints.tsv --legacy-effects data/derived/field_sensitivity.tsv --registration data/derived/brightfield_translation_qc.tsv --out outputs/primary/fixed-union
```

The frame analysis produces the field trajectories and per-object readouts from source stacks. The fixed-union and full-pixel modules use the archived field or frame tables to identify the analysis set and compare methods. The TIFF manifest provides source filenames, byte sizes and CRC32 values, and the two sensitivity modules check their inputs against it. XY positions 007–012 and 019–054 contribute six fields per condition. An XY identifier and the historic modulo-based label do not identify an independent treatment replicate.

## External datasets

```bash
python code/deathpro_archived_readouts.py --image-root inputs/DeathPro/example_images --out outputs/deathpro/archived
python code/deathpro_layout_audit.py --layout inputs/DeathPro/plate_layout.csv --field-table data/derived/deathpro_readouts.tsv --out outputs/deathpro/layout
python code/deathpro_external_sensitivity.py --layout inputs/DeathPro/plate_layout.csv --readouts data/derived/deathpro_readouts.tsv --out outputs/deathpro/reference
python code/deathpro_raw_image_qc.py --image-root inputs/DeathPro/example_images --layout inputs/DeathPro/plate_layout.csv --source-readouts data/derived/deathpro_readouts.tsv --old-summary data/derived/deathpro_external_sensitivity.tsv --out outputs/deathpro/raw-qc
python code/pixel_region_check.py --data-dir inputs/Figure6 --out-dir outputs/organoseg2
python -m pip install -r requirements-raw.txt
python code/omezarr_motion.py --lumen-array inputs/001-small/deconv.ome.zarr/labels/lumen/0 --out outputs/omezarr
```

Use the supplied plate layout for compound and concentration labels when interpreting DeathPro. The archived analysis includes the old positional concentration assignment. The exploratory DeathPro image resegmentation uses a separate segmentation rule, and its output includes the original contrast flags. The OrganoSeg2 comparison describes current-to-fixed sums with two fixed footprints. The light-sheet dataset supports projected geometry. It has no death reporter. The geometry code projects all nonzero label values along z from the single level-0 array named `lumen`.

## Synthetic inputs

```bash
python code/synthetic_validation.py --out outputs/synthetic
python code/bias_map.py --out outputs/synthetic
```

The six-scenario generator describes a deterministic computational illustration. S1 plots the archived figure-ready table. S6 plots the deterministic disk model summarized in the reference `bias_map.tsv`. Neither exercise models independent biological variability or calibrates an optical system.
