# Pancreatic cancer organoid fluorescence readouts

Replication materials for *Fixed and Dynamic Masks Yield Different Death-Associated Fluorescence Readouts in a Pancreatic Cancer Organoid Drug Screen* by Shuo Feng, Chao Shi, Tianming Liu, Haoran Ding, Fenghe Hang, Zhenghao Huang and Liwei Liu. Release 1.1.0 corresponds to the December 21, 2026 manuscript and supplementary document.

The study compares fluorescence measurements from current and fixed baseline regions in the same imaging field. The primary estimates use fields as resampling units. The public source records do not establish independently treated wells or independent experimental runs.

## Reproduce the result tables and figures

Use Python 3.12.3 or another Python 3.12 patch release. From the repository directory:

```bash
python -m venv .venv
# Linux or macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python reproduce.py --verify-only
python reproduce.py
```

The last command checks the package manifest and recalculates eight numerical tables, including field endpoints, contour intervals, paired contrasts, common signed thresholds, shared-background intervals, historical-rule stability and synthetic summaries. It compares these results with the deposited values and renders F1–F4, F6, S1–S4, S6–S8 and S10–S11 from their deposited inputs. The S1 numerical check uses signed bias in the original units because relative bias is unstable near zero reference change. Results are written to `outputs/`. The `--out` option changes that directory.

To render all six main figures and all eleven supplementary figures, supply the original OrganoID MTS CSV and extracted TIFFs. The data sources and exact file layout are described in [DATA_SOURCES.md](DATA_SOURCES.md).

```bash
python reproduce.py --mts-source inputs/MTSAssay.csv --osf-tiffs inputs/organoidid/gem
```

The MTS input enables F5 and S5 and checks the MTS observed-ratio and DeathPro bilateral-threshold tables. The extracted TIFFs enable S9. Each option can be supplied on its own. To use the submission typography, supply a locally licensed Arial Bold file with `--arial-bold PATH`. The runner looks for installed Arial Bold and falls back to DejaVu Sans Bold if needed. Numerical comparisons use the tolerance in `reproduce.py`. PDF bytes can vary with fonts, rendering libraries and metadata.

Tables 1 and 2 are provided in the current manuscript format. Table 1 uses the paired estimates and contour sensitivity results. Table 2 summarizes the external datasets and the scope of each comparison. [Figure source map](data/metadata/figure_source_map.tsv) lists each panel, its inputs, and renderer. [Submission exhibit fingerprints](data/metadata/submission_exhibits.sha256) identify the two English DOCX files and the 17 reference PDFs from the submission. Those files are held with the manuscript. The published-source inputs for independent raw-data stages are listed in [DATA_SOURCES.md](DATA_SOURCES.md).

## Repository contents

| Path | Content |
|---|---|
| `code/`, `reproduce.py` | Study analysis, quality checks, figure renderers and a reproducibility entry point |
| `data/derived/` | Analysis-ready field, well and other derived summaries, including reference estimates for numeric comparison |
| `data/reference/` | T1 and T2 as formatted for the manuscript |
| `data/metadata/` | Figure sources, table schema index, submission exhibit fingerprints and upstream TIFF member checksums |
| `DATA_SOURCES.md` | Third-party input locations, processing commands and interpretation boundaries |
| `MANIFEST.sha256`, `CITATION.cff` | File integrity and citation metadata |

Field IDs (`xy`), time indices and external well identifiers are source acquisition identifiers. See [data/metadata/table_index.tsv](data/metadata/table_index.tsv) for dimensions and columns. `dose` or `dose_nm` denotes concentration in nM. `t` denotes a frame index and `hour` denotes elapsed hours. Main-series integrals are reported in scaled PI units (raw sum divided by 1,000). Their AUCs are time-integrated in scaled PI intensity-hours. DeathPro uses its own integrated PI scale. OME-Zarr areas count projected pixels and IoU is dimensionless. Empty cells indicate missing or inapplicable values according to the method, including undefined relative bias at zero reference change. 

## Licensing and citation

Author-written code is provided under the [MIT License](LICENSE). Author-generated derived material in `data/derived/` and `data/reference/` is provided under [CC BY 4.0](data/LICENSE). Source identifiers and other third-party content retain their upstream rights. See [DATA_SOURCES.md](DATA_SOURCES.md) for attribution and original archives. The citation file describes this software package. Cite the source studies when using their material.
