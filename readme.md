# Spike Sorting Pipeline

A modular spike sorting pipeline built with [SpikeInterface](https://spikeinterface.readthedocs.io/)
for Open Ephys recordings from Cambridge NeuroTech silicon probes, sorted with Kilosort4.

## Features

- Configuration-driven via `configs/config.yaml`
- Session paths and metadata (probe, depth, conditions, impedance file) looked up from the
  mouse metadata spreadsheet (`Mouse_Bible.xlsx`)
- Bad channels flagged from the Open Ephys impedance XML plus automatic detection, then interpolated
- Two-stage workflow with manual curation in Phy between stages
- Quality metrics (SNR, ISI violations, presence ratio, amplitude cutoff) and
  stimulus-response metrics (responsiveness, TSI, persistence)

## Project structure

```
izzys_project/
├── configs/
│   └── config.yaml            # session to process + preprocessing/postprocessing settings
├── scripts/
│   ├── 01_run_sorting.py      # load, preprocess, sort, temporal QC, export to Phy
│   └── 02_run_analysis.py     # after Phy curation: spatial QC, update cluster_info.tsv
├── spike_pipeline/            # importable package used by the scripts
│   ├── io/                    # config loading, path construction, recording/probe loading
│   ├── processing/            # preprocessing, Kilosort4, postprocessing
│   └── metrics/               # quality metrics, responsiveness, TSI, persistence
├── analysis/                  # downstream analysis and figure scripts
├── research/                  # exploratory / one-off scripts
├── notebooks/                 # QC visualisation
├── environment.yml            # exact conda environment (recommended)
└── requirements.txt
```

Data and outputs are never stored in this repo (see `.gitignore`).

## Quickstart

1. Clone the repo.
2. Create the environment:
   ```bash
   conda env create -f environment.yml
   conda activate spike_pipeline
   ```
   (Alternative: `pip install -r requirements.txt`; versions are less tightly pinned.)
3. Edit `configs/config.yaml`: set `mouse_id`, `day`, `experiment`, `recording`.
   The session must have a row in the metadata spreadsheet.
4. Sort and export to Phy:
   ```bash
   python scripts/01_run_sorting.py
   ```
5. Curate in Phy (in `results_<conditions>/phy_output/`):
   ```bash
   phy template-gui params.py
   ```
   Save with Ctrl+S.
6. Run post-curation analysis:
   ```bash
   python scripts/02_run_analysis.py
   ```

## Data layout and outputs

- Raw data: `/home/izzy/data/<mouse>/day_<d>/<session>/Record Node 101/experiment<N>/recording<M>/`
  (`/home/izzy/data` is a symlink to `/mnt/multiverse/homes/izzy/data`). Raw files are only read.
- Outputs: `/home/izzy/data/<mouse>/day_<d>/results_<conditions>/`
  (`preprocessed_baked/`, `kilosort4/`, `sorting_analyzer_*/`, `phy_output/`).
- Metadata spreadsheet: `/mnt/multiverse/homes/<user>/data/Mouse_Bible.xlsx`.

## Things to know

- **Cached steps are reused.** If `preprocessed_baked/` or `kilosort4/` already exist, they are
  loaded rather than recomputed, so changes to preprocessing or sorting settings in
  `config.yaml` have no effect until you delete those folders.
- **Curated Phy folders are protected.** `01_run_sorting.py` refuses to overwrite a
  `phy_output/` folder that has been opened in Phy. To re-export, rename the folder first.
- **Bad channels from impedance:** channels above 1 MOhm in `impedances.xml` are interpolated,
  identified by name (e.g. `CH23`). Manual `bad_channel_ids` in `config.yaml` must also be names.

## Requirements

- Python 3.10, SpikeInterface 0.103, Kilosort 4.1.3 (exact versions in `environment.yml`)
- NVIDIA GPU with CUDA for Kilosort4
- Phy for manual curation
- Open Ephys binary-format recordings

## Contributors

Febbo et al.

Bruno lab team
