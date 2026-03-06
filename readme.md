# Spike Sorting Pipeline

This is a modular spike sorting pipeline built with [SpikeInterface](https://spikeinterface.readthedocs.io/), designed for analyzing electrophysiological recordings using Kilosort4 and Open Ephys data. The pipeline is configurable, reproducible, and team-friendly.

## 🔧 Features

- Configuration-driven via `config.yaml`
- Supports metadata-driven path generation via Excel
- Integrates with `probeinterface`
- Includes preprocessing, sorting, and postprocessing steps
- Jupyter Notebook for visualization and QC

## 🗂️ Project Structure

my_spike_pipeline/
├── main.py
├── config.yaml
├── requirements.txt
├── .gitignore
├── README.md
├── spike_pipeline/
│ ├── init.py
│ ├── io_utils.py
│ ├── preprocess.py
│ ├── run_sorting.py
│ ├── postprocess.py
│ ├── filepaths.py
├── notebooks/
│ └── qc_visualization.ipynb


## 🚀 Quickstart

1. Clone the repo
2. **Environment Setup**:
   - **Option A (Recommended):** Recreate the exact `spike_pipeline` conda environment:
     ```bash
     conda env create -f environment.yml
     conda activate spike_pipeline
     ```
   - **Option B (Pip):** Install via requirements.txt:
     ```bash
     pip install -r requirements.txt
     ```

4. Update config.yaml with your session metadata.
5. Run the pipeline:

```bash
python main.py
```


## ⚙️ Configuration

All experiment-specific settings (e.g. mouse ID, probe path) live in config.yaml.

## 📋 Requirements

Python 3.8+

Docker (for containerized Kilosort4)

SpikeInterface ≥ 0.99

Open Ephys recordings

## 🙋 Contributors

Febbo et al.

Bruno lab team



