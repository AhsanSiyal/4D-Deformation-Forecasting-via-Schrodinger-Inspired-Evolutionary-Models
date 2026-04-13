# 4D Deformation Forecasting via Schrödinger-Inspired Evolutionary Models

This repository contains a PyTorch implementation of the paper:
**"4D Deformation Forecasting via Schrödinger-Inspired Evolutionary Models"**.

The code models deformation forecasting by learning:
- **Amplitude** `A`
- **Phase** `phi`
- **Potential** `V`

These fields define a complex latent wavefunction `psi = A * exp(i*phi)`, which is evolved with an unrolled Schrödinger-inspired predictor-corrector (Crank-Nicolson style) stepper to predict the next frame/volume.

The implementation focuses on the synthetic forecasting experiments described in the paper (3D volumetric setting, plus 2D generalization).

## Repository Files

- `deformation_forecasting_script.py`  
  Main **3D training + evaluation** pipeline on synthetic volumetric sequences.
- `deformation_forecasting_script2D.py`  
  Main **2D training + evaluation** pipeline on synthetic image sequences.
- `result_plots.py`  
  Extra analysis/visualization script (model loading, qualitative plots, drift analysis, rendering, boxplots, spectral plots).

## Environment Setup

### 1) Create and activate a virtual environment

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Linux/macOS
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

> Note: `torch` installation may vary depending on your CUDA version.  
> If needed, install PyTorch using the official selector: [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

## How to Run

Run commands from the repository root:

### A) 3D experiment (train + test + plots)
```bash
python deformation_forecasting_script.py
```

Default behavior:
- Generates synthetic 3D sequences (5 input timesteps -> predict timestep 6)
- Trains `DeepSchrodingerNet3D` for `200` epochs
- Saves model and metrics
- Produces qualitative plots and error histogram
- Uses `dt=0.01` and `unroll_steps=50` in the main 3D setup

Outputs are saved to:
- `output_ep200_dt_0.01/`

### B) 2D experiment (train + test + plots)
```bash
python deformation_forecasting_script2D.py
```

Default behavior:
- Generates synthetic 2D sequences (5 input frames -> predict frame 6)
- Trains `DeepSchrodingerNet2D` for `200` epochs
- Saves model and metrics
- Produces visual comparison and error histogram
- Uses `dt=0.01` and `unroll_steps=50` in the main 2D setup

Outputs are saved to:
- `output_2d_new50_001/`

### C) Additional analysis / figures
```bash
python result_plots.py
```

`result_plots.py` includes multiple analysis sections (evaluation visuals, 3D rendering, drift plots, CSV-driven charts).  
Before running, verify any hard-coded input paths (for example model checkpoints or CSV files) inside the script.

## Important Notes

- Training is compute-intensive (especially 3D). A CUDA GPU is recommended.
- The scripts currently use in-file constants for settings (epochs, dataset size, output folders, unroll steps, dt).  
  Edit those variables directly in the scripts to reproduce different paper ablations.
- No external dataset is required for baseline runs; synthetic data is generated on the fly.

## Expected Generated Artifacts

Depending on script:
- Trained model checkpoint (`.pt`)
- Test metrics CSV (`SSIM`, `PSNR`, `MSE`)
- Forecast-vs-ground-truth visualization figures
- Forecast error histograms
- Additional analysis plots (from `result_plots.py`)

## Citation

If you use this code, please cite the corresponding paper manuscript:
**Schrödinger-Inspired Time-Evolution for 4D Deformation Forecasting**.

Paper link: [https://arxiv.org/abs/2602.00661](https://arxiv.org/abs/2602.00661)

```bibtex
@misc{siyal2026schrodingerinspiredtimeevolution4ddeformation,
  title={Schr\"odinger-Inspired Time-Evolution for 4D Deformation Forecasting},
  author={Ahsan Raza Siyal and Markus Haltmeier and Ruth Steiger and Elke Ruth Gizewski and Astrid Ellen Grams},
  year={2026},
  eprint={2602.00661},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2602.00661}
}
```
