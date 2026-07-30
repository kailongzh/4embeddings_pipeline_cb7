# DES melting point pipeline (physics-informed)

This project trains a physics-informed Siamese network to predict DES melting temperature.

## Quick start

```bash
cd des_melt_pipeline
pip install -r requirements.txt
python main_train.py --config config.yaml
```

Outputs (per split method, per run) are written to `runs/`.

## Key scripts

- `main_train.py` : runs 10 splits for `random_row` and `strict_pair`, prints MAE (train/test) per run + averages, saves checkpoints.
- `predict.py` : load a trained checkpoint and run inference on an external CSV (same columns) and optionally export predictions.
- `interpret.py` : plots loss curves, predicted vs actual, residuals, and (for fixed-feature embedders) permutation importance.

## Notes

- The physics module (`models/physics_core.py`) is copied **verbatim** from the provided `ml.py` (no edits).
- GPU is supported (set `device: cuda` in config).
