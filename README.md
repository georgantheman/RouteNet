# RouteNet

RouteNet classifies NFL pass routes from player tracking data. The project
compares four models, trained separately for wideout and backfield alignments:

| Model | Input |
| --- | --- |
| Feedforward network (FFN) | Flattened tracking sequence |
| Bidirectional LSTM | Ordered tracking sequence |
| Image CNN | Binary 64 × 64 image of the observed x/y route |
| CNN + LSTM | Tracking sequence processed by temporal convolution and an LSTM |

Sequence inputs contain position, acceleration, speed, and sine/cosine encodings
of orientation and movement direction. Each observation starts at the snap and
ends at the throw or the frame cap: **46 frames for wideouts, 40 for backfield
receivers**. Padded frames are masked, and preprocessing is fitted on training
frames only. Games stay in one train/development/test partition.

A follow-up experiment compares these separate models with one pooled FFN and
one pooled LSTM, both using a 46-frame cap. This comparison is exploratory because
the backfield window, FFN settings, and total model capacity also differ.

## Setup

Use Python 3.10 and run commands from the repository root:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place `week1.csv` through `week17.csv` in `data/raw/`. Required columns are listed
in `src/data_preprocessing.py`. Raw data, trained weights, NumPy artifacts, and
local logs are excluded from Git. Only selected settings, split manifests,
primary test predictions, tuning scores, final summary tables, and error-analysis
evidence are included. Detailed trial reports, histories, and other generated
outputs stay local.

## Training

These commands reuse the selected hyperparameters and tuning game assignments.
Run them sequentially, using fresh output directories:

```sh
python -m src.ablations --group backfield \
  --model-config results/ablations/quick_tuning_20261203/backfield/best_configs.json \
  --output-dir results/ablations/backfield_rerun

python -m src.ablations --group wideout \
  --model-config results/ablations/quick_tuning_20261203/wideout/best_configs.json \
  --output-dir results/ablations/wideout_rerun
```

Each command trains all four architectures with seeds 42, 43, and 44. Defaults
are batch size 32 and up to 35 epochs, with early stopping on development loss
(patience five) and restoration of the best weights.

To repeat the quick hyperparameter search:

```sh
python -m src.quick_tuning --data-dir data/raw \
  --output-dir results/ablations/new_tuning_run
```

The search uses weeks 1–3, capped training/development samples, four candidates
per architecture, and up to ten epochs per trial. Test samples are reserved.
See `notebooks/Ablation_experiments.ipynb` for the experiment guide or
`python -m src.ablations --help` for training options.

## Results and analysis

Completed experiments are under `results/ablations/`:

| Folder | Contents |
| --- | --- |
| `backfield_tuned/`, `wideout_tuned/` | Separate-model results across three seeds |
| `quick_tuning_20261203/` | Tuning results and selected configurations |
| `pooled_46_seed42_20261208/` | Pooled-model results and comparisons |
| `final_error_analysis_20261207/` | Error patterns, subgroup summaries, and figures |

The separate-model folders include `results.csv`, `summary.csv`, split manifests,
and per-run test predictions. Training also saves histories, classification reports,
confusion matrices, and weights locally. Seed standard deviations describe
training variation on the same held-out games.

To rebuild the error analysis from raw data and saved predictions:

```sh
python -m src.analyze_final_errors --repo . \
  --output-dir results/ablations/error_analysis_rerun
```

To regenerate comparisons for the completed pooled experiment:

```sh
python -m src.compare_pooled_experiment --repo . \
  --output-dir results/ablations/pooled_46_seed42_20261208
```

Core preprocessing is in `src/data_preprocessing.py`, `sequences.py`, `scale.py`,
and `split.py`. Model training is in `ablations.py`, `quick_tuning.py`, and
`pooled_experiment.py`. Import `src.ablations` before loading saved Keras models
to register their custom masking layers.
