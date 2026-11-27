# George CV

George CV classifies images as **Georges** (positive class, `1`) or **Non-Georges** (`0`).
The baseline uses a frozen MobileNetV2 with ImageNet weights, embedded normalization,
global average pooling, dropout, and a sigmoid head. Training and single-image
inference share the same 224 x 224 RGB decode and resize. Training uses Adam and binary
cross-entropy and selects a checkpoint by validation loss.

## Try the report

The [evaluation notebook](notebooks/01_train_and_evaluate.ipynb) includes rendered
aggregate results and can be rerun after installing the notebook dependencies.
The report runs without training data or model weights.

## Results

The bundled notebook report reproduces a historical 852-image Verified V2 test at a
common threshold of 0.50. Verified V2 reached **0.8533 accuracy, 0.8011 precision,
0.8580 recall, 0.8285 F1, 0.9257 ROC-AUC and 0.9144 average precision**.
Images in this cohort overlap reconstructed legacy training sets. The three-model
table describes historical behavior on this cohort. It cannot establish comparative
generalization or the causal effect of data cleaning.

The default notebook cells read precomputed aggregates. For another completed run set `GEORGE_CV_EVALUATION`
to its `evaluation.json` before launching Jupyter.

## Install

Use Python 3.11 from the project root.

```sh
python -m venv .venv
python -m pip install -c constraints.txt -e ".[notebook]"
python -m unittest discover -s tests -v
jupyter notebook
```

Activate `.venv` between the first and second commands. On PowerShell use
`.venv\Scripts\Activate.ps1`; on a POSIX shell use `source .venv/bin/activate`.
The constraints pin tested direct dependencies. TensorFlow hardware and kernels can
still affect training reproducibility.

## Prepare data

Use authorized local data and see [dataset layout](data/README.md) and
[manifest format](data/manifests/README.md). Use new version directories for new outputs.

```sh
python scripts/build_manifest.py --output data/manifests/v1/manifest.json
python scripts/create_splits.py --manifest data/manifests/v1/manifest.json --output data/manifests/v1/verified-split.json
```

For an external test, add `--external external_v1 --evidence data/reviewed.json`
to manifest creation and add `--external external_v1` when creating its split. Use
new output paths for both commands. Choose this cohort before inspecting predictions
and verify that its underlying sources were excluded from historical training. The
tool compares against the available historical inventory. Unknown historical
training material limits what this check can establish.

## Train and evaluate

```sh
python scripts/train.py --split data/manifests/v1/verified-split.json --epochs 8
python scripts/evaluate.py --split data/manifests/v2/external-split.json --manifest data/manifests/v2/manifest.json --name "Verified V2" --model models/george_classifier_verified_v2.keras
python -m george_cv.predict image.jpg --model models/george_classifier_verified_v2.keras --threshold 0.50
```

The first command uses train/validation only and writes a unique run containing
configuration, epoch history and a best checkpoint. ImageNet initialization may
fetch pretrained weights when they are absent from the local Keras cache. The
evaluation command requires an external test unless the explicit `--historical`
mode is used. Add one `--name` and one `--model` per checkpoint for a common test.
It uses threshold 0.50 for all models and saves model probabilities,
model digests, sample IDs and schema-versioned metrics. Confusion matrices use
`[non_georges, georges]` for both axes, with true labels as rows.

To measure the effect of data revisions, generate a reference split, then use
`create_splits.py --reference-split <reference> --dataset raw` or
`--dataset cleaned` with the same manifest and separate output paths. This preserves
validation/test membership and excludes those groups from variant training. Resolve
exact-copy label conflicts based on reviewer evidence before training. Use the same
initialization and training budget for each variant. If a model-specific threshold is
required, use a predeclared validation rule, then freeze the resulting operating
point before assessing the test.

## Repository layout

- `src/george_cv` contains data integrity, split, model, prediction, metrics and report modules.
- `scripts` contains data preparation and experiment entry points.
- `notebooks` contains the read-oriented evaluation report.
- `reports/published` contains aggregate evaluation data.
- `tests` covers identity, split isolation, metrics, prediction and run serialization.

Images, original URL lists, review evidence, backups, local model files and individual
predictions are excluded from publication. Check redistribution rights before adding
a dataset or checkpoint to a release.


## Review and licensing

See the [private review workflow](docs/REVIEW.md) for visual pair review and owner
label decisions. See the [release rights review](docs/LICENSING.md) for the
proposed release inventory and unresolved rights.

Installed entry points include `george-cv-manifest`, `george-cv-splits`,
`george-cv-train`, `george-cv-evaluate`, `george-cv-predict` and
`george-cv-review`. The corresponding scripts still work from a checkout.

For a historical reproduction, run `george-cv-evaluate --historical` with the
same named checkpoints and compare private artifacts using
`python scripts/check_reproduction.py <reference.json> <repeated.json>`.
The comparison checks ordered sample IDs, model hashes, scores and matrices.
Its absolute probability tolerance defaults to `1e-5` and can be made stricter
with `--tolerance`. Checkpoint and cohort identity must match exactly.

See the [historical reproduction protocol](docs/REPRODUCIBILITY.md) for exact checkpoint and cohort checks.

## License

The project's own source code is licensed under the [MIT License](LICENSE),
copyright 2026 HidTired. Dataset images, model weights and third-party
materials are subject to their own terms. MIT does not extend to those
materials. This release excludes dataset images and checkpoints.
