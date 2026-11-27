# Historical reproduction

The recorded historical cohort uses sorted Verified V2 paths, the legacy
stratified split with seed 42, and 852 test images. It overlaps reconstructed
legacy training data. An evaluation on this cohort is a repeatability check and
cannot establish independent performance.

For the repeat at threshold 0.50, supply the exact original artifacts. Use the
following commands with local model and report paths:

```sh
george-cv-evaluate --historical --name Original --model <original.keras> --name Cleaned --model <cleaned.keras> --name "Verified V2" --model <verified-v2.keras>
python scripts/check_reproduction.py <earlier-evaluation.json> <new-evaluation.json>
```

The comparator requires exact agreement in ordered image IDs, cohort labels,
checkpoint hashes and matrix counts. The default absolute score tolerance is
`1e-5`. In the verified repeat, the largest per-image difference was
approximately `2.33e-6`, with matching metrics and matrices. The Verified V2
best and final checkpoints yielded identical test probabilities in the same run.

To reproduce the historical validation-selected thresholds, use
`python scripts/reproduce_thresholds.py --evaluation <new-evaluation.json>`
with the same `--name` and `--model` options. It selects maximum validation F1
on the 0.30 to 0.70 grid with step 0.05, using the lower threshold on ties. It then
applies those thresholds to the stored test probabilities. The command writes
a new local run with the validation grid and source evaluation digest.

This procedure reproduces inference from existing artifacts. The available
files lack the complete training manifests and epoch histories needed to
recreate historical training from scratch.
