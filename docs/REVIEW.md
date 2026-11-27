# Private image review

The review CLI generates an offline HTML page with thumbnails and a CSV with blank
decision fields. Keep these folders private. The images are embedded in the HTML.

```sh
george-cv-review sheet pairs --manifest data/manifests/local-v1/manifest.json --output reports/review/pairs-page-1 --limit 24
george-cv-review sheet labels --manifest data/manifests/local-v1/manifest.json --version verified_v2 --output reports/review/labels-page-1 --limit 24
```

Use `--offset 24` and a fresh output directory for the next page. Pair sheets
prioritize disagreement in observed labels, then smaller perceptual hash distance.
Label sheets prioritize exact-copy conflicts. Open `review.html` and work from
`decisions.csv` in the same order. Preserve the identifier columns and header. The item index jumps to each card,
which shows its matching CSV data row and physical line number. Pair cards identify
Image A and Image B in the same order as the CSV. Use **Open full image** for details
that are unclear in a thumbnail.

For pair decisions use `same` for the same underlying image and `different` for
separate images. For labels enter `georges` or `non_georges` only after your
review. Provide a review reference and, when verified, the source. Leave uncertain
rows blank. An evidence import requires a populated decision and review reference,
and verifies the image path and current digest for label decisions.

```sh
george-cv-review import pairs --manifest data/manifests/local-v1/manifest.json --decisions reports/review/pairs-page-1/decisions.csv --output reports/review/pair-evidence.json
george-cv-review import labels --manifest data/manifests/local-v1/manifest.json --decisions reports/review/labels-page-1/decisions.csv --output reports/review/label-evidence.json
```

Pass the resulting JSON to a new manifest build with `--pair-reviews` and
`--evidence`. Keep a record of which manifest and evidence files were used. A
rejected visual link requires a fresh group snapshot without `--previous` because
the existing snapshot may already join those groups. Generate new splits for it.
If another candidate or a common source still connects a rejected pair, the new
manifest reports it under `rejected_pairs_still_connected` and keeps the whole
group together for split isolation. The review tools never move images or edit a
folder label.
