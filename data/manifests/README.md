# Dataset manifest

Each generated JSON contains a schema version, dataset versions, duplicate distance,
image occurrences and an integrity section. Records use relative paths. Each SHA-256
also serves as the image ID. Exact copies share an ID across versions. Conservative
groups also join shared sources and visual candidates identified by a 64-bit difference
hash. Use `--previous` when building a new version to retain existing group identities
where possible. Merged groups record old-to-new IDs.

The historical source lists are matched by the downloader's index and URL hash.
Such mappings are provenance hints. A folder name records the observed label.
For external test inclusion, supply a local JSON object keyed by project-relative paths
with one entry per image, following this example:

```json
{
  "data/external_v1/georges/example.jpg": {
    "sha256": "<full SHA-256 of the reviewed file>",
    "label": "georges",
    "review": "<reference to an actual manual review record>",
    "source": "<verified capture or source identifier>"
  }
}
```

Each entry must refer to an inventory file. An unmatched digest, missing review
reference or invalid class leaves the label unconfirmed. A nonempty review or source
field carries the supplied claim. Verify it against the underlying evidence before
treating the holdout as independent. A split is tied to one manifest SHA-256 and
records the exact paths, identities, groups and labels used. The loader verifies
image contents before use.

A near-duplicate candidate is a conservative split constraint. This method can
overgroup visually similar scenes and can miss transformed copies. Inspect candidate
pairs and sources before approving an external holdout. Cross-version observed label
conflicts remain in the manifest. A version with conflicting labels on exact copies
requires a documented resolution before use in training.

To export the local provenance journal, run
`python scripts/export_provenance.py <manifest.json> <provenance.json>`.
The output contains source references and belongs with the private data.
