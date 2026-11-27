# Release rights review

Status as of 2026-11-27. This inventory describes evidence available for George CV
and the owner decisions still required.

| Material | Evidence found | Proposed release treatment |
|---|---|---|
| Project source, tests and notebook code | HidTired confirmed authorship of the project source and selected MIT. | The release includes the MIT text for the project source. |
| Georges and Non-Georges imagery, thumbnails, quarantine | Local URL lists and manifests support provenance matching. They do not record redistribution grants for individual images. | Keep images, contact sheets, HTML review files and local provenance journals out of the release. |
| Existing checkpoints | Local Keras archives and hashes identify the artifacts. The architecture uses a MobileNetV2 backbone. The available artifacts do not establish what may be redistributed. | Keep checkpoints private pending review of training data rights, upstream weight terms and ownership. |
| Python dependencies | Declared in `pyproject.toml` and installed from their respective distributions. | Install dependencies from their distribution channels. If bundling dependencies later, review licenses and preserve required notices. |
| Aggregate historic evaluation | Public-facing JSON contains metrics and ROC/PR coordinates. It omits image paths, URLs, per-image probabilities and images. | Include only after the owner approves publication of the aggregate results. |

Keras documents that MobileNetV2 can load ImageNet-pretrained weights. This
identifies the initialization option, while the exact checkpoint and any rights
for redistributing upstream and fine-tuned weights need separate evidence.
ImageNet states that it does not own copyrights in the indexed images.
[MobileNetV2 documentation](https://keras.io/api/applications/mobilenet/mobilenet_models/)
[ImageNet access](https://image-net.org/download-images/signup)

GitHub explains how repository licenses convey permission and describes the
platform's view and fork terms for public repositories. The owner selected Public visibility and MIT for the project source.
[GitHub repository licensing](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

If assets are proposed for release, record an artifact ID or SHA-256, owner,
source, permission reference, scope of allowed distribution, attribution
requirements and reviewer approval. Inspect the actual staged file list before
publication. The local ignore rules cover images, models, private reports and backups.

## Installed dependency metadata

The tested environment reports Apache 2.0 for TensorFlow, Keras and Requests;
BSD-3-Clause for scikit-learn, pandas and ipykernel; BSD classifiers or metadata
for NumPy and Jupyter; MIT-CMU for Pillow; MPL-2.0 AND MIT for tqdm; and a
Matplotlib license agreement with a Python Software Foundation license classifier.
These are distribution metadata summaries. Check the full shipped license files
and notices, including transitive and bundled components, if redistributing packages.


## Code-license scope

HidTired confirmed authorship of the project source and approved the
[MIT License](../LICENSE), with copyright 2026 HidTired. The local review
found no files identified as vendored third-party code or third-party
assets in the release. Python libraries and GitHub Actions are referenced
as external dependencies and are not bundled.

A code-license decision does not grant rights to the image collection, ImageNet
images, upstream or trained checkpoints, or other third-party works. For any
third-party file proposed for the repository, record its origin and terms and
keep required notices and attribution. Installing packages from their
distribution channels and redistributing bundled copies are separate situations.
