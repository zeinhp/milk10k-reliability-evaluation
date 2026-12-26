# Licence for data derived from MILK10k

The MIT licence in `LICENSE` covers the **code** only (`src/`, `scripts/`, `configs/`).

The files listed below contain or derive from MILK10k metadata and labels. MILK10k is distributed by the
ISIC Archive under **CC BY-NC**, so these files are shared for **non-commercial use** under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/):

- `splits/`
- everything in `outputs/results/`

**Attribution:** MILK study team. MILK10k. ISIC Archive, 2025. https://doi.org/10.34970/648456

**Changes made:** image paths were rewritten relative to the dataset folder, lesions were assigned to
train, validation and test splits, and model predictions, scores and summary statistics were added.

No MILK10k image is redistributed here. Obtain the images from the
[ISIC Archive](https://api.isic-archive.com/doi/milk10k/) and follow the terms given there.
