# Input and output formats

## Source tiles

Keep images and masks in separate directories. A pair may share a filename
stem, such as `tile.png` and `tile.tif`. The loader also accepts a mask stem
ending in `_mask` or `_label`, or one formed by replacing `image` with `mask`.
Use 512 x 512 RGB images and binary masks on the same pixel grid.
PNG and TIFF support lossless storage.

The loader sorts image filenames before splitting the tiles with seed 42.
Keep filenames stable across training, calibration and resumed runs.

## Training and calibration

Training selects an exponential moving average checkpoint by source validation
IoU. The optimizer, scheduler and random generator states are saved in
`training/resume.pth` at the end of each epoch.

G2 uses the identifier in `L1A<identifier>_` to group validation tiles.
The default mapping in [calibration.py](../src/csrpv/calibration.py) is

| Region | Identifier |
| --- | --- |
| E106.3 | `0005131200` |
| E109.6 | `0005015227` |
| E119.7 | `0004090528`, `0005056787` |

For a different source collection, adapt `REGIONS` to the corresponding
image identifiers. Each region needs foreground pixels in the natural subset
and empty masks in the background subset. The source histogram requires at
least 200 eligible validation tiles.

Calibration writes `split.json`, `source_counts.csv` and `frozen.json` under
`calibration/`. Keep the files together. Prediction checks the checkpoint
and the threshold against the calibration record.

## Scene inference

| Group | Files | Command option |
| --- | --- | --- |
| Development and diagnostics | `A.tif`, `B.tif`, `C.tif` | `--split development` |
| Frozen evaluation | `D.tif` | `--split frozen` |

Place the requested GeoTIFFs directly in `scene_images`. Inference reads
three uint8 bands per file. It fixes the checkpoint, source histogram and
threshold before processing the first scene. Both groups use the same
sliding windows, RGB and histogram-matched views, flip averaging and
connected-component filtering.

The output directory contains one calibration record, `predictions/frozen.json`,
and three files per scene. For an input named `D.tif` these are

| File | Contents |
| --- | --- |
| `D.npy` | Float16 foreground probabilities in row and column order |
| `D.tif` | Single-band uint8 mask with 0 for background and 1 for foreground, on the input grid |
| `D.json` | Scene role and checksums for the input, calibration and prediction files |

The binary mask is computed after converting the saved probability values
to float32 and applying the strict test `p > threshold`. Cleanup removes
foreground components smaller than four pixels and fills background
components smaller than 16 pixels using eight-connectivity.
