# CSRPV-Net

CSRPV-Net segments photovoltaic arrays in RGB imagery. The package provides
training, source-domain threshold calibration and tiled inference.

## Setup

Install the package from the repository root in a clean Python environment.
The full environment uses PyTorch 2.8 and torchvision 0.23. For GPU inference,
install a compatible CUDA build of these packages first.

```bash
python -m pip install -r requirements.txt
```

Copy [config.example.json](config.example.json) to `config.json`.
Relative paths are resolved from the configuration file. Set `output` to
a writable directory and leave unused paths empty.

## Data format

| Setting | Expected input |
| --- | --- |
| `source_images` | Directory of 512 x 512 RGB training tiles |
| `source_masks` | Matching single-band masks, encoded as 0/1 or 0/255 |
| `checkpoint` | Path to a model state dictionary, or empty to use the completed training run |
| `scene_images` | Directory of uint8 GeoTIFFs with RGB in bands 1, 2 and 3 |
| `output` | Directory for training state, calibration and predictions |
| `device` | `auto`, `cuda` or `cpu` |

| Scene group | Input filenames | Inference option |
| --- | --- | --- |
| Development and diagnostics | `A.tif`, `B.tif`, `C.tif` | `--split development` |
| Frozen evaluation | `D.tif` | `--split frozen` |

Only the requested group needs to be present. See [input and output formats](docs/protocol.md)
for tile naming, source-region identifiers and prediction files.

## Training

Set `source_images`, `source_masks` and `output`. Leave `checkpoint` empty.
Training initializes the MiT-B5 encoder with ImageNet weights. Cache the
weights in advance if the training machine is offline.

```bash
csrpv train --config config.json
csrpv calibrate --config config.json
```

Training saves the selected EMA weights to `training/best.pth`. Use
`csrpv train --config config.json --resume` to continue from the last
complete epoch. Use `--smoke` for a single training and validation batch
with random initialization in a separate `smoke/` directory.

Calibration computes a source reference histogram and a single G2 threshold
for the selected checkpoint. To calibrate an existing state dictionary,
set `checkpoint`, use a fresh `output` directory and run the calibration
command directly.

## Inference

Set `scene_images`. Use the same configuration and output directory as the
calibration step. Run either group separately or omit `--split` to process
all four files.

```bash
csrpv predict --config config.json --split development
csrpv predict --config config.json --split frozen
```

For direct inference with `wo_PerLoss_seed42.pth`, set `checkpoint`,
`scene_images` and `output`. The `--reference` option checks the exact
checkpoint and uses the bundled source calibration. No source tiles are
required for this mode.

```bash
csrpv predict --config config.json --reference --split development
csrpv predict --config config.json --reference --split frozen
```

Each scene produces a probability array, a binary GeoTIFF and a JSON record
under `predictions/`. Repeating a command verifies and skips completed scenes.
Use a fresh output directory when changing weights, calibration or input files.
