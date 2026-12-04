# neuron-merging-unlearning-yolo

Code to remove the effect of wrong class labels from trained YOLO detectors (unlearning), and to shrink the detectors by merging similar channels (neuron merging). Data is PASCAL VOC. Models are Ultralytics YOLOv8n and YOLO11n.

## Install

You need pixi, an NVIDIA GPU and a data disk with free space for datasets, runs and checkpoints.

1. Clone the repository and go to its folder.
2. Create a file named `.env` at the repository root with one line. Replace the path with a folder on your data disk. The folder must already exist. The code never creates it.

   ```
   NM_DATA_ROOT=/path/to/your/data/disk/folder
   ```

   An environment variable with the same name overrides the file.
3. Install the pinned environment: `pixi install --locked`
4. Check the GPU and the versions: `pixi run gpu-check`
5. Run the fast tests: `pixi run test`

Ultralytics settings are stored in the project folder `.ultralytics/`, so other YOLO projects on the same machine are not affected. Official pretrained weights are stored under the data root.

## Reproduce

The repository is built module by module. Each module adds code, tests and a report. The steps to reproduce each result are added with the module that produces it.

Data: `pixi run python scripts/prepare_voc.py` downloads PASCAL VOC 2007 and 2012 (about 2.9 GB) to the data root, converts it to YOLO format, writes the fixed split lists to `release/splits/` and builds the base views `clean`, `val` and `test`. Run it again at any time: it changes nothing when everything exists.

Bad labels: `pixi run python scripts/make_flips.py --all` writes the forget, retain and control sets to `release/flips/` (with `SHA256SUMS`) and builds their dataset views. The class-confusion sets also need `release/partner_map.json`, which `scripts/build_partner_map.py` builds from the trained clean model. See `release/README.md`.

| ID | Module | Goal | Link |
|---|---|---|---|
| M01 | Repository and environment | Pinned environment, package skeleton, paths, licence files | [Link](docs/PLAN.md) |
| M02 | PASCAL VOC data | Download, convert to YOLO format, build the splits | [Link](docs/PLAN.md) |
| M03 | Bad-label generator | Uniform and class-confusion flips, forget, retain and control lists | [Link](docs/PLAN.md) |
| M04 | Training wrapper and logging | Shared training recipe, resume, run logs with GPU energy | [Link](docs/PLAN.md) |
| M05 | Evaluation and metrics | All metrics of the study | [Link](docs/PLAN.md) |
| M06 | Merging and compression | Channel merging, pruning, quantization | [Link](docs/PLAN.md) |
| M07 | Unlearning methods | FT, NegGrad+, SCRUB and SSD for YOLOv8 and YOLO11 | [Link](docs/PLAN.md) |
| M08 | Run queue and reboot recovery | Job registry and restart after a reboot | [Link](docs/PLAN.md) |
| M09 | Analysis and statistics | Result tables, paired statistics, intervals | [Link](docs/PLAN.md) |
| M10 | R figures | All paper figures from the CSV files | [Link](docs/PLAN.md) |
| M11 | Paper | LaTeX manuscript | [Link](docs/PLAN.md) |

## Results

None yet.

## Licence

The code is licensed under AGPL-3.0, as is Ultralytics. See the file `LICENSE`. The small public files in `release/` are licensed under CC BY 4.0. The images are not ours: they stay under the PASCAL VOC and Flickr terms.
