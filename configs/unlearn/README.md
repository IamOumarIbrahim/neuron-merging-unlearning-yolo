# Tuned unlearning settings

`scripts/unlearn_tune.py` writes one file per model and flip type, `<model>-<flip_type>.yaml`
(for example `yolov8n-confusion.yaml`), with one section per method. Do not edit the files
by hand. The tuning protocol is in `docs/STUDY_SPEC.md` Section 9.3: tune once per model and
flip type, on seed 0 at the 10% rate, and use the choice for every other seed and rate.

| Key | Meaning |
|---|---|
| `tuned_on`, `seed` | Flip set and run seed of the tuning runs (for example `confusion_r10_s0`, 0) |
| `val_view` | View of the validation mAP50-95 (`val`) |
| `overrides` | Values that replaced grid values in every setting (empty for the study) |
| `original_val_map` | Validation mAP50-95 of the original model |
| `rule` | Which branch of the rule chose the setting |
| `selected`, `hparams` | The chosen setting (`c0` to `c3`) and its full settings |
| `rows` | All four settings: `hparams`, `val_map`, `bad_score` (mean bad-class score on the forget boxes), `qualifies` (at most 1.0 point below the original), `wall_s`, `energy_kwh`, `steps`, and for SSD `n_dampened` |

Rule: among the settings whose validation mAP50-95 is at most 1.0 point below the original
model's, choose the lowest `bad_score`. If none qualifies, choose the best validation mAP50-95.

`scripts/unlearn.py --selected` reads the chosen setting. With `--hparams`, the given keys
replace the chosen values (the FT budget ablation keeps the tuned `lr0` and sets `epochs`).

The models and numbers of each tuning run stay on the data disk, under
`checkpoints/A/tune-<model>-<flip_id>-<method>-c<k>/`. The files here hold no paths.
