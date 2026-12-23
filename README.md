# U-Net — project guide

Open `EXPERIMENT_DASHBOARD.html` for development comparisons. Results compare predictions with automatic reference masks and are not independent clinical accuracy.

This is an educational research prototype, not a diagnostic system. The final learner-facing interface and live scanner connection are planned, not completed. Source ultrasound data, models, generated results and credentials are not included in the repository; authorised access and appropriate permissions are required to reproduce real-data experiments.

## Environment and reproducible checks

The existing local experiment used Python 3.13 and the dependencies listed in `requirements.txt`; the tested Mac environment used the Apple M2 and PyTorch MPS. Other systems and accelerator versions need separate verification. In a suitable environment, create a virtual environment, install dependencies from `requirements.txt`, and run:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B code/run_checks.py
```

These checks create temporary synthetic fixtures; no ultrasound patient data is required. They exercise model inference and updates, overlapping labels, metric calculations, checkpoint reload, reports, split guards and data fingerprinting. They do not establish clinical accuracy, end-to-end scanner performance or correctness of annotations. The single-session legacy decoder requires additional platform tooling; the current dataset pipeline uses PyAV.

No API keys or environment variables are required for the offline synthetic checks. Credentials for external services must be managed separately and must never be committed. `.gitignore` uses a conservative allowlist; review staged changes before every commit.

## Branching and project status

Keep `main` for reviewed, working changes. Create a short-lived `feature/<description>` branch for a focused change, run the checks, review its diff, and merge only when ready. Do not fabricate historical commits. Local checks are available; hosted CI has not yet been configured. Scanner availability, data-use terms, participant consent materials and ethics requirements must be confirmed before live or learner testing.

## Structure

- `code/train.py`: shared U-Net model; `multipatient.py`: earlier multi-session preparation and training.
- `code/dataset_experiments.py`: versioned dataset preparation and matched four-/seven-label experiments.
- `code/train_four_label.py`: earlier four-label experiment; `code/test_*.py`: regression checks.
- `data/raw_exports/`: protected GPU10 exports. `data/multipatient_v1.json` and registry: dataset and split configuration.
- `runs/`: protected prepared data, checkpoints, metrics and visualisations. Preserve shared prepared datasets referenced by run indexes.
- `docs/ADDING_PATIENTS_AND_COMPARING.md`: instructions and limitations for adding exports and comparing runs.
- `.venv/`: local Python environment. `requirements.txt`: dependencies. `archive/`: earlier materials.

## Current pipeline

GPU10 exports → audit and assign participants → sample mapped frames → decode with Python/PyAV → match seven mask layers → versioned prepared dataset → train four- or seven-label models → validation and review. The four-label model uses liver, hepatic vein, right kidney and inferior vena cava; the seven-label model retains all seven exported classes. Automatic masks are not expert-verified references. A final independent test remains outstanding.

The current multi-session and versioned dataset preparation path uses PyAV. OpenCV is a potential future live-capture option, subject to equipment testing.

Adding exports alone does not train either model. Audit identities, data permissions, labels and masks; explicitly assign training or validation participants, prepare a new version and intentionally run training. The current new-dataset workflow accepts one export per patient and rejects final-test entries. Preserve final-test data separately. See `docs/ADDING_PATIENTS_AND_COMPARING.md` before running commands. New workflow checks passed but it has not been exercised end-to-end with a newly added patient export.

Run regression checks from the project directory:

```sh
.venv/bin/python -B code/test_dataset_experiments.py
.venv/bin/python -B code/test_multipatient.py
```

## Privacy and version control

Keep source videos, masks, prepared frames, patient metadata, credentials, model weights and research-derived visualisations in approved storage. Review code and configuration before sharing. Do not commit `.venv` or protected data to a public repository.
