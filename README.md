# PME-GSD: GNSS spoofing detection

Research implementation of protected motion evidence (PME) and guarded sequential decisions (GSD) for detecting gradual GNSS spoofing before excessive positioning error develops.

## Quick start

1. Open this repository as a PyCharm project and select the recorded Python environment. See [environment setup](docs/ENVIRONMENT.md).
2. Obtain the separately authorized prepared assets and verification references. See [dataset and asset guide](docs/DATASETS_AND_ASSETS.md).
3. Open the PyCharm terminal in the repository root (the directory containing `reproduce.py`). The following examples use Windows PowerShell; replace the asset paths with those on your machine.

```powershell
$Assets = 'C:\PMEGSD_assets'
$Verification = 'C:\PMEGSD_verification'
python reproduce.py --list
python reproduce.py --assets "$Assets" --verification "$Verification" --check-only
```

After the input-integrity check passes, run all seven registered suites using a new work directory:

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_all_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduce.py --assets "$Assets" --verification "$Verification" --experiment all --work-root "$Run"
```

For individual commands, expected outputs and acceptance criteria, follow the [reproduction guide](docs/REPRODUCE.md). Do not reuse a work directory; each run materializes its own inputs and writes its own results.

## Documentation

| Guide | Description |
|---|---|
| [Reproduce the experiments](docs/REPRODUCE.md) | Commands for each main and supplementary experiment |
| [Datasets and assets](docs/DATASETS_AND_ASSETS.md) | Original sources, input identities, permissions and directory layout |
| [Environment](docs/ENVIRONMENT.md) | Tested versions and proposed clean-install procedure |
| [Experiment map](docs/EXPERIMENTS.md) | Outputs and verification scope |
| [Verification](docs/VERIFICATION.md) | Detached reproduction results |
| [Third-party notice](THIRD_PARTY_BACKBONE_NOTICE.md) | The CfC dependency |

## Repository layout

- `src/`: research implementation and experiment engines
- `configs/`: frozen experimental settings and data provenance
- `tools/`: adapted comparison and external-sensor evaluation tools
- `tests/`, `test/`: selected validation and preparation source
- `reproduction/`: portable runner and independent regression checks
- `reproduce.py`, `materialize_runtime.py`: stable command-line entry point and input materializer
- `runtime_manifest.json`, `verification_manifest.json`: exact required input identities (not the data themselves)
- `docs/`: setup, reproduction and verification guides

## Reproducibility status

All seven registered suites passed the detached Windows replay using the existing Python 3.8.19 environment; 2,127 runtime files retained their verified identities. This is prepared/frozen replay, including the registered floor-only refit, not raw-image/ROS/NMEA reconstruction or complete retraining. Some comparisons consume accepted cached evidence or indexed decisions. A new dependency installation and cross-platform equivalence have not been validated. The complete checked results are in [the verification report](docs/VERIFICATION.md).

The code-only repository is not self-contained: both separately supplied input layers are required. Missing files or mismatches cause failure rather than silently substituting historical metrics.

## Access and licensing

Private research review copy. An open-source license and public redistribution authorization have not been established; see [license status](LICENSE_PENDING.md). Obtain the original data directly from the providers. Prepared assets and historical verification references are not included in Git and must only be made available with appropriate permission. No public data bundle or release URL is claimed.
