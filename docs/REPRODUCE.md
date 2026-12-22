# Reproduce the paper and supplementary experiments

## 1. Before execution

- Open the repository root in PyCharm (the folder containing `reproduce.py`).
- Select the recorded environment in [ENVIRONMENT.md](ENVIRONMENT.md). The tested environment was Windows/Python 3.8.19 with PyTorch 1.13.0+cu117; other environments can yield numerical differences.
- Obtain the two separately authorized input trees described in [DATASETS_AND_ASSETS.md](DATASETS_AND_ASSETS.md). Raw downloads alone do not satisfy these manifests.
- Ensure adequate free space. The materialized input layer is 1,547,316,295 bytes; the runner enforces at least another 1 GiB of free space. Allocate extra space for fresh result files; each separate suite creates a new full materialized copy. The all-suite invocation materializes only once. Use a short work path on Windows.

Set the two paths once in the PyCharm PowerShell terminal:

```powershell
$Assets = 'C:\PMEGSD_assets'
$Verification = 'C:\PMEGSD_verification'
```

Replace the paths with the actual directories. Confirm the available suites and verify all input hashes without computing detection results:

```powershell
python reproduce.py --list
python reproduce.py --assets "$Assets" --verification "$Verification" --check-only
```

Expected preflight: `ALL_PRIVATE_RELEASE_LAYERS_VERIFIED`.

## 2. Run each experiment independently

Each block is a separate invocation; it assigns a fresh work root automatically. Run only the desired blocks. The commands use the exact registered CLI names and do not retune the final method. The default device selection is retained.

### 1. Neural-readout, protected-scale and decision factorial

**Paper outputs:** Main readout comparison / full supplementary factorial table.

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_c_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduce.py --assets "$Assets" --verification "$Verification" --experiment factorial --work-root "$Run"
```

**Acceptance:** 48 cohort rows (16 overall), 30 full-history regressions and 6,144 attack records. Results and checks are under `$Run\r\c`.

### 2. Comparable false-alarm budgets, mechanism and ablations

**Paper outputs:** GSD cost-budget figure, selected operating points, protected scaling, updated component ablations, paired-scale summaries and conditional paired intervals.

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_d_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduce.py --assets "$Assets" --verification "$Verification" --experiment cost-mechanism --work-root "$Run"
```

**Acceptance:** 2,310 histories, 32 selected rows, 768 paired attacks and 28 paired contrasts. Includes the registered floor-only refit and indexed accepted decisions for some statistics. Results and checks are under `$Run\r\d`.

### 3. Adapted published detector comparisons

**Paper outputs:** MM-VIDC and PADS-O main and supplementary settings.

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_e_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduce.py --assets "$Assets" --verification "$Verification" --experiment published --work-root "$Run"
```

**Acceptance:** 12 rows across two days; 4,608 case records. These are the project's adapted implementations. Results and checks are under `$Run\r\e`.

### 4. Sensitivity and fixed-design PME mechanism

**Paper outputs:** Sensitivity plot, supplementary fixed-design PME interventions and causal-prefix tests.

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_f_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduce.py --assets "$Assets" --verification "$Verification" --experiment sensitivity-pme --work-root "$Run"
```

**Acceptance:** 17 selected settings across two roles (34 full-history regressions), 504 interventions and 308 causal field comparisons. Not an exhaustive historical grid rerun. Results and checks are under `$Run\r\f`.

### 5. Standard and matched-label baselines

**Paper outputs:** CUSUM, EWMA, SR, single-window, MLP and CfC; supplementary matched-label MLP and CfC.

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_g_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduce.py --assets "$Assets" --verification "$Verification" --experiment baselines --work-root "$Run"
```

**Acceptance:** 16/16 metrics and full decision/support traces; 6,144 case records. Fresh inference with accepted fitted quantities. Results and checks are under `$Run\r\g`.

### 6. UrbanNav external transfer

**Paper outputs:** External comparison table and two broader controls.

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_u_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduce.py --assets "$Assets" --verification "$Verification" --experiment urbannav --work-root "$Run"
```

**Acceptance:** 11 complete comparison traces; 4,224 case recounts. Proposed measured row: 253, 326, 384, 17, 39.79, 28.58. Results and checks are under `$Run\r\u`.

### 7. Stereo-camera and GNSS–VO adaptation

**Paper outputs:** IMU reference, CUSUM, PTC-SLM and proposed stereo adaptation.

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_v_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduce.py --assets "$Assets" --verification "$Verification" --experiment stereo --work-root "$Run"
```

**Acceptance:** 4 full traces, 1,536 case recounts and seven algorithm checks. Frozen image-derived factors; raw images are not decoded again. Results and checks are under `$Run\r\v`.

## 3. Run the complete registered suite

Instead of running all seven separately, use one all-suite invocation:

```powershell
$Run = Join-Path $env:TEMP ('PMEGSD_all_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
python reproduce.py --assets "$Assets" --verification "$Verification" --experiment all --work-root "$Run"
```

The recorded all-suite detached run took about 33 minutes on the original Windows machine; runtime depends on hardware and disk throughput. Wait for `PORTABLE_REPLAY_PASSED` and inspect `REPRODUCTION_SUMMARY.json` for all seven `passed: true` entries. The exact metrics and scope of the registered checks are in [EXPERIMENTS.md](EXPERIMENTS.md) and [VERIFICATION.md](VERIFICATION.md).

## 4. Locate results and diagnostics

```text
<work-root>/
  REPRODUCTION_SUMMARY.json
  w/                        materialized inputs and source
  r/
    c/                      factorial
    d/                      cost, mechanism, paired intervals
    e/                      adapted published comparators
    f/                      sensitivity and PME checks
    g/                      standalone/matched baselines
    u/                      UrbanNav
    v/                      stereo
```

The experiment engines create their own uniquely named result folders, tables, CSVs, logs and, where implemented, figure PDFs. Consult each manifest and comparison/audit JSON. The summary checks metric/trace agreement, not pixel-identical figure rendering. An exit code alone is not the acceptance criterion. A missing asset or changed hash must be investigated, not bypassed. Retain result folders outside Git.

Run in the existing validated environment for the most direct reproduction. Fresh dependency installation and complete raw-data reconstruction/retraining are separate, unverified tasks; the historical assets are needed for the registered replay and checks. The portable runner can diagnose Python-level reads into old project roots via optional `--deny-root` arguments, but it is not a filesystem sandbox.


## Supplementary S8 CPU cost

Run the separate final-B benchmark using [S8_COMPUTATIONAL_COST.md](S8_COMPUTATIONAL_COST.md). The existing seven-suite command is unchanged.
