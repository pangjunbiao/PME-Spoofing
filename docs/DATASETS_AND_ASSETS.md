# Datasets, prepared inputs and verification assets

## 1. Original data sources

The experiments use real recorded vehicle sensor measurements with constructed gradual-spoofing evaluation cases. Reference trajectories and attack labels are separate from operational inputs and are used offline for the specified fitting/evaluation protocols. The dataset sources are not bundled with the code repository.

### TEX-CUP (University of Texas at Austin)

- [Dataset description and usage notice](https://radionavlab.ae.utexas.edu/texcup-desc/)
- [Official data directory](https://rnl-data.ae.utexas.edu/texcup/)
- Citation: L. Narula et al., “TEX-CUP: The University of Texas Challenge for Urban Positioning,” IEEE/ION PLANS, 2020. [DOI](https://doi.org/10.1109/PLANS46316.2020.9109873).

The original project used 9 May 2019 as the development fitting/validation day and 12 May 2019 as the inspected cross-day check. Each reported standard validation/check partition contains 384 constructed attack cases. The native LORD IMU and the original GNSS positioning stream are used for motion evidence; ATLANS-C reference data support the specified offline roles. The stereo adaptation uses the accepted separate image-derived motion inputs, with the original short stereo fitting/evaluation segments.

#### Original GNSS/IMU subset inventory

Download directly from the provider into a separate raw-data folder, if reconstructing the original preparation. Preserve the relative paths below under `data/TEX_CUP_GNSS_IMU_2Days/` in a separate preparation workspace. These paths and hashes come from the accepted source inventory, not a new raw download test. The replay CLI itself consumes prepared assets rather than this raw folder alone.

| Relative filename / source | Bytes | SHA-256 |
|---|---:|---|
| [2019May09-rover/atlans/ground_truth.log](https://rnl-data.ae.utexas.edu/texcup/2019May09-rover/atlans/ground_truth.log) | 1,152,646 | `4189205159faf4d8e2e7ff476d8596acac581d31f0c4b7b9dde91884d079acbb` |
| [2019May09-rover/lord/lord_imu.log](https://rnl-data.ae.utexas.edu/texcup/2019May09-rover/lord/lord_imu.log) | 54,068,137 | `e57b7d40283fc6460136fc0b53e33f7e952f32aa858a312ee536cbc6aa9fd470` |
| [2019May09-rover/ublox/ublox.ubx](https://rnl-data.ae.utexas.edu/texcup/2019May09-rover/ublox/ublox.ubx) | 3,796,480 | `7936cfcebdc1a89749fce936e9dded1a532011ed17d13dbca39f2ef83bb83c7c` |
| [2019May12-rover/atlans/ground_truth.log](https://rnl-data.ae.utexas.edu/texcup/2019May12-rover/atlans/ground_truth.log) | 1,221,865 | `6f0f86bce4f41177ad0bf46361f1679aff5c36100aeefe4068abc7dd20f0ea20` |
| [2019May12-rover/lord/lord_imu.log](https://rnl-data.ae.utexas.edu/texcup/2019May12-rover/lord/lord_imu.log) | 56,233,095 | `50c0fd408667858eb2937750a1e735777a056c519c693e6c14a0ec8fbe31a82f` |
| [2019May12-rover/ublox/ublox.ubx](https://rnl-data.ae.utexas.edu/texcup/2019May12-rover/ublox/ublox.ubx) | 4,006,912 | `7a6677ae0ffea26ff738308e4f74c6bdd20136ea965b972de78b27544c45350d` |
| [OFFICIAL_README.txt](https://rnl-data.ae.utexas.edu/texcup/readme.txt) | 5,476 | `486906a084794687b9378bb4b9b09e0da48e37a841e07ec31f2e7e8f00122517` |
| [extrinsics/extrinsic_calibration.pdf](https://rnl-data.ae.utexas.edu/texcup/extrinsics/extrinsic_calibration.pdf) | 68,819 | `9d994938252026059694739e1b804a034253c3353bb06043357d7b4bd87af0b6` |


Original stereo images/frames are separately required for reprocessing visual odometry; the eight-file GNSS/IMU list above is not a complete stereo image inventory. Registered stereo replay starts from frozen image-derived factors, so no raw stereo image download is needed for that replay. The source preparation and fitting code is retained, but full raw decoding, preparation and retraining are not validated as a new-machine one-command workflow.

**Usage:** the official TEX-CUP page permits research use, copying and modification and requests that users not redistribute the dataset. Follow the provider's usage notice and citation request. Obtain original data from the provider; do not upload it or derivative assets with uncertain redistribution status to GitHub or other storage without appropriate permission.

### UrbanNav (Hong Kong)

- [Official UrbanNav repository, download links, publications and license](https://github.com/IPNL-POLYU/UrbanNavDataset)
- `UrbanNav-HK-Medium-Urban-1`: external calibration-only recording.
- `UrbanNav-HK-Deep-Urban-1`: held evaluation recording, 384 retained attack cases.

The recorded original input configuration is [`configs/data/external.yaml`](../configs/data/external.yaml), including source URLs, F9P receiver NMEA identifiers, Xsens IMU CSV filenames, relevant extrinsic metadata and pinned original file identities. [`configs/data/urban_preprocessing.yaml`](../configs/data/urban_preprocessing.yaml) records the preparation protocol. Receiver positions must not be replaced by the reference trajectory. Use the official downloads corresponding to the named sequences; the replay runs from the pinned Step 01–04 prepared packages rather than raw ROS decoding or external retraining.

The official UrbanNav repository states that its listed dataset files and repository materials are provided under MIT terms, with the applicable notice retained on redistribution. Linked third-party resources may have separate terms. This does not automatically authorize sharing all project-generated archives or checkpoints from other sources.

## 2. Two required prepared input layers

The GitHub repository is **code-only**. A reader cannot reproduce the registered results from a clone and the original dataset links alone. To run the verified workflow, obtain both authorized directories below from the research team or the relevant rights holders. The files must match the two versioned manifests exactly. There is currently no public archive or download URL for those private layers.

| Layer | Number of files | Bytes | Purpose |
|---|---:|---:|---|
| Base assets | 1,556 | 282,004,560 | Prepared sensor/attack inputs, fitted models and frozen readouts, accepted package bindings and provenance |
| Verification references | 161 | 1,262,304,947 | Historical traces, case records and accepted result/reference files needed for the checks |
| Pinned code payload in repository | 410 | 3,006,788 | Runtime source and configurations |
| Total materialized inputs | 2,127 | 1,547,316,295 | Verified input bytes for a replay |

Exact relative paths, sizes, SHA-256 values and layer assignments are recorded in [`runtime_manifest.json`](../runtime_manifest.json). Extra verification files are specified in [`verification_manifest.json`](../verification_manifest.json). These manifests are authoritative; the code does not download or invent missing files. Historical checks compare calculated outcomes against the accepted references; selected control statistics can use indexed accepted decisions. Full inference/recomputation scope is listed per suite in [EXPERIMENTS.md](EXPERIMENTS.md).

Suggested directory layout (example only):

```text
C:\PMEGSD\                  cloned code repository
  reproduce.py
  runtime_manifest.json
  verification_manifest.json
  src\
  configs\
  docs\
C:\PMEGSD_assets\           authorized base assets (preserve all relative paths)
C:\PMEGSD_verification\     authorized verification files (preserve all relative paths)
```

Do not copy assets into Git or rename individual manifest files. Provide the actual locations when running the CLI; see [REPRODUCE.md](REPRODUCE.md). The runner verifies both input layers and materializes a separate runtime. If the required assets cannot lawfully be shared, the full replay will be unavailable to that reader until authorized access or independently validated reconstruction is provided. This limitation must be stated in the paper's code/data availability statement.


## Additional S8 verification layer

The final-B CPU benchmark requires 12 additional authorized prepared traces, not distributed in this repository. See [S8_COMPUTATIONAL_COST.md](S8_COMPUTATIONAL_COST.md) for the exact manifest and layer preparation command.
