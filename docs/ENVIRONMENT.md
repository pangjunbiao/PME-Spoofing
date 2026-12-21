# Environment and installation

## Verified numerical environment

The detached all-suite replay passed on Windows, Python 3.8.19, with the recorded installed environment. The recorded distribution versions are listed in `requirements-replay.txt` (including the observed Pillow and tqdm versions); PyTorch and torchvision CUDA wheels are installed separately. This is a recorded direct-dependency list, not a complete transitive lockfile or a proof of a successful clean install.

| Package | Recorded version |
|---|---|
| numpy | 1.24.4 |
| pandas | 2.0.3 |
| scipy | 1.10.1 |
| torch | 1.13.0+cu117 |
| torchvision | 0.14.0+cu117 |
| scikit-learn | 1.3.2 |
| ncps | 1.0.1 |
| matplotlib | 3.7.2 |
| h5py | 3.11.0 |
| opencv-python-headless | 4.10.0.84 |
| PyYAML | 6.0.3 |
| pillow | 10.2.0 |
| pyproj | 2.6.1.post1 |
| rosbags | 0.9.23 |
| filterpy | 1.4.5 |
| numba | 0.58.1 |
| pytest | 7.4.4 |
| tqdm | 4.66.2 |
| joblib | 1.4.2 |
| threadpoolctl | 3.5.0 |
| requests | 2.31.0 |
| packaging | 23.2 |


## Option A — Existing validated environment

In PyCharm, select the existing Python 3.8.19 environment that was used for the detached run. On the original machine it was named `pytorch`; the environment name is not a requirement. From the terminal at the repository root:

```powershell
python --version
python -c "import torch, numpy, pandas, scipy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, pandas.__version__, scipy.__version__)"
python -m pip check
python reproduce.py --list
```

Then follow [REPRODUCE.md](REPRODUCE.md). Do not upgrade the original working environment merely to run the package.

## Option B — Proposed clean Windows/CUDA environment (not yet validated)

If an equivalent existing environment is unavailable, create a separate one with Conda. The following is a proposed setup for compatible NVIDIA hardware and drivers, not a tested fresh installation.

```powershell
conda create --name pmegsd-replay python=3.8.19 pip
conda activate pmegsd-replay
python -m pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements-replay.txt
python -m pip check
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python reproduce.py --list
```

The referenced CUDA 11.7 PyTorch wheels are documented in the [official previous-version installation guide](https://pytorch.org/get-started/previous-versions/). Installation depends on supported wheel availability and a compatible driver. Python 3.8 and this PyTorch build are legacy versions, preserved here for reproducibility rather than recommended for general new development. The earlier `requirements.lock` is retained historical source; it is not the command used for this proposed setup. If installation fails, restore the known working environment or resolve and document the dependency issue rather than changing the recorded versions silently.

CPU-only and other operating systems have not been verified. `--device cpu` selects the device for the standard/matched baseline suite; other engines preserve their historical selection rules. A successful package installation is not numerical reproduction: run the input-integrity check and registered suite(s), then compare logged outputs. No full raw-data training, clean dependency installation or cross-platform equivalence is claimed by the detached run.
