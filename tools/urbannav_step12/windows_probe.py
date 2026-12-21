"""Numerical preflight. A runtime abort remains a real failed process."""
from pathlib import Path
import argparse
import importlib.metadata
import importlib.util
import json
import os
import sys

HERE=Path(__file__).resolve().parent


def windows_modules():
    if sys.platform!='win32':return dict(scope='Not a Windows process; DLL collision not reproduced here')
    import ctypes
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);psapi=ctypes.WinDLL('psapi',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE;handle=kernel.GetCurrentProcess()
    psapi.EnumProcessModules.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.HMODULE),wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
    psapi.EnumProcessModules.restype=wintypes.BOOL
    psapi.GetModuleFileNameExW.argtypes=[wintypes.HANDLE,wintypes.HMODULE,wintypes.LPWSTR,wintypes.DWORD]
    psapi.GetModuleFileNameExW.restype=wintypes.DWORD
    array=(wintypes.HMODULE*4096)();needed=wintypes.DWORD()
    if not psapi.EnumProcessModules(handle,array,ctypes.sizeof(array),ctypes.byref(needed)):return dict(error='Cannot enumerate loaded modules')
    paths=[]
    for module in array[:min(len(array),needed.value//ctypes.sizeof(wintypes.HMODULE))]:
        value=ctypes.create_unicode_buffer(32768)
        if psapi.GetModuleFileNameExW(handle,module,value,len(value)):
            name=Path(value.value).name.lower()
            if any(x in name for x in ('libiomp','libomp','libgomp','mkl','openblas')):paths.append(value.value)
    return dict(loaded_numeric_modules=sorted(set(paths)),inventory_only=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    versions={};locations={}
    for name in ('numpy','pandas','scipy','matplotlib','torch','mkl','mkl-service','intel-openmp','numexpr'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    for name in ('numpy','torch','pandas','scipy'):
        spec=importlib.util.find_spec(name);locations[name]=None if spec is None else spec.origin
    prelim=dict(python=sys.version,python_executable=sys.executable,platform=sys.platform,versions=versions,
        module_locations=locations,thread_environment={k:os.environ.get(k) for k in ('MKL_THREADING_LAYER','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','KMP_DUPLICATE_LIB_OK')})
    (a.output/'ENVIRONMENT_BEFORE_IMPORT.json').write_text(json.dumps(prelim,indent=2),encoding='utf-8')
    print('Environment recorded. Importing NumPy, pandas, SciPy and torch.',flush=True)
    import numpy as np
    import pandas as pd
    import scipy.linalg
    import torch
    if os.environ.get('KMP_DUPLICATE_LIB_OK','').strip().upper() in ('TRUE','1','YES'):
        raise RuntimeError('A numerical package enabled KMP_DUPLICATE_LIB_OK; use an isolated consistent environment')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(1);torch.manual_seed(712)
    x=np.random.default_rng(712).normal(size=(32,32));s=x.T@x+np.eye(32)
    covariance=np.cov(x.T);np.linalg.svd(covariance);np.linalg.eigh(covariance);np.linalg.solve(s,np.ones(32));scipy.linalg.cholesky(s)
    tx=torch.from_numpy(x);np.testing.assert_allclose((tx.T@tx).numpy(),x.T@x,rtol=1e-10,atol=1e-10)
    # Exercise BLAS again after torch has initialized its runtime.
    np.linalg.qr(x);np.cov(x);pd.DataFrame(x).cov()
    sys.path[:0]=[str(HERE/'runtime'),str(HERE/'runtime/proposed'),str(HERE/'runtime/third_party')]
    from baselines.networks import make_model
    for kind,width in (('MLP',32),('CFC',64)):
        model=make_model(kind,56,width,.1,32).eval()
        with torch.no_grad():value=model(torch.zeros(2,32,56),torch.ones(2,32))
        if value.shape!=(2,) or not torch.isfinite(value).all():raise RuntimeError('Neural runtime preflight failed: '+kind)
    fig,ax=plt.subplots(figsize=(2,1));ax.plot([0,1],[0,1]);fig.savefig(a.output/'PLOT_SMOKE_TEST.png');plt.close(fig)
    if os.environ.get('KMP_DUPLICATE_LIB_OK','').strip().upper() in ('TRUE','1','YES'):
        raise RuntimeError('Duplicate-runtime override became enabled during preflight')
    result=dict(passed=True,numpy_scipy_linalg=True,torch_matrix_agreement=True,source_MLP_CfC_forward=True,
        headless_plot=True,duplicate_runtime_override_enabled=False,platform=sys.platform,
        Windows_specific_collision_tested=(sys.platform=='win32'),module_inventory=windows_modules())
    (a.output/'PROBE_RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Numerical preflight passed; no detector fitting or benchmark results in this check.',flush=True)


if __name__=='__main__':main()
