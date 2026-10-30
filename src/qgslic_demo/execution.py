"""Warm compilation and run independent native crops with bounded concurrency."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

def warmup(backend='auto'):
    from .acceleration import resolve_backend,compiled_cleanup
    from .connected import _grow
    backend=resolve_backend(backend)
    if backend=='cuda':
        from .cuda_windows import compiled_module
        compiled_module()
    feat=np.zeros((2,2,3),np.float32);edge=np.zeros((2,2),np.float32)
    _grow(feat,edge,np.array([0],np.int64),np.array([[0.,0.,0.,0.,0.,1.]],np.float64),20.,.5)
    compiled_cleanup(np.zeros((2,2),np.int32),feat,25)
    return backend

def ordered_map(function,items,workers=1):
    if not 1<=workers<=6:raise ValueError('workers must be between1 and6')
    if workers==1:return [function(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:return list(pool.map(function,items))
