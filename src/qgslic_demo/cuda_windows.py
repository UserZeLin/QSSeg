"""Batch float64 gradient/FFT window preparation; no reference labels or caches."""
from pathlib import Path
import ctypes as C
import threading
import numpy as np
import torch
from .dispersion import WindowBank

_MODULE=None
_ERROR=None
_LOCK=threading.Lock()

def implementation():
    return 'nvrtc_cuda' if _MODULE is not None else 'numpy_prepare_torch_cuda_fft'

def compiled_module():
    global _MODULE,_ERROR
    with _LOCK:
        if _MODULE is None and _ERROR is None:
            try:
                from .cuda_runtime import Module
                _MODULE=Module(Path(__file__).with_name('window_prepare.cu').read_text(encoding='utf-8'))
            except (OSError,RuntimeError) as error:
                _ERROR=str(error)
    return _MODULE

def build_bank(gray,support,w,config,batch_size=4096):
    mod=compiled_module()
    if mod is None:return None
    stride=config['window_stride'];yy=np.arange(0,gray.shape[0]-w+1,stride);xx=np.arange(0,gray.shape[1]-w+1,stride)
    rows,cols=np.meshgrid(yy,xx,indexing='ij');rows=rows.ravel();cols=cols.ravel()
    integral=np.pad(np.cumsum(np.cumsum((~support).astype('int32'),axis=0),axis=1),((1,0),(1,0)))
    good=(integral[rows+w,cols+w]-integral[rows,cols+w]-integral[rows+w,cols]+integral[rows,cols])==0
    hann=np.outer(np.hanning(w),np.hanning(w));freq=np.fft.fftfreq(w);fy,fx=np.meshgrid(freq,freq,indexing='ij')
    angle=np.mod(np.arctan2(fy,fx),np.pi);orientation=np.minimum((angle/np.pi*8).astype('int32'),7)
    radial=np.clip(np.searchsorted(np.asarray(config['fft_radial_edges']),np.hypot(fx,fy)/np.sqrt(.5),side='right')-1,0,3)
    bins=torch.as_tensor((orientation*4+radial).ravel(),dtype=torch.int64,device='cuda')
    indices=np.flatnonzero(good).astype(np.int32);gray_gpu=torch.as_tensor(gray,device='cuda');hann_gpu=torch.as_tensor(hann,device='cuda')
    energy=torch.zeros(len(rows),dtype=torch.float64,device='cuda');gradient=torch.zeros((len(rows),9),dtype=torch.float64,device='cuda')
    frequency=np.zeros((len(rows),33));indices_gpu=torch.as_tensor(indices,device='cuda')
    denominator=float(w*w*np.sum(hann*hann));flat_energy=config['fft_flat_energy']
    with torch.inference_mode():
        for start in range(0,len(indices),batch_size):
            stop=min(start+batch_size,len(indices));count=stop-start
            patches=torch.empty((count,w,w),dtype=torch.float64,device='cuda')
            mod.launch('prepare_windows',count*256,gray_gpu,hann_gpu,indices_gpu[start:stop],patches,energy,gradient,
                C.c_int(count),C.c_int(gray.shape[1]),C.c_int(len(xx)),C.c_int(stride),C.c_int(w),C.c_double(config['gradient_flat_threshold']))
            spectrum=torch.fft.fft2(patches);power=torch.hypot(spectrum.real,spectrum.imag).square();power[:,0,0]=0;power/=denominator
            hist=torch.zeros((count,33),dtype=torch.float64,device='cuda')
            hist.scatter_add_(1,bins.expand(count,-1),power.flatten(1))
            flat=power.sum((1,2))<=flat_energy;hist[flat]=0;hist[flat,32]=flat_energy
            frequency[indices[start:stop]]=hist.cpu().numpy()
    shape=(len(yy),len(xx))
    return WindowBank(w,xx+(w-1)/2,yy+(w-1)/2,good.reshape(shape),energy.cpu().numpy().reshape(shape),
        gradient.cpu().numpy().reshape(*shape,9),frequency.reshape(*shape,33))
