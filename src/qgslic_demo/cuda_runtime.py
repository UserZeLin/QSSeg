"""NVRTC window-kernel loader; the caller retains a fallback without NVRTC."""
import ctypes as C
import os,sys
from pathlib import Path
import torch

class Module:
    def __init__(self,source):
        if os.name!='nt':raise RuntimeError('Optional NVRTC loader is validated on Windows; use the portable FFT fallback')
        version=(torch.version.cuda or '').replace('.','')
        roots=[Path(sys.prefix)/'bin',Path(torch.__file__).resolve().parent/'lib']
        libraries=[(root,lib,root/f'nvrtc-builtins64_{version}.dll') for root in roots
            for lib in root.glob('nvrtc64_*_0.dll') if (root/f'nvrtc-builtins64_{version}.dll').exists()]
        if not libraries:raise RuntimeError('Matching NVRTC and builtins DLLs are unavailable')
        self.directory,library,builtins=libraries[0]
        self.dll_handle=os.add_dll_directory(str(self.directory))
        # Preloading is needed by NVRTC on some Windows/Conda installations.
        self.builtins=C.CDLL(str(builtins))
        self.nvrtc=C.CDLL(str(library))
        self.driver=C.WinDLL('nvcuda.dll')
        self.driver.cuModuleLoadData.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
        self.driver.cuModuleGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        self.driver.cuLaunchKernel.argtypes=[C.c_void_p,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p]
        self.nvrtc.nvrtcCreateProgram.argtypes=[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]
        self.nvrtc.nvrtcCompileProgram.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)]
        for name in ['nvrtcGetPTXSize','nvrtcGetProgramLogSize']:
            getattr(self.nvrtc,name).argtypes=[C.c_void_p,C.POINTER(C.c_size_t)]
        for name in ['nvrtcGetPTX','nvrtcGetProgramLog']:
            getattr(self.nvrtc,name).argtypes=[C.c_void_p,C.c_void_p]
        self.nvrtc.nvrtcDestroyProgram.argtypes=[C.POINTER(C.c_void_p)]
        torch.cuda.init();self.context_tensor=torch.empty(1,device='cuda');program=C.c_void_p()
        self._check(self.nvrtc.nvrtcCreateProgram(C.byref(program),source.encode(),b'qgslic.cu',0,None,None),'create')
        major,minor=torch.cuda.get_device_capability()
        options=[f'--gpu-architecture=compute_{major}{minor}'.encode(),b'--std=c++11',b'--fmad=false']
        option_array=(C.c_char_p*len(options))(*options)
        result=self.nvrtc.nvrtcCompileProgram(program,len(options),option_array)
        if result:
            size=C.c_size_t();self.nvrtc.nvrtcGetProgramLogSize(program,C.byref(size));log=C.create_string_buffer(size.value)
            self.nvrtc.nvrtcGetProgramLog(program,log)
            raise RuntimeError('NVRTC '+log.value.decode(errors='replace'))
        size=C.c_size_t();self._check(self.nvrtc.nvrtcGetPTXSize(program,C.byref(size)),'PTX size')
        ptx=C.create_string_buffer(size.value);self._check(self.nvrtc.nvrtcGetPTX(program,ptx),'PTX')
        self.nvrtc.nvrtcDestroyProgram(C.byref(program));self.handle=C.c_void_p();self.functions={}
        self._check(self.driver.cuModuleLoadData(C.byref(self.handle),ptx),'module')

    @staticmethod
    def _check(status,label):
        if status:raise RuntimeError(f'CUDA {label} failed: {status}')

    def launch(self,name,n,*args,block=256):
        if name not in self.functions:
            f=C.c_void_p();self._check(self.driver.cuModuleGetFunction(C.byref(f),self.handle,name.encode()),'function '+name)
            self.functions[name]=f
        values=[C.c_void_p(x.data_ptr()) if isinstance(x,torch.Tensor) else x for x in args]
        parameters=(C.c_void_p*len(values))(*[C.cast(C.byref(x),C.c_void_p) for x in values])
        self._check(self.driver.cuLaunchKernel(self.functions[name],(n+block-1)//block,1,1,block,1,1,0,
            C.c_void_p(torch.cuda.current_stream().cuda_stream),parameters,None),'launch '+name)

