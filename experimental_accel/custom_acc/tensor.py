import ctypes
import os
import torch
import numpy as np

# Load the shared library
_LIB_PATH = os.path.join(os.path.dirname(__file__), "..", "build", "libcustom_acc_core.so")
if not os.path.exists(_LIB_PATH):
    raise FileNotFoundError(f"OpenCL Shared Library not found at {_LIB_PATH}")

_lib = ctypes.CDLL(_LIB_PATH)

# Define generic C function signatures
_lib.ztensor_create.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
_lib.ztensor_create.restype = ctypes.c_void_p

_lib.ztensor_delete.argtypes = [ctypes.c_void_p]

_lib.ztensor_to_device.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
_lib.ztensor_to_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]

_lib.ztensor_matmul.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.ztensor_matmul.restype = ctypes.c_void_p

_lib.ztensor_get_shape.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]


class Tensor:
    def __init__(self, data=None, shape=None, _handle=None):
        """
        Create a persistent GPU Tensor.
        Args:
            data (torch.Tensor or np.ndarray): Initial data to transfer to GPU.
            shape (tuple): Shape to create empty tensor (if data is None).
            _handle: Internal use for wrapping existing C++ pointer.
        """
        if _handle:
            self._handle = _handle
            self.shape = self._get_shape_from_handle()
        elif data is not None:
            if isinstance(data, torch.Tensor):
                data = data.detach().cpu().float().numpy()
            elif isinstance(data, list):
                data = np.array(data, dtype=np.float32)
            
            data = data.astype(np.float32)
            if not data.flags['C_CONTIGUOUS']:
                data = np.ascontiguousarray(data)
                
            self.shape = data.shape
            self._handle = self._create_handle(self.shape)
            self._to_device(data)
        elif shape is not None:
            self.shape = shape
            self._handle = self._create_handle(shape)
        else:
            raise ValueError("Must provide either data, shape, or _handle")

    def _create_handle(self, shape):
        c_shape = (ctypes.c_int * len(shape))(*shape)
        return _lib.ztensor_create(c_shape, len(shape))

    def _get_shape_from_handle(self):
        # We assume max dims 8 for simplicity or just query 2 for matmul
        # But we need to know ndim. For now, since we only support 2D matmul, let's assume 2D or store it.
        # Actually I added ztensor_get_shape, but I need to know buffer size.
        # Let's hack: The C++ side returns shape vector copy but interface takes int* buffer.
        # Let's assume 2D for this demo.
        c_shape = (ctypes.c_int * 2)()
        _lib.ztensor_get_shape(self._handle, c_shape)
        return tuple(c_shape)

    def _to_device(self, data):
        data_p = data.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _lib.ztensor_to_device(self._handle, data_p)

    def cpu(self):
        """Returns a numpy array with data from GPU."""
        numel = int(np.prod(self.shape))
        data = np.empty(numel, dtype=np.float32)
        data_p = data.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _lib.ztensor_to_host(self._handle, data_p)
        return data.reshape(self.shape)

    def numpy(self):
        return self.cpu()
        
    def torch(self):
        return torch.from_numpy(self.cpu())

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            raise TypeError("Operands must be custom_acc.Tensor")
        
        # Check K dimension match handled in C++ but good to fail fast here
        if self.shape[1] != other.shape[0]:
            raise ValueError(f"Shape mismatch: {self.shape} vs {other.shape}")
            
        res_handle = _lib.ztensor_matmul(self._handle, other._handle)
        if not res_handle:
            raise RuntimeError("Matrix multiplication failed (check dimensions or memory)")
            
        return Tensor(_handle=res_handle)

    def __del__(self):
        if hasattr(self, '_handle') and self._handle:
            _lib.ztensor_delete(self._handle)
            self._handle = None
