import ctypes
import os

import subprocess

import numpy as np

folder = os.path.dirname(os.path.abspath(__file__))
library_path = os.path.join(folder, "libpreprocess.so")

if not os.path.exists(library_path):
    subprocess.run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", "-o", library_path,
                    os.path.join(folder, "preprocess.c")], check=True)

library = ctypes.CDLL(library_path)


def normalize(images, threads=1):
    """images: uint8 array (N, H, W, C). Returns float32 array (N, C, H, W) in [-1, 1]."""
    images = np.ascontiguousarray(images)
    n, h, w, c = images.shape
    out = np.empty((n, c, h, w), dtype=np.float32)
    library.normalize(images.ctypes.data_as(ctypes.c_void_p),
                      out.ctypes.data_as(ctypes.c_void_p),
                      ctypes.c_long(n), ctypes.c_long(h * w), ctypes.c_long(c),
                      ctypes.c_int(threads))
    return out
