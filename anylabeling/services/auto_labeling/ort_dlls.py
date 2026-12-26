"""Make CUDA/cuDNN DLLs from NVIDIA pip wheels visible to onnxruntime-gpu.

onnxruntime-gpu needs CUDA 12 and cuDNN 9. When these come from pip
packages (nvidia-cublas-cu12, nvidia-cudnn-cu12, ...) rather than a system
CUDA toolkit, the DLLs are not on PATH, and CUDAExecutionProvider fails
with errors such as "cublasLt64_12.dll which is missing".
``onnxruntime.preload_dlls()`` (onnxruntime >= 1.21) loads them from the
site-packages ``nvidia`` folder. Call it before creating any session.
"""

_done = False


def preload_onnxruntime_dlls() -> None:
    global _done
    if _done:
        return
    _done = True
    try:
        import onnxruntime as ort
    except Exception:
        return
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return
    _add_nvidia_dll_dirs()
    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        return
    try:
        preload()
    except Exception:
        # Fall back to whatever CUDA/cuDNN is on PATH.
        pass


def _add_nvidia_dll_dirs() -> None:
    """Put site-packages/nvidia/*/bin on the DLL search path (Windows).

    cuDNN 9 loads its sub-libraries (cudnn_engines_*64_9.dll, ...) by name
    at run time, so preloading the main DLLs is not enough.
    """
    import os
    import sys

    if sys.platform != "win32":
        return
    try:
        import nvidia
    except Exception:
        return
    roots = list(getattr(nvidia, "__path__", []))
    dirs = []
    for root in roots:
        try:
            names = os.listdir(root)
        except OSError:
            continue
        for name in names:
            bin_dir = os.path.join(root, name, "bin")
            if os.path.isdir(bin_dir):
                dirs.append(bin_dir)
    if not dirs:
        return
    for d in dirs:
        try:
            os.add_dll_directory(d)
        except OSError:
            pass
    os.environ["PATH"] = os.pathsep.join(
        dirs + [os.environ.get("PATH", "")]
    )
