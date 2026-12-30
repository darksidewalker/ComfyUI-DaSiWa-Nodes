"""One local GGUF request in a process of its own.

llama.cpp runs native code: when it runs out of GPU memory while it encodes a picture it can crash with a segmentation fault, which no
`except` catches. Loaded inside ComfyUI that ended the whole server; here it ends only this process. Leaving the process also frees
the model's GPU and system memory completely.

Protocol: one JSON line on stdin (`path`, `mmproj`, `messages`, `n_ctx`, `n_gpu_layers`, `n_threads`, `chat_format`, `sampling`),
JSON lines on stdout: `{"stage": ...}`, `{"text": ...}` pieces, then `{"done": true}` or `{"error": ...}`. Stdin stays open as long as
the parent lives; when it closes, the worker leaves.

Run as a script, so nothing here may import from the pack or from ComfyUI. `open_llama` is also what the in-process nodes load with.
"""
import json
import os
import sys


def open_llama(path, mmproj="", n_ctx=4096, n_gpu_layers=-1, n_threads=0, chat_format=""):
    """The model, with its picture reader when `mmproj` names one."""
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise ImportError(
            "GGUF loading requires llama-cpp-python. Install a CUDA-enabled build in the ComfyUI environment."
        ) from exc
    kwargs = {"model_path": path, "n_ctx": n_ctx, "n_gpu_layers": n_gpu_layers, "verbose": False}
    if n_threads > 0:
        kwargs["n_threads"] = n_threads
    if chat_format:
        kwargs["chat_format"] = chat_format
    if mmproj:
        try:
            from llama_cpp.llama_chat_format import MTMDChatHandler
        except ImportError as exc:
            raise ImportError(
                "GGUF vision needs llama-cpp-python 0.3.26 or newer. Update it in the ComfyUI environment."
            ) from exc
        kwargs["chat_handler"] = MTMDChatHandler(clip_model_path=mmproj, verbose=False)
        try:
            # mtmd logs through its own hook, not llama.cpp's, and prints the
            # whole prompt on every image. Route it through llama-cpp-python's
            # filtered logger so verbose=False keeps the console quiet.
            import ctypes
            from llama_cpp import mtmd_cpp
            from llama_cpp._logger import llama_log_callback
            mtmd_cpp.mtmd_log_set(llama_log_callback, ctypes.c_void_p(0))
            mtmd_cpp.mtmd_helper_log_set(llama_log_callback, ctypes.c_void_p(0))
        except Exception:
            pass
    return Llama(**kwargs)


def _nvidia_bin_dirs(roots):
    """NVIDIA CUDA runtime DLL directories under the given site-packages roots.

    The cu12/cu13 wheels place them at nvidia/<cu>/bin and nvidia/<cu>/bin/<arch>;
    glob both so the layout a wheel actually used is found without hardcoding it.
    """
    import glob
    dirs = []
    for root in roots:
        for pat in (os.path.join(root, "nvidia", "*", "bin"),
                    os.path.join(root, "nvidia", "*", "bin", "*")):
            dirs.extend(d for d in glob.glob(pat) if os.path.isdir(d))
    return dirs


def _cuda_dll_dirs():
    """This environment's NVIDIA CUDA DLL dirs, for the Windows GPU offload.

    Windows only and only when the dirs exist: Linux/AMD/CPU keep their own DLL
    resolution (rpath / LD_LIBRARY_PATH), and a missing dir is simply skipped.
    """
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return []
    roots = []
    try:
        import site
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))
    return _nvidia_bin_dirs(roots)


def _leave_with_parent():
    """The parent keeps stdin open; its end (also a crash) must not leave a loaded model behind."""
    import threading

    def wait():
        try:
            sys.stdin.buffer.read()
        finally:
            os._exit(1)
    threading.Thread(target=wait, daemon=True).start()


def main():
    # Native libraries may print to fd 1 even with verbose=False; keep stdout for the protocol.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)

    def say(**message):
        protocol.write(json.dumps(message) + "\n")
        protocol.flush()

    try:
        request = json.loads(sys.stdin.buffer.readline())
        _leave_with_parent()
        # Python put this file's folder first on the path; the pack's modules must not shadow a library's.
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]
        if os.name == "nt":
            try:
                import torch  # noqa: F401 - the CUDA wheel finds its runtime DLLs only after torch loaded them
            except ImportError:
                pass
            for d in _cuda_dll_dirs():
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
        say(stage="load")
        model = open_llama(request["path"], request.get("mmproj") or "", request["n_ctx"], request["n_gpu_layers"],
                           request["n_threads"], request["chat_format"])
        say(stage="pictures" if request.get("mmproj") else "write")
        for chunk in model.create_chat_completion(messages=request["messages"], stream=True, **request["sampling"]):
            text = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
            if text:
                say(text=text)
        say(done=True)
    except BaseException as exc:
        say(error=str(exc), type=type(exc).__name__, winerror=getattr(exc, "winerror", None))
    # The process end frees everything at once; a tidy interpreter shutdown could still crash in native destructors.
    os._exit(0)


if __name__ == "__main__":
    main()
