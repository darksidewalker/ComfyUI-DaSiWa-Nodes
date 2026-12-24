"""A local GGUF runs in its own process: the real worker script against a stand-in llama_cpp, including a real native crash."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nodes import llm_backends as backends

FAKE = '''
import ctypes, json, os, sys, time
print("native library chatter on stdout")
os.write(1, b"more chatter\\n")
class Llama:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        if "noload" in kwargs["model_path"]:
            raise ValueError("Failed to create llama_context")
    def create_chat_completion(self, messages, stream, **sampling):
        what = os.path.basename(self.kwargs["model_path"])
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        if what == "segv.gguf":
            ctypes.string_at(0)
        if what == "decode.gguf":
            raise RuntimeError("Failed to evaluate chunk: error code 1")
        if what == "cpu.gguf":
            error = OSError("Windows Error 0xc000001d"); error.winerror = -1073741795; raise error
        if what == "windows.gguf":
            raise OSError("exception: access violation reading 0x0000000000000000")
        if what == "slow.gguf":
            open(os.environ["PID_FILE"], "w").write(str(os.getpid()))
            time.sleep(60)
        kwargs = {k: v for k, v in self.kwargs.items() if k != "chat_handler"}
        text = json.dumps({"kwargs": kwargs, "handler": self.kwargs.get("chat_handler"), "messages": messages, "sampling": sampling, "path0": sys.path[0]})
        for at in range(0, len(text), 50):
            yield {"choices": [{"delta": {"content": text[at:at + 50]}}]}
'''


@pytest.fixture(autouse=True)
def fake_llama(tmp_path, monkeypatch):
    package = tmp_path / "site" / "llama_cpp"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(FAKE)
    (package / "llama_chat_format.py").write_text("def MTMDChatHandler(**kwargs):\n    return kwargs\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "site"))
    monkeypatch.setenv("PID_FILE", str(tmp_path / "pid"))
    return tmp_path


def run(name, mmproj="", cancel=None, text="käse 猫"):
    return backends.run_gguf(
        {"model_path": name, "llama_mmproj_path": mmproj, "llama_n_ctx": 16384, "llama_n_gpu_layers": -1,
         "llama_n_threads": 0, "llama_chat_format": ""},
        [{"role": "user", "content": text}], {"temperature": 0.5, "top_p": 0.8, "max_tokens": 9, "seed": 3}, cancel)


def test_answer_arrives_whole_with_the_request_unchanged_and_library_noise_kept_out():
    big = "猫" * 700_000  # nine pictures of base64 are larger than any pipe buffer
    got = json.loads(run("ok.gguf", mmproj="/m/ok.mmproj.gguf", text=big))
    assert got["messages"] == [{"role": "user", "content": big}]
    assert got["kwargs"] == {"model_path": "ok.gguf", "n_ctx": 16384, "n_gpu_layers": -1, "verbose": False}
    assert got["handler"] == {"clip_model_path": "/m/ok.mmproj.gguf", "verbose": False}
    assert got["sampling"] == {"temperature": 0.5, "top_p": 0.8, "max_tokens": 9, "seed": 3}
    # The pack's folder is off the path, so its modules cannot shadow a library's.
    assert os.path.abspath(got["path0"]) != os.path.dirname(backends._GGUF_WORKER)
    assert json.loads(run("ok.gguf"))["handler"] is None


def test_a_segmentation_fault_ends_only_the_worker_and_says_what_to_do():
    with pytest.raises(backends.ForgeError) as error:
        run("segv.gguf", mmproj="/m/p.gguf")
    assert error.value.code == "backend"
    assert "reading the pictures" in error.value.message and "ComfyUI keeps running" in error.value.message
    assert "see the pictures" in error.value.message
    with pytest.raises(backends.ForgeError) as error:
        run("segv.gguf")
    assert "pictures" not in error.value.message
    assert json.loads(run("ok.gguf"))  # and the next request works


def test_errors_keep_their_wording_for_the_existing_explanations():
    with pytest.raises(RuntimeError) as error:
        run("decode.gguf")
    assert backends.local_context_error(error.value, 16384, 3).code == "too_long"
    with pytest.raises(RuntimeError) as error:
        run("noload.gguf")
    assert backends.local_context_error(error.value, 16384, 3).code == "memory"
    with pytest.raises(OSError) as error:
        run("cpu.gguf")
    assert backends.llama_cpu_unsupported(error.value) == backends.LLAMA_CPU_UNSUPPORTED
    with pytest.raises(backends.ForgeError) as error:
        run("windows.gguf")
    assert "crashed" in error.value.message


def gone(pid):
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True


@pytest.mark.skipif(os.name == "nt", reason="signal 0 probe")
def test_cancel_ends_the_process_at_once(fake_llama):
    cancel = threading.Event()
    pid_file = fake_llama / "pid"

    def press():
        while not (pid_file.exists() and pid_file.read_text()):
            time.sleep(0.05)
        cancel.set()
    threading.Thread(target=press, daemon=True).start()
    started = time.time()
    with pytest.raises(backends.ForgeError) as error:
        run("slow.gguf", cancel=cancel)
    assert error.value.code == "cancelled" and time.time() - started < 20
    assert gone(int(pid_file.read_text()))


@pytest.mark.skipif(os.name == "nt", reason="signal 0 probe")
def test_the_worker_leaves_when_comfyui_dies(fake_llama):
    import subprocess
    request = {"path": "slow.gguf", "messages": [], "n_ctx": 1, "n_gpu_layers": 0, "n_threads": 0, "chat_format": "", "sampling": {}}
    worker = subprocess.Popen([sys.executable, "-u", backends._GGUF_WORKER], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    worker.stdin.write(json.dumps(request).encode() + b"\n")
    worker.stdin.flush()
    while not (fake_llama / "pid").exists():
        time.sleep(0.05)
    worker.stdin.close()  # what the operating system does when the parent is gone
    assert worker.wait(timeout=10) == 1
