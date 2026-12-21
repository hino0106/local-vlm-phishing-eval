"""Run Qwen3.8-27B on an offline local llama.cpp process."""

import atexit
import base64
import ctypes
import io
import json
import os
import secrets
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from src.common import run_path
from src.fetch import GGUF_MODEL, GGUF_REPO, GGUF_VISION

RUNTIME = "b13406"


class NvmlMemory(ctypes.Structure):
    _fields_ = [(field, ctypes.c_ulonglong) for field in ("total", "free", "used")]


class GgufQwen:
    def __init__(self, model_path, settings, parallel=1, backend="vulkan"):
        suffix = "-cuda" if backend == "cuda" else ""
        device_prefix = "CUDA" if backend == "cuda" else "Vulkan"
        runtime = Path(f"data/llama-{RUNTIME}{suffix}/llama-server.exe").resolve(strict=True)
        devices = subprocess.run([str(runtime), "--list-devices"], check=True, capture_output=True,
                                 text=True, creationflags=subprocess.CREATE_NO_WINDOW)
        nvidia = [line.strip().split(":", 1)[0] for line in (devices.stdout + devices.stderr).splitlines()
                  if line.strip().startswith(device_prefix) and "NVIDIA" in line]
        if not nvidia:
            raise RuntimeError(f"No NVIDIA {device_prefix} device is visible to llama.cpp")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.token = secrets.token_hex(24)
        self.http = build_opener(ProxyHandler({}))
        self.settings = settings
        self.memory = None
        self.device = ctypes.c_void_p()
        try:
            nvml = ctypes.WinDLL(str(Path(os.environ["WINDIR"]) / "System32" / "nvml.dll"))
            if nvml.nvmlInit_v2() == 0 and nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.device)) == 0:
                self.memory = nvml
        except (OSError, AttributeError, KeyError):
            pass
        budget = settings.get("reasoning_budget", 0)
        thinking_args = ["--reasoning", "on" if budget else "off", "--chat-template-kwargs",
                         json.dumps({"enable_thinking": bool(budget)})]
        if budget:
            thinking_args.extend(["--reasoning-budget", str(budget), "--reasoning-format", "deepseek"])
        log_suffix = ""
        if "vision_variant" in settings:
            log_suffix = f"-vision-{settings['vision_variant']}"
        elif "url_variant" in settings:
            log_suffix = f"-url-{settings['url_variant']}"
        log_path = run_path("logs", f"llama-27b{suffix}{log_suffix}.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as log:
            self.server = subprocess.Popen(
                [str(runtime), "--offline", "--no-webui", "--host", "127.0.0.1", "--port", str(port),
                 "--api-key", self.token, "--no-chat-input-special",
                 "-m", str((model_path / GGUF_MODEL).resolve(strict=True)),
                 "--mmproj", str((model_path / GGUF_VISION).resolve(strict=True)),
                 "--device", nvidia[0], "--gpu-layers", "all", "--ctx-size", str(4096 * parallel),
                 "--parallel", str(parallel), *thinking_args],
                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        atexit.register(self.close)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and self.server.poll() is None:
            try:
                if self.request("/health", timeout=2).get("status") == "ok":
                    self.runtime = {"engine": "llama.cpp", "build": RUNTIME, "backend": device_prefix,
                                    "model_repo": GGUF_REPO, "quantization": "Q4_K_M",
                                    "image_projector": "BF16", "context_size": 4096, "device": nvidia[0],
                                    "memory_measure": "device-wide NVML peak sampled every 100 ms"}
                    if parallel > 1:
                        self.runtime["parallel"] = parallel
                    if budget:
                        self.runtime.update(reasoning_budget=budget, reasoning_format="deepseek")
                    return
            except (URLError, TimeoutError):
                time.sleep(.4)
        self.close()
        raise RuntimeError(f"llama.cpp could not load the model or bind the local port; inspect {log_path}")

    def close(self):
        if self.server.poll() is None:
            self.server.terminate()
            self.server.wait(timeout=10)

    def request(self, route, payload=None, timeout=240):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = Request(self.url + route, data, headers={"Content-Type": "application/json",
                                                        "Authorization": "Bearer " + self.token})
        with self.http.open(req, timeout=timeout) as response:
            return json.load(response)

    def predict(self, messages):
        start = time.perf_counter()
        messages = [dict(message) for message in messages]
        content = []
        for item in messages[-1]["content"]:
            if item["type"] == "text":
                content.append(item)
            else:
                buffer = io.BytesIO()
                item["image"].save(buffer, "PNG")
                url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
                content.append({"type": "image_url", "image_url": {"url": url}})
        messages[-1]["content"] = content
        peak = []
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                value = NvmlMemory()
                if self.memory.nvmlDeviceGetMemoryInfo(self.device, ctypes.byref(value)) == 0:
                    peak[:] = [max(peak[0] if peak else 0, value.used)]
                stop.wait(.1)

        thread = threading.Thread(target=sample, daemon=True) if self.memory else None
        if thread:
            thread.start()
        try:
            result = self.request("/v1/chat/completions", {
                "messages": messages, "temperature": 0, "max_tokens": self.settings["max_new_tokens"],
                "seed": self.settings["seed"], "cache_prompt": False, "stream": False,
            })
        finally:
            stop.set()
            if thread:
                thread.join()
        choice = result["choices"][0]
        message = choice["message"]
        prediction = (message.get("content"), time.perf_counter() - start,
                      peak[0] if peak else None, result["usage"]["completion_tokens"])
        if "url_variant" in self.settings or "vision_variant" in self.settings:
            reasoning_present = bool((message.get("reasoning_content") or "").strip())
            return (*prediction, choice.get("finish_reason"), reasoning_present)
        return prediction

    def predict_many(self, conversations):
        with ThreadPoolExecutor(max_workers=len(conversations)) as pool:
            requests = [pool.submit(self.predict, messages) for messages in conversations]
            results = []
            for request in requests:
                try:
                    results.append(request.result())
                except (RuntimeError, OSError, ValueError) as exc:
                    results.append(exc)
        return results
