"""Short-lived, authenticated loopback runtime with no persistent settings."""

import http.client
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import time


def executable(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() in {".cmd", ".bat"}:
        raise ValueError("Supply a trusted native llama-server executable")
    return path


def gguf(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected a GGUF file")
    with path.open("rb") as source:
        if source.read(4) != b"GGUF":
            raise ValueError("Invalid GGUF header")
    return path


def environment():
    return {k: v for k, v in os.environ.items() if not k.upper().startswith(("LLAMA_", "GGML_"))}


def arguments(config, port):
    cpu = config.device == "cpu"
    device = "none" if cpu else config.device
    if not cpu and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]*", device):
        raise ValueError("Use cpu or one device from llama-server --list-devices")
    args = [
        str(executable(config.server)),
        "--offline",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-m",
        str(gguf(config.model)),
        "-a",
        "local",
        "-c",
        str(config.context),
        "-np",
        "1",
        "-t",
        str(config.threads),
        "--device",
        device,
        "-ngl",
        "0" if cpu else "all",
        "--fit",
        "off",
        "--no-webui",
        "--no-agent",
        "--no-ui-mcp-proxy",
        "--no-slots",
        "--no-context-shift",
        "--no-warmup",
        "--cache-ram",
        "0",
    ]
    if cpu:
        args.append("--no-op-offload")
    if config.command == "search":
        return args + [
            "--embedding",
            "--pooling",
            config.pooling,
            "-ub",
            str(config.context),
            "-b",
            str(config.context),
        ]
    args.extend(["--jinja", "--reasoning", "off"])
    if config.command == "ocr":
        args.extend(["--mmproj", str(gguf(config.projector))])
        if cpu:
            args.append("--no-mmproj-offload")
    if config.command == "bench" and config.draft:
        args.extend(
            [
                "--spec-type",
                "draft-" + config.spec,
                "--spec-draft-model",
                str(gguf(config.draft)),
                "--spec-draft-n-max",
                str(config.depth),
                "--spec-draft-ngl",
                "0" if cpu else "all",
                "--spec-draft-device",
                device,
            ]
        )
    return args


class Local:
    def __init__(self, config):
        self.config = config
        self.child = None
        self.timings = []

    def request(self, route, payload=None, *, probe=False, timeout=180):
        if self.child.poll() is not None:
            raise RuntimeError("Server exited. Check build, device, memory and model.")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if not probe:
            headers["Authorization"] = "Bearer " + self.key
        body = None if payload is None else json.dumps(payload).encode()
        try:
            conn.request("GET" if body is None else "POST", route, body, headers)
            response = conn.getresponse()
            if probe:
                return response.status
            if response.status != 200:
                raise RuntimeError(f"Local server returned HTTP {response.status}")
            data = response.read(8_388_609)
            if len(data) > 8_388_608:
                raise ValueError("Response too large")
            return json.loads(data)
        finally:
            conn.close()

    def __enter__(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        args = arguments(self.config, self.port)
        self.key = secrets.token_urlsafe(32)
        start = time.monotonic()
        try:
            self.child = subprocess.Popen(
                args,
                cwd=Path(args[0]).parent,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=dict(environment(), LLAMA_API_KEY=self.key),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            while time.monotonic() - start < self.config.timeout:
                if self.child.poll() is not None:
                    raise RuntimeError("Startup failed. Check server flags, device and model.")
                try:
                    if self.request("/health", probe=True, timeout=1) == 200:
                        break
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(0.3)
            else:
                raise TimeoutError("Model load timed out")
            self.load = round(time.monotonic() - start, 3)
            endpoint = "embeddings" if self.config.command == "search" else "chat/completions"
            if (
                self.request("/v1/models", probe=True) != 401
                or self.request("/v1/" + endpoint, {}, probe=True) != 401
            ):
                raise RuntimeError("Refusing a server without required authentication")
            if [r["id"] for r in self.request("/v1/models")["data"]] != ["local"]:
                raise RuntimeError("Unexpected local server identity")
            return self
        except BaseException:
            self.close()
            raise

    def chat(self, messages, limit=350, *, structured=False, cache=True):
        payload = dict(
            model="local",
            messages=messages,
            max_tokens=limit,
            temperature=0,
            seed=81,
            stream=False,
            cache_prompt=cache,
            chat_template_kwargs=dict(enable_thinking=False, reasoning_effort="none"),
        )
        if structured:
            payload["response_format"] = {"type": "json_object"}
        start = time.monotonic()
        result = self.request("/v1/chat/completions", payload)
        choice = result["choices"][0]
        timing = result.get("timings", {})
        self.timings.append(
            dict(
                seconds=round(time.monotonic() - start, 3),
                cached=timing.get("cache_n"),
                tokens=result.get("usage", {}).get("completion_tokens"),
                tokens_per_second=timing.get("predicted_per_second"),
                finish=choice["finish_reason"],
            )
        )
        content = choice["message"]["content"]
        if not isinstance(content, str) or choice["finish_reason"] != "stop":
            raise ValueError("Incomplete response. Check context and output limits.")
        return content

    def embed(self, text):
        return self.request("/v1/embeddings", {"model": "local", "input": text})["data"][0][
            "embedding"
        ]

    def close(self):
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(8)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
        self.key = None

    def __exit__(self, *args):
        self.close()
