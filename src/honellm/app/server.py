"""Find the model file and the llama.cpp server, start and stop the server, and stream answers from it."""

import http.client
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import tomllib
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from honellm.generate import GREEDY
from honellm.prompts import MAX_NEW_TOKENS

CONFIG = Path("~/.config/honellm/config.toml")
MODEL_ENV, SERVER_ENV = "HONELLM_MODEL", "HONELLM_SERVER"
CONTEXT = 4096
# The settings the model file was checked with. One slot and no prompt cache keep the memory flat.
FLAGS = ["-c", str(CONTEXT), "--parallel", "1", "--cache-ram", "0", "--jinja"]
REQUEST = {"max_tokens": MAX_NEW_TOKENS, "temperature": GREEDY["temperature"],
           "repeat_penalty": GREEDY["repetition_penalty"], "cache_prompt": False,
           "chat_template_kwargs": {"enable_thinking": False},
           "stream": True, "stream_options": {"include_usage": True}}  # fmt: skip


class Setup(RuntimeError):
    """Something is missing or does not start. The message is written for the user."""


class ServerError(RuntimeError):
    """The server refused or broke off an answer. The message is written for the user."""


class Cancelled(Exception):
    """The user stopped the answer."""


@dataclass
class Piece:
    """The answer so far. `finish` is set on the last one."""

    text: str
    tokens: int
    finish: str | None = None
    speed: float | None = None  # tokens per second, measured by the server


def configured(name: str, given: str | None, env: str) -> str | None:
    """A setting from the option, else the environment, else the config file."""
    if given or os.environ.get(env):
        return given or os.environ[env]
    path = CONFIG.expanduser()
    if not path.exists():
        return None
    try:
        return tomllib.loads(path.read_text()).get(name)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise Setup(f"The config file {CONFIG} cannot be read: {e}") from None


def _how(name: str, option: str, env: str) -> str:
    return (f"Give its path in one of these ways:\n\n  honellm {option} PATH\n  export {env}=PATH\n"
            f'  {name} = "PATH"\n    as a line in {CONFIG}')  # fmt: skip


def find_model(given: str | None = None) -> Path:
    how = _how("model", "--model", MODEL_ENV)
    name = configured("model", given, MODEL_ENV)
    if not name:
        raise Setup(f"No model file is set. HoneLLM needs its model as a GGUF file.\n\n{how}")
    path = Path(name).expanduser()
    if not path.is_file():
        raise Setup(f"There is no model file at this path:\n\n  {name}\n\n{how}")
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise Setup(f"This file is not a GGUF model:\n\n  {name}\n\n{how}")
    return path


def find_server(given: str | None = None) -> Path:
    how = _how("server", "--server", SERVER_ENV)
    name = configured("server", given, SERVER_ENV) or shutil.which("llama-server")
    if not name:
        raise Setup(f"The llama.cpp server (llama-server) was not found.\n\n{how}\n\n"
                    "Or start one yourself and use --server-url.")  # fmt: skip
    path = Path(name).expanduser()
    if not (path.is_file() and os.access(path, os.X_OK)):
        raise Setup(f"There is no llama.cpp server program at this path:\n\n  {name}\n\n{how}")
    return path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    """Talks to a llama.cpp server. One answer at a time."""

    def __init__(self, url: str):
        parts = urlsplit(url if "//" in url else f"http://{url}")
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise Setup(f"This is not a server address: {url}\n\nIt looks like http://127.0.0.1:8080")
        self.host = parts.netloc.rpartition("@")[2]
        self.path = parts.path.rstrip("/")
        self.kind = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self._socket: socket.socket | None = None
        self._lock = threading.Lock()
        self._cancelled = False

    def get(self, path: str) -> dict:
        connection = self.kind(self.host, timeout=3)
        try:
            connection.request("GET", self.path + path)
            response = connection.getresponse()
            body = response.read()
            if response.status != 200:
                raise OSError(f"status {response.status}")
            return json.loads(body)
        finally:
            connection.close()

    def ready(self) -> bool:
        try:
            self.get("/health")
        except (OSError, http.client.HTTPException, ValueError):
            return False
        return True

    def model(self) -> str:
        """The name of the model the server has loaded."""
        try:
            return Path(self.get("/v1/models")["data"][0]["id"]).name
        except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError):
            return "unknown model"

    def stream(self, chat: list[dict]) -> Iterator[Piece]:
        """The answer as it grows. Raises Cancelled after `cancel`, ServerError if something breaks."""
        connection = self.kind(self.host, timeout=600)
        self._cancelled = False
        try:
            connection.connect()
            with self._lock:
                self._socket = connection.sock
            yield from self._read(connection, chat)
        except (OSError, http.client.HTTPException, ValueError) as e:
            if self._cancelled:
                raise Cancelled from None
            raise ServerError(f"The connection to the model server broke off ({type(e).__name__}).") from e
        finally:
            with self._lock:
                self._socket = None
            connection.close()

    def _read(self, connection, chat):
        body = json.dumps({"messages": chat, **REQUEST})
        connection.request("POST", self.path + "/v1/chat/completions", body,
                           {"Content-Type": "application/json"})  # fmt: skip
        response = connection.getresponse()
        if response.status != 200:
            raise ServerError(_refusal(response.status, response.read()))
        text, tokens, finish = "", 0, None
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            data = json.loads(line[6:])
            if "error" in data:
                raise ServerError(_refusal(500, line[6:]))
            for choice in data.get("choices", []):
                added = choice.get("delta", {}).get("content") or ""
                finish = choice.get("finish_reason") or finish
                if added:
                    text, tokens = text + added, tokens + 1
                    yield Piece(text, tokens)
            if usage := data.get("usage"):
                tokens = usage.get("completion_tokens", tokens)
                speed = data.get("timings", {}).get("predicted_per_second")
                yield Piece(text, tokens, finish or "stop", speed)
                return
        if self._cancelled:
            raise Cancelled
        raise ServerError("The model server stopped in the middle of the answer.")

    def cancel(self) -> None:
        """Stop the running answer from another thread. The server notices and stops writing."""
        with self._lock:
            self._cancelled = True
            if self._socket is not None:
                with suppress(OSError):
                    self._socket.shutdown(socket.SHUT_RDWR)


def _refusal(status: int, body: bytes) -> str:
    try:
        error = json.loads(body)["error"]
        kind, message = error.get("type", ""), error.get("message", "")
    except (ValueError, LookupError, AttributeError, TypeError):
        kind, message = "", ""
    if "context" in kind or "context size" in message:
        return f"The task is too long for the model. Together with the answer it can hold {CONTEXT} tokens."
    return f"The model server answered with an error ({status}). {message[:200]}".strip()


class Server(Client):
    """A llama.cpp server that belongs to this app: started here, and stopped with it."""

    def __init__(self, program: Path, model: Path, gpu_layers: int = 0):
        port = free_port()
        super().__init__(f"http://127.0.0.1:{port}")
        self.file = model
        self.command = [str(program), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), *FLAGS,
                        "-ngl", str(gpu_layers)]  # fmt: skip
        self.process: subprocess.Popen | None = None
        self.log = None

    def start(self, seconds: float = 180) -> None:
        """Start the program and wait until the model is loaded."""
        self.log = tempfile.TemporaryFile()  # noqa: SIM115  open as long as the server runs
        try:
            self.process = subprocess.Popen(self.command, stdin=subprocess.DEVNULL,
                                            stdout=self.log, stderr=self.log)  # fmt: skip
        except OSError as e:
            raise Setup(f"The llama.cpp server could not be started: {e.strerror}") from None
        end = time.monotonic() + seconds
        while not self.ready():
            if self.process.poll() is not None:
                raise Setup(f"The llama.cpp server stopped while loading the model.\n\n{self.last_words()}")
            if time.monotonic() > end:
                self.stop()
                raise Setup(f"The model was not loaded within {seconds:.0f} seconds.")
            time.sleep(0.1)

    def last_words(self, lines: int = 4) -> str:
        """The end of the server's log, for an error message."""
        size = self.log.seek(0, os.SEEK_END)
        self.log.seek(max(0, size - 4000))
        said = self.log.read().decode(errors="replace").splitlines()
        return "\n".join(line[:160] for line in said if line.strip())[-160 * lines :]

    def model(self) -> str:
        return self.file.name

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
