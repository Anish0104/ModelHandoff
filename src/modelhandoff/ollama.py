"""Run the old model through Ollama on Kaggle's GPU, and stop if anything isn't as pinned.

Nothing here works outside Kaggle: `start` refuses, so no LLM can reach the laptop.
Model files live in /tmp, which is outside the notebook's saved output and the results.
"""

import atexit
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from modelhandoff import data, environment

FOLDER = Path("/tmp/ollama")
ADDRESS = "127.0.0.1:11434"  # this machine only
ZSTANDARD = "zstandard==0.26.0"  # opens Ollama's download
FREE_BYTES_NEEDED = 30_000_000_000
IDLE_GPU_MEGABYTES = 1000  # above this, something else is still using the GPU


@dataclass(frozen=True)
class Reply:
    text: str
    seconds: float  # from sending the question to having the whole answer
    prompt_tokens: int
    output_tokens: int


def check_placement(entry: dict, log: str, gpu_megabytes_used: int) -> dict:
    """Stop unless the whole model is on the GPU.

    Ollama's own figure isn't enough: when it can't read its memory log, it reports a full
    GPU anyway. So the GPU itself must also show the memory in use, and any "offloaded
    x/y layers" line in Ollama's log must say that all of them are there.
    """
    size, on_gpu = entry["size"], entry.get("size_vram", 0)
    layers = [(int(a), int(b)) for a, b in re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)]
    # A model may load a small helper too. The line with the most layers is the model itself.
    main = [pair for pair in layers if pair[1] == max(b for _, b in layers)][-1:]
    found = {
        "model_bytes": size, "bytes_on_gpu": on_gpu, "gpu_megabytes_used": gpu_megabytes_used,
        "layers_on_gpu": "/".join(map(str, main[0])) if main else "not logged",
    }
    if on_gpu == 0 or on_gpu < size:
        raise SystemExit(f"Stopped: Ollama put part of the model on the CPU: {found}")
    if main and main[0][0] < main[0][1]:
        raise SystemExit(f"Stopped: some layers are on the CPU: {found}")
    if gpu_megabytes_used * 1024**2 < on_gpu / 2:
        raise SystemExit(f"Stopped: Ollama says it uses the GPU, but the GPU looks empty: {found}")
    return found


def server_settings(folder: Path) -> dict[str, str]:
    """Everything the server can see. Kaggle's login and any other secret are left out."""
    kept = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES") if k in os.environ}
    return kept | {
        "HOME": str(folder),
        "OLLAMA_HOST": ADDRESS,
        "OLLAMA_MODELS": str(folder / "models"),
        "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_KEEP_ALIVE": "-1",
    }


def gpu_megabytes_used() -> int:
    return int(subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip())


def running_from(folder: Path, processes: Path = Path("/proc")) -> list[int]:
    """Processes whose program file is inside the folder. Only Linux lists them this way."""
    found = []
    for link in processes.glob("[0-9]*/exe"):
        try:
            if link.readlink().is_relative_to(folder):
                found.append(int(link.parent.name))
        except OSError:  # it ended while we looked, or it isn't ours to see
            continue
    return found


class Ollama:
    def __init__(self, settings: dict, folder: Path = FOLDER):
        self.settings = settings
        self.folder = folder
        self.log = folder / "server.log"
        self.log_start = 0  # where the loaded model's part of the log begins
        self.server: subprocess.Popen | None = None

    # ---------- setup ----------

    def install(self) -> Path:
        """Download the pinned build, check its hash and unpack it."""
        program = self.folder / "program/bin/ollama"
        if program.exists():
            return program
        self.folder.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.folder).free
        if free < FREE_BYTES_NEEDED:
            raise SystemExit(f"Stopped: only {free / 1e9:.0f} GB free in {self.folder}")
        archive = self.folder / "ollama.tar.zst"
        pinned = self.settings["ollama"]
        print("Downloading Ollama", pinned["version"], flush=True)
        urllib.request.urlretrieve(pinned["url"], archive)
        if data.sha256(archive.read_bytes()) != pinned["sha256"]:
            raise SystemExit("Stopped: the Ollama download does not match its expected hash")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", ZSTANDARD], check=True)
        unpack(archive, self.folder / "unpacking")
        (self.folder / "unpacking").replace(self.folder / "program")
        archive.unlink()
        return program

    def start(self) -> None:
        if environment.where() != "kaggle":
            raise SystemExit("Stopped: the old model runs only on Kaggle, never on this computer")
        program = self.install()
        self.free_gpu()
        with self.log.open("ab") as log:
            self.server = subprocess.Popen(
                [str(program), "serve"], env=server_settings(self.folder), stdout=log, stderr=log)
        atexit.register(self.stop)  # also when a later step stops with an error
        for _ in range(60):
            try:
                version = self.call("version", attempts=1)["version"]
                break
            except OSError:
                if self.server.poll() is not None:
                    break
                time.sleep(1)
        else:
            version = None
        if self.server.poll() is not None or version is None:
            raise SystemExit("Stopped: Ollama did not start.\n" + self.log.read_text(errors="replace")[-3000:])
        if version != self.settings["ollama"]["version"]:
            raise SystemExit(f"Stopped: Ollama is {version}, not {self.settings['ollama']['version']}")
        print("Ollama", version, "is running on this machine only")

    def stop(self) -> None:
        if self.server and self.server.poll() is None:
            self.server.terminate()
            try:
                self.server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.server.kill()

    def free_gpu(self, wait_seconds: int = 60) -> None:
        """Stop our Ollama, including one left behind by a cell that was interrupted.

        In a live session, stopping a cell can end our code but leave Ollama holding the GPU.
        """
        self.stop()
        program = self.folder.resolve() / "program"
        for number in (signal.SIGTERM, signal.SIGKILL):
            for process in running_from(program):
                print("Stopping an Ollama process that was left running:", process)
                try:
                    os.kill(process, number)
                except ProcessLookupError:
                    pass
            for _ in range(wait_seconds):
                if not running_from(program) and gpu_megabytes_used() < IDLE_GPU_MEGABYTES:
                    return
                time.sleep(1)
        raise SystemExit(f"Stopped: something is still using {gpu_megabytes_used()} MB of the GPU. "
                         "Restart the Kaggle session, then run this stage again.")

    def call(self, name: str, body: dict | None = None, attempts: int = 3) -> dict:
        """One request to the local server. Lost connections are retried; answers never are."""
        request = urllib.request.Request(
            f"http://{ADDRESS}/api/{name}", data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"})
        for attempt in range(1, attempts + 1):
            try:
                with urllib.request.urlopen(request, timeout=3600) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                message = error.read().decode(errors="replace")
                if error.code < 500 or attempt == attempts:
                    raise SystemExit(f"Stopped: Ollama refused {name}: {error.code} {message}") from None
            except OSError:
                if attempt == attempts:
                    raise
            time.sleep(2)
        raise AssertionError("unreachable")

    # ---------- one model at a time ----------

    def load(self, model: dict) -> dict:
        """Download a model if needed, check its fingerprint, and load only that one."""
        name = model["name"]
        here = {m["name"]: m["digest"] for m in self.call("tags")["models"]}
        if name not in here:
            print("Downloading", name, flush=True)
            self.call("pull", {"model": name, "stream": False})
            here = {m["name"]: m["digest"] for m in self.call("tags")["models"]}
        if here.get(name) != model["fingerprint"]:
            raise SystemExit(f"Stopped: {name} has fingerprint {here.get(name)}, not {model['fingerprint']}")
        for loaded in self.call("ps")["models"]:
            if loaded["name"] != name:
                self.call("generate", {"model": loaded["name"], "keep_alive": 0, "stream": False})
        self.log_start = self.log.stat().st_size
        self.call("generate", {"model": name, "keep_alive": -1, "stream": False,
                               "options": self.settings["options"]})
        return self.confirm_gpu(name)

    def confirm_gpu(self, name: str) -> dict:
        loaded = [m for m in self.call("ps")["models"] if m["name"] == name]
        if not loaded:
            raise SystemExit(f"Stopped: {name} is no longer loaded")
        log = self.log.read_bytes()[self.log_start :].decode(errors="replace")
        return check_placement(loaded[0], log, gpu_megabytes_used())

    def ask(self, name: str, prompt: str, question: str) -> Reply:
        started = time.perf_counter()
        answer = self.call("chat", {
            "model": name, "stream": False, "think": False, "keep_alive": -1,
            "options": self.settings["options"],
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": question}],
        })
        seconds = time.perf_counter() - started
        tokens = answer.get("prompt_eval_count", 0), answer.get("eval_count", 0)
        if sum(tokens) >= self.settings["options"]["num_ctx"]:
            raise SystemExit("Stopped: the prompt doesn't fit, so Ollama would cut part of it")
        return Reply(answer["message"]["content"], seconds, *tokens)

    def describe(self) -> dict:
        found = environment.describe()
        return {"ollama": self.settings["ollama"]["version"], "gpus": found["gpus"],
                "platform": found["platform"]}


def unpack(archive: Path, target: Path) -> None:
    import zstandard

    shutil.rmtree(target, ignore_errors=True)
    with archive.open("rb") as file, zstandard.ZstdDecompressor().stream_reader(file) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            tar.extractall(target, filter="data")


class Canned:
    """Stands in for Ollama in the smoke test and the tests. `reply` makes up each answer."""

    def __init__(self, reply: Callable[[str, str, str], str]):
        self.reply = reply
        self.asked: list[tuple[str, str]] = []

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def free_gpu(self) -> None:
        pass

    def load(self, model: dict) -> dict:
        return {"canned": True}

    def confirm_gpu(self, name: str) -> dict:
        return {"canned": True}

    def ask(self, name: str, prompt: str, question: str) -> Reply:
        self.asked.append((name, question))
        return Reply(self.reply(name, prompt, question), 0.001, 0, 0)

    def describe(self) -> dict:
        return {"ollama": "canned answers", "gpus": [], "platform": "none"}
