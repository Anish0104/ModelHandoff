"""Record where a run happened, and stop when that isn't what the experiment allows.

    python -m modelhandoff.environment install    install pinned packages that differ

This file imports torch only when needed, so it can run before packages are installed.
"""

import os
import platform
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def pinned() -> dict[str, str]:
    """Exact package versions from pyproject.toml."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    return dict(item.split("==") for item in project["dependencies"])


def installed(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "missing"


def where() -> str:
    # Kaggle's image is built on Colab's, so Kaggle has to be checked first.
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    return "colab" if os.environ.get("COLAB_RELEASE_TAG") else "local"


def describe() -> dict:
    """Everything that must stay the same across model B's runs."""
    import torch

    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "platform": where(),
        "python": platform.python_version(),
        "packages": {name: installed(name) for name in pinned()},
        "gpus": gpus,
        "cuda": torch.version.cuda if gpus else None,
        "cudnn": torch.backends.cudnn.version() if gpus else None,
        "machine": platform.machine(),
    }


def wrong_packages(packages: dict[str, str]) -> dict[str, str]:
    """Packages that don't match their pin. A build tag such as +cu130 is ignored here."""
    return {n: v for n, v in packages.items() if v.split("+")[0] != pinned()[n]}


def problems(found: dict) -> list[str]:
    """Reasons a real run may not start here."""
    listed = [f"{name} is {version}, but {pinned()[name]} is pinned"
              for name, version in wrong_packages(found["packages"]).items()]
    if len(found["gpus"]) != 1 or "T4" not in found["gpus"][0]:
        listed.append(f"Real runs need exactly one visible T4 GPU, but this machine shows {found['gpus']}")
    return listed


def install() -> None:
    """Install only what differs. Never replace torch: it has to match the machine's GPU driver."""
    wrong = wrong_packages({name: installed(name) for name in pinned()})
    if "torch" in wrong:
        raise SystemExit(f"torch is {wrong['torch']}, but {pinned()['torch']} is pinned. "
                         "Stop here and decide what to do. See docs/OVERNIGHT.md.")
    if not wrong:
        print("Every package already matches its pin")
        return
    wanted = [f"{name}=={pinned()[name]}" for name in wrong]
    print("Replacing", wrong, "with", wanted)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *wanted], check=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["install"]:
        raise SystemExit(__doc__)
    install()
