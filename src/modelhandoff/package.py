"""Zip the code for a private Kaggle dataset.

    python -m modelhandoff.package

Only listed file types from listed places go in, and only as committed. The script refuses
to finish if anything looks like a secret.
"""

import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLACES = ("src/modelhandoff/", "configs/", "pyproject.toml")
FILE_TYPES = (".py", ".yaml", ".toml")
SECRETS = re.compile(
    r"gh[pousr]_\w{20,}|github_pat_\w{20,}|hf_[A-Za-z0-9]{20,}|KGAT_\w{16,}|sk-[\w-]{20,}"
    r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
    r"|(?i:api_?key|token|password|secret)[\"']?\s*[:=]\s*[\"'][\w\-]{16,}[\"']"
)


def wanted(name: str) -> bool:
    return name.startswith(PLACES) and name.endswith(FILE_TYPES)


def check_for_secrets(files: dict[str, str]) -> None:
    found = [name for name, text in files.items() if SECRETS.search(text)]
    if found:
        raise SystemExit(f"Stopped: these files may contain a secret: {found}")


def write_zip(files: dict[str, str], version: str, target: Path) -> None:
    check_for_secrets(files)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in sorted(files.items()):
            archive.writestr(name, text)
        archive.writestr("CODE_VERSION", version + "\n")


def main() -> None:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout

    if git("status", "--porcelain", "--", *PLACES).strip():
        raise SystemExit("Stopped: commit your code changes first, so the zip matches a commit")
    version = git("rev-parse", "HEAD").strip()
    names = [n for n in git("ls-tree", "-r", "--name-only", "HEAD").splitlines() if wanted(n)]
    files = {name: git("show", f"HEAD:{name}") for name in names}
    target = ROOT / "dist/modelhandoff-code.zip"
    write_zip(files, version, target)
    print(f"Wrote {target} ({target.stat().st_size / 1024:.0f} KB) from commit {version[:7]}:")
    print("\n".join(f"  {name}" for name in [*names, "CODE_VERSION"]))


if __name__ == "__main__":
    main()
