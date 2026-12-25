"""Copy results to a private Kaggle dataset after every run, so a lost session costs one run.

    python -m modelhandoff.backup unpack results.bundle     bring a downloaded copy home

Everything goes into one file. Kaggle rearranges folders with more than 50 files and unpacks
.zip files, and a single file with its own ending avoids both.
"""

import sys
import tempfile
import time
import zipfile
from pathlib import Path

BUNDLE = "results.bundle"


def pack(results: Path, bundle: Path) -> None:
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(results.rglob("*")):
            if path.is_file() and path.suffix != ".tmp":
                archive.write(path, path.relative_to(results))


def unpack(bundle: Path, results: Path) -> int:
    """Add files that are missing here. Stop if a file exists with different contents in runs/."""
    added = 0
    with zipfile.ZipFile(bundle) as archive:
        for name in archive.namelist():
            target = (results / name).resolve()
            if not target.is_relative_to(results.resolve()):
                raise ValueError(f"Unsafe path in the backup: {name}")
            content = archive.read(name)
            if target.exists():
                if name.startswith("runs/") and target.read_bytes() != content:
                    raise SystemExit(f"{name} here differs from the backup. Decide which one is right.")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(content)
            temporary.replace(target)
            added += 1
    return added


def save(results: Path, handle: str, attempts: int = 3, wait_seconds: float = 20) -> None:
    """Upload everything so far. If it keeps failing, stop: going on would risk more than one run."""
    import kagglehub  # already on Kaggle; not needed on a laptop

    with tempfile.TemporaryDirectory() as folder:
        pack(results, Path(folder) / BUNDLE)
        for attempt in range(1, attempts + 1):
            try:
                kagglehub.dataset_upload(handle, folder)  # new datasets are private
                return
            except Exception as error:
                print(f"Backup attempt {attempt} of {attempts} failed: {error!r}", flush=True)
                if attempt < attempts:
                    time.sleep(wait_seconds)
    raise SystemExit(f"Stopped: results are saved in {results} but could not be backed up to {handle}")


def restore(
    results: Path, handle: str, may_be_new: bool, attempts: int = 10, wait_seconds: float = 30
) -> int | None:
    """Bring back earlier results. Returns how many files were added, or None if there is no backup.

    A missing backup is an error unless `may_be_new`. Otherwise a typo in the name would
    quietly start the experiment again from nothing.
    """
    import kagglehub

    for attempt in range(1, attempts + 1):
        try:
            folder = Path(kagglehub.dataset_download(handle, force_download=True))
            return unpack(next(folder.rglob(BUNDLE)), results)
        except Exception as error:
            # Kaggle answers 403 or 404 for a dataset that doesn't exist.
            status = getattr(getattr(error, "response", None), "status_code", None)
            if may_be_new and status in (403, 404):
                return None
            print(f"Restore attempt {attempt} of {attempts} failed: {error!r}", flush=True)
            if attempt < attempts:
                time.sleep(wait_seconds)
    raise SystemExit(f"Stopped: could not read the backup {handle}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "unpack":
        raise SystemExit(__doc__)
    home = Path(__file__).resolve().parents[2] / "results/banking77"
    print(f"Added {unpack(Path(sys.argv[2]), home)} files to {home}")
