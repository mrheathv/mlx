"""Downloads and caches model weights from Hugging Face, with retries and
verification.

Each attempt:
1. fetches the repo's manifest (every file and its size) from the Hub API,
2. runs `huggingface_hub.snapshot_download` into the model's folder, which
   skips files it already has and continues partial ones, so a retry picks
   up where the last attempt stopped,
3. checks every file in the manifest exists locally at the listed size.
   Files that are missing or the wrong size are forgotten (deleted along
   with huggingface_hub's bookkeeping for them) so the next attempt
   re-fetches exactly those.

Transient failures (connection drops, timeouts, server errors, failed
verification) are retried with increasing waits; a missing or gated repo
and cancellation are not. huggingface_hub's own 10-second read timeout
turns a dead connection into an error rather than a hang.

Progress is derived by polling the bytes actually allocated in the folder
(partial downloads included) against the manifest's total, rather than by
hooking huggingface_hub's progress bars, whose hook points change between
versions. Allocated blocks rather than file sizes, so a file created at its
full size before its data arrives isn't counted as downloaded.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

ProgressCallback = Callable[[int, int], None]  # (bytes_done, bytes_total)
# (next attempt number, max attempts, seconds until it starts, why the last one failed)
RetryCallback = Callable[[int, int, float, str], None]

POLL_INTERVAL_SECONDS = 0.5
MAX_ATTEMPTS = 4
# Wait before attempts 2, 3 and 4.
RETRY_DELAYS_SECONDS = (5.0, 15.0, 45.0)
# Retrying can't fix these (GatedRepoError is a RepositoryNotFoundError).
PERMANENT_ERRORS: tuple[type[BaseException], ...] = (RepositoryNotFoundError, RevisionNotFoundError)


@dataclass(frozen=True)
class DownloadResult:
    local_path: Path
    # Repo file path -> size in bytes, as verified on disk.
    manifest: dict[str, int]


class DownloadError(Exception):
    pass


class DownloadCancelled(DownloadError):
    pass


def repo_manifest(repo_id: str) -> dict[str, int]:
    info = HfApi().model_info(repo_id, files_metadata=True)
    return {sibling.rfilename: sibling.size or 0 for sibling in info.siblings}


def verify_files(destination: Path, manifest: dict[str, int]) -> dict[str, str]:
    """Each file that's missing or not at its listed size, with what's
    wrong; empty if all are fine. (A listed size of 0 means the Hub didn't
    report one, so only presence is checked.)"""
    problems: dict[str, str] = {}
    for name, size in sorted(manifest.items()):
        path = destination / name
        if not path.is_file():
            problems[name] = f"{name} is missing"
        elif size and path.stat().st_size != size:
            problems[name] = f"{name} is {path.stat().st_size} bytes, expected {size}"
    return problems


def _forget(destination: Path, names: list[str]) -> None:
    for name in names:
        (destination / name).unlink(missing_ok=True)
        (destination / ".cache" / "huggingface" / "download" / f"{name}.metadata").unlink(missing_ok=True)


def _allocated_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_blocks * 512 for f in path.rglob("*") if f.is_file())


def _download_once(
    repo_id: str,
    destination: Path,
    total_bytes: int,
    on_progress: ProgressCallback,
    cancel_event: threading.Event | None,
) -> None:
    error_holder: list[BaseException] = []
    done_event = threading.Event()

    def run() -> None:
        try:
            snapshot_download(repo_id=repo_id, local_dir=str(destination))
        except BaseException as exc:  # noqa: BLE001 - re-raised in the calling thread
            error_holder.append(exc)
        finally:
            done_event.set()

    threading.Thread(target=run, daemon=True).start()

    # snapshot_download can't be interrupted mid-file, so cancellation
    # takes effect at the next poll and the worker thread is abandoned.
    while not done_event.wait(POLL_INTERVAL_SECONDS):
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelled("cancelled")
        on_progress(min(_allocated_bytes(destination), total_bytes), total_bytes)

    if error_holder:
        raise error_holder[0]


def download(
    repo_id: str,
    destination: Path,
    on_progress: ProgressCallback,
    cancel_event: threading.Event | None = None,
    on_retry: RetryCallback | None = None,
) -> DownloadResult:
    """Downloads and verifies `repo_id` into `destination`, retrying
    transient failures. Raises `DownloadCancelled` if `cancel_event` is set,
    `DownloadError` otherwise."""
    destination.mkdir(parents=True, exist_ok=True)
    last_error: BaseException | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if attempt > 1:
            delay = RETRY_DELAYS_SECONDS[min(attempt - 2, len(RETRY_DELAYS_SECONDS) - 1)]
            if on_retry is not None:
                on_retry(attempt, MAX_ATTEMPTS, delay, str(last_error))
            if cancel_event is not None and cancel_event.wait(delay):
                raise DownloadCancelled("cancelled")
            if cancel_event is None:
                time.sleep(delay)
        try:
            manifest = repo_manifest(repo_id)
            total = sum(manifest.values())
            _download_once(repo_id, destination, total, on_progress, cancel_event)
            problems = verify_files(destination, manifest)
            if not problems:
                on_progress(total, total)
                return DownloadResult(local_path=destination, manifest=manifest)
            _forget(destination, list(problems))
            last_error = DownloadError(
                f"{len(problems)} file(s) didn't match the repository after downloading: "
                + "; ".join(list(problems.values())[:3])
            )
        except DownloadCancelled:
            raise
        except PERMANENT_ERRORS as exc:
            raise DownloadError(f"{repo_id} isn't available on Hugging Face: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - network/server/disk errors: retry
            last_error = exc

    raise DownloadError(f"Download failed after {MAX_ATTEMPTS} attempts: {last_error}") from last_error
