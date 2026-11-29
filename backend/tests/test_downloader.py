"""The retry/verify loop in `downloader.download`, with the Hugging Face
calls (`repo_manifest`, `snapshot_download`) replaced by fakes."""
import threading

import pytest

from mlxstudio_backend import downloader

MANIFEST = {"transformer/0.safetensors": 10, "vae/0.safetensors": 4, "README.md": 0}


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(downloader, "RETRY_DELAYS_SECONDS", (0.0, 0.0, 0.0))
    monkeypatch.setattr(downloader, "POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(downloader, "repo_manifest", lambda repo_id: dict(MANIFEST))


def write_repo(local_dir, sizes=None):
    for name, size in (sizes or MANIFEST).items():
        path = local_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * (size or 1))


class FakeSnapshot:
    """Runs a scripted outcome per call: an exception to raise, a dict of
    {file: size} to write, or None for the full, correct repo."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, repo_id, local_dir):
        self.calls += 1
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(outcome, BaseException):
            raise outcome
        write_repo(downloader.Path(local_dir), outcome)


def run(tmp_path, monkeypatch, outcomes, **kwargs):
    snapshot = FakeSnapshot(outcomes)
    monkeypatch.setattr(downloader, "snapshot_download", snapshot)
    retries = []
    progress = []
    result = downloader.download(
        "org/repo", tmp_path / "model",
        on_progress=lambda done, total: progress.append((done, total)),
        on_retry=lambda attempt, max_attempts, delay, reason: retries.append((attempt, reason)),
        **kwargs,
    )
    return result, snapshot, retries, progress


def test_clean_download_verifies_and_returns_the_manifest(tmp_path, monkeypatch):
    result, snapshot, retries, progress = run(tmp_path, monkeypatch, [None])
    assert snapshot.calls == 1
    assert retries == []
    assert result.manifest == MANIFEST
    assert progress[-1] == (14, 14)


def test_transient_errors_are_retried_until_success(tmp_path, monkeypatch):
    result, snapshot, retries, _ = run(
        tmp_path, monkeypatch, [ConnectionError("reset by peer"), TimeoutError("read timed out"), None]
    )
    assert snapshot.calls == 3
    assert [attempt for attempt, _ in retries] == [2, 3]
    assert "reset by peer" in retries[0][1]
    assert result.manifest == MANIFEST


def test_gives_up_after_max_attempts(tmp_path, monkeypatch):
    with pytest.raises(downloader.DownloadError, match="after 4 attempts.*still down"):
        run(tmp_path, monkeypatch, [ConnectionError("still down")] * 4)


def test_permanent_errors_are_not_retried(tmp_path, monkeypatch):
    class RepoGone(Exception):
        pass

    monkeypatch.setattr(downloader, "PERMANENT_ERRORS", (RepoGone,))
    snapshot = FakeSnapshot([RepoGone("404")])
    monkeypatch.setattr(downloader, "snapshot_download", snapshot)
    with pytest.raises(downloader.DownloadError, match="isn't available"):
        downloader.download("org/repo", tmp_path / "model", on_progress=lambda d, t: None)
    assert snapshot.calls == 1


def test_truncated_file_is_refetched_on_the_next_attempt(tmp_path, monkeypatch):
    destination = tmp_path / "model"
    truncated = dict(MANIFEST, **{"transformer/0.safetensors": 3})
    # The fake "huggingface_hub" bookkeeping for the bad file must go too,
    # or a real snapshot_download would think it's already done.
    metadata = destination / ".cache" / "huggingface" / "download" / "transformer/0.safetensors.metadata"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("etag")

    refetched = []

    class Snapshot(FakeSnapshot):
        def __call__(self, repo_id, local_dir):
            if self.calls == 1:
                refetched.extend(name for name in MANIFEST if not (destination / name).exists())
            super().__call__(repo_id, local_dir)

    snapshot = Snapshot([truncated, None])
    monkeypatch.setattr(downloader, "snapshot_download", snapshot)
    retries = []
    result = downloader.download(
        "org/repo", destination, on_progress=lambda d, t: None,
        on_retry=lambda attempt, m, d, reason: retries.append(reason),
    )

    assert snapshot.calls == 2
    assert refetched == ["transformer/0.safetensors"]  # only the bad file was forgotten
    assert not metadata.exists()
    assert "transformer/0.safetensors is 3 bytes, expected 10" in retries[0]
    assert result.manifest == MANIFEST


def test_missing_file_is_detected(tmp_path):
    write_repo(tmp_path, {"vae/0.safetensors": 4})
    problems = downloader.verify_files(tmp_path, {"vae/0.safetensors": 4, "transformer/0.safetensors": 10})
    assert problems == {"transformer/0.safetensors": "transformer/0.safetensors is missing"}


def test_cancel_during_the_wait_between_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "RETRY_DELAYS_SECONDS", (30.0, 30.0, 30.0))
    cancel = threading.Event()
    snapshot = FakeSnapshot([ConnectionError("drop")])
    monkeypatch.setattr(downloader, "snapshot_download", snapshot)

    def on_retry(*_):
        cancel.set()  # user cancels while the app is waiting to retry

    with pytest.raises(downloader.DownloadCancelled):
        downloader.download("org/repo", tmp_path / "model", lambda d, t: None, cancel, on_retry)
    assert snapshot.calls == 1


def test_progress_never_exceeds_the_total(tmp_path, monkeypatch):
    # Extra local files (e.g. huggingface_hub's .cache folder) mustn't push past 100%.
    (tmp_path / "model" / ".cache").mkdir(parents=True)
    (tmp_path / "model" / ".cache" / "junk").write_bytes(b"x" * 100_000)
    _, _, _, progress = run(tmp_path, monkeypatch, [None])
    assert all(done <= total for done, total in progress)
