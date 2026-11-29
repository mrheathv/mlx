"""Exercises `Server` end to end with fake engines/downloads standing in
for `mflux`/network access — none of which are available in
this sandbox (see ARCHITECTURE.md §6). This verifies the dispatch,
event-emission, and cancellation plumbing that *is* testable without
Apple Silicon; it does not verify real image generation.
"""
import json
from pathlib import Path

import pytest

from mlxstudio_backend import downloader, protocol, server as server_module
from mlxstudio_backend.engine_base import GeneratedImage, GenerationParams, InferenceEngine


class FakeEngine(InferenceEngine):
    """Records calls; `generate` reports two steps then returns one image."""

    def __init__(self):
        self.loaded_with = None
        self.editing = None
        self.last_params = None
        self.unloaded = False

    def load(self, spec, weights_dir, editing=False):
        self.loaded_with = (spec.id, weights_dir)
        self.editing = editing

    def generate(self, params: GenerationParams, output_dir: Path, on_step):
        self.last_params = params
        on_step(1, 2)
        on_step(2, 2)
        output_dir.mkdir(parents=True, exist_ok=True)
        image_path = output_dir / "fake.png"
        image_path.write_bytes(b"fake-png-bytes")
        return [GeneratedImage(path=image_path, seed=params.seed)]

    def unload(self):
        self.unloaded = True


class HangingEngine(InferenceEngine):
    """Loops calling on_step, yielding the GIL each time, so cancellation
    can be exercised without either racing ahead of the polling test
    thread or spinning long enough to make the test slow."""

    def load(self, spec, weights_dir, editing=False):
        pass

    def generate(self, params, output_dir, on_step):
        import time
        for i in range(1, 10_000):
            on_step(i, 10_000)
            time.sleep(0.001)
        return []  # pragma: no cover - should be interrupted before this

    def unload(self):
        pass


@pytest.fixture
def collected_events():
    events = []

    def emit(line: str) -> None:
        events.append(protocol_decode(line))

    return events, emit


def protocol_decode(line: str) -> dict:
    import json
    return json.loads(line)


def make_server(tmp_path, monkeypatch, engine):
    srv = server_module.Server(weights_cache_root=tmp_path / "models")
    weights_dir = srv.weights_dir("flux2-klein-4b-4bit")
    weights_dir.mkdir(parents=True)
    (weights_dir / "config.json").write_text("{}")
    (weights_dir / server_module.DOWNLOAD_COMPLETE_MARKER).touch()
    monkeypatch.setattr(server_module, "_engine_for", lambda name: engine)
    return srv


def test_generate_emits_loading_progress_and_result(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    engine = FakeEngine()
    srv = make_server(tmp_path, monkeypatch, engine)

    cmd = protocol.GenerateCommand(
        id="req-1", model="flux2-klein-4b-4bit", prompt="a cat", negative_prompt="",
        steps=2, guidance=1.0, seed=7, width=64, height=64, batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    srv.handle(cmd, emit)

    types = [e["type"] for e in events]
    assert types == ["model_loading", "progress", "progress", "result"]
    assert events[-1]["images"] == [{"path": str(tmp_path / "out" / "fake.png"), "seed": 7}]
    assert engine.loaded_with[0] == "flux2-klein-4b-4bit"


def test_second_generate_with_same_model_skips_reload(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    engine = FakeEngine()
    srv = make_server(tmp_path, monkeypatch, engine)
    cmd = protocol.GenerateCommand(
        id="req-1", model="flux2-klein-4b-4bit", prompt="a cat", negative_prompt="",
        steps=2, guidance=1.0, seed=7, width=64, height=64, batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    srv.handle(cmd, emit)
    events.clear()

    cmd2 = protocol.GenerateCommand(
        id="req-2", model="flux2-klein-4b-4bit", prompt="another cat", negative_prompt="",
        steps=2, guidance=1.0, seed=8, width=64, height=64, batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    srv.handle(cmd2, emit)

    types = [e["type"] for e in events]
    assert "model_loading" not in types  # already-active model, no reload
    assert types[-1] == "result"


def test_generate_unknown_model_emits_error(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    srv = server_module.Server(weights_cache_root=tmp_path / "models")
    cmd = protocol.GenerateCommand(
        id="req-1", model="does-not-exist", prompt="x", negative_prompt="",
        steps=1, guidance=1.0, seed=1, width=64, height=64, batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    srv.handle(cmd, emit)
    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert events[0]["code"] == "unknown_model"
    assert events[0]["id"] == "req-1"


def test_generate_not_downloaded_emits_error(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    srv = server_module.Server(weights_cache_root=tmp_path / "models")  # weights dir never created
    cmd = protocol.GenerateCommand(
        id="req-1", model="flux2-klein-4b-4bit", prompt="x", negative_prompt="",
        steps=1, guidance=1.0, seed=1, width=64, height=64, batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    srv.handle(cmd, emit)
    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert events[0]["code"] == "model_not_downloaded"


def test_cancel_stops_generation_before_completion(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    engine = HangingEngine()
    srv = make_server(tmp_path, monkeypatch, engine)
    cmd = protocol.GenerateCommand(
        id="req-1", model="flux2-klein-4b-4bit", prompt="x", negative_prompt="",
        steps=1, guidance=1.0, seed=1, width=64, height=64, batch_size=1,
        output_dir=str(tmp_path / "out"),
    )

    import threading
    gen_thread = threading.Thread(target=srv.handle, args=(cmd, emit))
    gen_thread.start()

    # Wait for at least one progress event, then cancel.
    import time
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if any(e["type"] == "progress" for e in events):
            break
        time.sleep(0.001)
    srv._handle_cancel(protocol.CancelCommand(id="req-1"))
    gen_thread.join(timeout=5)

    assert not gen_thread.is_alive()
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "cancelled"


def test_download_success_writes_completion_marker(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    srv = server_module.Server(weights_cache_root=tmp_path / "models")

    calls = []

    def fake_download(repo_id, destination, on_progress, cancel_event, on_retry):
        calls.append(repo_id)
        destination.mkdir(parents=True, exist_ok=True)
        on_progress(50, 100)
        on_progress(100, 100)
        on_retry(2, 4, 5.0, "connection reset")
        return downloader.DownloadResult(local_path=destination, manifest={"transformer/0.safetensors": 10})

    monkeypatch.setattr(downloader, "download", fake_download)

    srv.handle(protocol.DownloadCommand(id="dl-1", model="flux2-klein-4b-4bit"), emit)

    assert calls == ["Runpod/FLUX.2-klein-4B-mflux-4bit"]
    assert [e["type"] for e in events] == ["download_progress", "download_progress", "download_retry", "download_complete"]
    retry = events[2]
    assert (retry["attempt"], retry["max_attempts"], retry["reason"]) == (2, 4, "connection reset")
    marker = srv.weights_dir("flux2-klein-4b-4bit") / server_module.DOWNLOAD_COMPLETE_MARKER
    assert json.loads(marker.read_text()) == {
        "repo": "Runpod/FLUX.2-klein-4B-mflux-4bit",
        "files": {"transformer/0.safetensors": 10},
    }


def test_download_failure_emits_error_and_leaves_no_marker(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    srv = server_module.Server(weights_cache_root=tmp_path / "models")

    def fails_midway(repo_id, destination, on_progress, cancel_event, on_retry):
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "partial.safetensors").write_bytes(b"x")
        raise downloader.DownloadError(f"{repo_id} unreachable")

    monkeypatch.setattr(downloader, "download", fails_midway)

    srv.handle(protocol.DownloadCommand(id="dl-1", model="z-image-turbo-4bit"), emit)

    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "download_failed"
    assert not (srv.weights_dir("z-image-turbo-4bit") / server_module.DOWNLOAD_COMPLETE_MARKER).exists()


def test_partial_download_is_not_treated_as_downloaded(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    srv = server_module.Server(weights_cache_root=tmp_path / "models")
    weights_dir = srv.weights_dir("flux2-klein-4b-4bit")
    weights_dir.mkdir(parents=True)
    (weights_dir / "partial.safetensors").write_bytes(b"x")  # files present, no marker

    cmd = protocol.GenerateCommand(
        id="req-1", model="flux2-klein-4b-4bit", prompt="x", negative_prompt="",
        steps=1, guidance=1.0, seed=1, width=64, height=64, batch_size=1,
        output_dir=str(tmp_path / "out"),
    )
    srv.handle(cmd, emit)

    assert [e["code"] for e in events] == ["model_not_downloaded"]


# -- photo editing -------------------------------------------------------

def mark_downloaded(srv, model_id):
    weights_dir = srv.weights_dir(model_id)
    weights_dir.mkdir(parents=True, exist_ok=True)
    (weights_dir / server_module.DOWNLOAD_COMPLETE_MARKER).touch()


def edit_command(tmp_path, request_id, model="flux2-klein-4b-4bit", source_image=None):
    return protocol.GenerateCommand(
        id=request_id, model=model, prompt="make it snow", negative_prompt="",
        steps=4, guidance=1.0, seed=3, width=64, height=64, batch_size=1,
        output_dir=str(tmp_path / "out"), source_image=source_image,
    )


def test_edit_loads_the_editing_variant_and_passes_the_photo(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    engine = FakeEngine()
    srv = make_server(tmp_path, monkeypatch, engine)
    photo = tmp_path / "photo.png"
    photo.write_bytes(b"png")

    srv.handle(edit_command(tmp_path, "req-1", source_image=str(photo)), emit)

    assert [e["type"] for e in events] == ["model_loading", "progress", "progress", "result"]
    assert engine.editing is True
    assert engine.last_params.source_image == str(photo)


def test_switching_between_generate_and_edit_reloads_the_model(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    engines = []

    def new_engine(name):
        engines.append(FakeEngine())
        return engines[-1]

    srv = server_module.Server(weights_cache_root=tmp_path / "models")
    mark_downloaded(srv, "flux2-klein-4b-4bit")
    monkeypatch.setattr(server_module, "_engine_for", new_engine)
    photo = tmp_path / "photo.png"
    photo.write_bytes(b"png")

    srv.handle(edit_command(tmp_path, "gen-1"), emit)                            # generate
    srv.handle(edit_command(tmp_path, "edit-1", source_image=str(photo)), emit)  # edit: reload
    srv.handle(edit_command(tmp_path, "edit-2", source_image=str(photo)), emit)  # edit again: no reload

    loading = [e["id"] for e in events if e["type"] == "model_loading"]
    assert loading == ["gen-1", "edit-1"]
    assert [e.editing for e in engines] == [False, True]
    assert engines[0].unloaded


def test_edit_with_a_model_that_cannot_edit_is_rejected(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    srv = make_server(tmp_path, monkeypatch, FakeEngine())
    mark_downloaded(srv, "z-image-turbo-4bit")
    photo = tmp_path / "photo.png"
    photo.write_bytes(b"png")

    srv.handle(edit_command(tmp_path, "req-1", model="z-image-turbo-4bit", source_image=str(photo)), emit)

    assert [(e["type"], e["code"]) for e in events] == [("error", "editing_unsupported")]


def test_edit_with_a_missing_photo_is_rejected(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    srv = make_server(tmp_path, monkeypatch, FakeEngine())

    srv.handle(edit_command(tmp_path, "req-1", source_image=str(tmp_path / "gone.png")), emit)

    assert [(e["type"], e["code"]) for e in events] == [("error", "source_image_missing")]


# -- damaged model files -------------------------------------------------

def write_verified_model(srv, model_id, files):
    """A downloaded model whose marker records `files` ({path: size})."""
    weights_dir = srv.weights_dir(model_id)
    for name, size in files.items():
        (weights_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (weights_dir / name).write_bytes(b"x" * size)
    (weights_dir / server_module.DOWNLOAD_COMPLETE_MARKER).write_text(
        json.dumps({"repo": "org/repo", "files": files})
    )
    return weights_dir


def test_damaged_files_are_caught_before_loading(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    engine = FakeEngine()
    srv = server_module.Server(weights_cache_root=tmp_path / "models")
    monkeypatch.setattr(server_module, "_engine_for", lambda name: engine)
    weights_dir = write_verified_model(srv, "flux2-klein-4b-4bit", {"transformer/0.safetensors": 10, "vae/0.safetensors": 4})
    (weights_dir / "transformer" / "0.safetensors").write_bytes(b"x" * 3)  # truncated later

    srv.handle(edit_command(tmp_path, "req-1"), emit)

    assert [(e["type"], e["code"]) for e in events] == [("error", "model_files_damaged")]
    assert "Re-download" in events[0]["message"]
    assert engine.loaded_with is None
    assert not (weights_dir / server_module.DOWNLOAD_COMPLETE_MARKER).exists()  # app now offers a download


def test_intact_files_load_normally(tmp_path, monkeypatch, collected_events):
    events, emit = collected_events
    srv = server_module.Server(weights_cache_root=tmp_path / "models")
    monkeypatch.setattr(server_module, "_engine_for", lambda name: FakeEngine())
    write_verified_model(srv, "flux2-klein-4b-4bit", {"transformer/0.safetensors": 10})

    srv.handle(edit_command(tmp_path, "req-1"), emit)

    assert events[-1]["type"] == "result"


def test_markers_from_before_verification_still_load(tmp_path, monkeypatch, collected_events):
    # Empty marker files (older versions) can't be checked offline; they load as before.
    events, emit = collected_events
    srv = make_server(tmp_path, monkeypatch, FakeEngine())
    srv.handle(edit_command(tmp_path, "req-1"), emit)
    assert events[-1]["type"] == "result"


def test_missing_file_during_load_is_reported_as_damaged(tmp_path, monkeypatch, collected_events):
    class MissingFileEngine(FakeEngine):
        def load(self, spec, weights_dir, editing=False):
            raise FileNotFoundError("No safetensors files found in .../transformer")

    events, emit = collected_events
    srv = make_server(tmp_path, monkeypatch, MissingFileEngine())

    srv.handle(edit_command(tmp_path, "req-1"), emit)

    assert [e["type"] for e in events] == ["model_loading", "error"]
    assert events[-1]["code"] == "model_files_damaged"
    assert not (srv.weights_dir("flux2-klein-4b-4bit") / server_module.DOWNLOAD_COMPLETE_MARKER).exists()
