"""CPU-only checks for durable registered ten-second GPU telemetry."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("g0_telemetry_runner", Path(__file__).resolve().parents[1] / "scripts/silico_run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Once:
    def __init__(self, path):
        self.path = path
        self.done = False
        self.waited = None
        self.visible = None

    def is_set(self):
        return self.done

    def wait(self, seconds):
        self.waited = seconds
        self.visible = self.path.read_text()
        self.done = True


def test_sample_is_flushed_before_wait(tmp_path):
    stop = Once(tmp_path / "gpu.csv")
    calls = []

    def query(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout="2026/01/01 00:00:00, 88, 70000\n")

    runner.gpu_logger(tmp_path, stop, runner=query)
    assert stop.waited == 10
    assert "88, 70000" in stop.visible
    assert calls[0][0][-1] == "--format=csv,noheader,nounits"
    assert calls[0][1]["timeout"] == 5
    assert not (tmp_path / "gpu_telemetry_errors.jsonl").exists()


def test_missing_query_has_durable_error(tmp_path):
    stop = Once(tmp_path / "gpu.csv")

    def query(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi unavailable")

    runner.gpu_logger(tmp_path, stop, runner=query)
    record = json.loads((tmp_path / "gpu_telemetry_errors.jsonl").read_text())
    assert "unavailable" in record["error"]
    assert len(stop.visible.splitlines()) == 1


def test_empty_output_is_not_a_sample(tmp_path):
    stop = Once(tmp_path / "gpu.csv")
    runner.gpu_logger(tmp_path, stop, runner=lambda *a, **k: SimpleNamespace(stdout=""))
    assert "no telemetry rows" in (tmp_path / "gpu_telemetry_errors.jsonl").read_text()
    assert len(stop.visible.splitlines()) == 1
