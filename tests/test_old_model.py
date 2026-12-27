"""Prompts, answer reading and the Ollama wrapper. No LLM or Ollama is started here."""

import json
from pathlib import Path

import pytest
import yaml

from modelhandoff import ollama, prompts
from modelhandoff.exam import INVALID

ROOT = Path(__file__).parent.parent
CONFIG = yaml.safe_load((ROOT / "configs/clinc150.yaml").read_text())
LABELS = {"pay_bill", "yes", "out_of_scope", "rollover_401k"}


@pytest.mark.parametrize("raw, answer", [
    ("pay_bill", "pay_bill"), (" Pay Bill.\n", "pay_bill"), ('"PAY_BILL".', "pay_bill"),
    ("`yes`", "yes"), ("“Out of Scope”", "out_of_scope"), ("rollover_401k!", "rollover_401k"),
    ("pay-bill", INVALID), ("The label is pay_bill", INVALID), ("pay_bill, yes", INVALID),
    ("pay_bills", INVALID), ("", INVALID), ('"', INVALID), ("...", INVALID),
])
def test_only_small_slips_are_fixed(raw, answer):
    assert prompts.read_answer(raw, LABELS) == answer


def test_every_real_label_reads_back_as_itself():
    labels = set(prompts.all_labels(prompts.load()))
    assert len(labels) == 151 and all(isinstance(i, str) for i in labels)
    assert {prompts.read_answer(i, labels) for i in labels} == labels


def test_prompts_list_every_label_and_go_from_short_to_long():
    written = prompts.load()
    built = prompts.build(written)
    assert list(built) == ["labels", "areas", "descriptions"]
    assert {a: len(i) for a, i in prompts.area_labels(written).items()} == dict.fromkeys(written["areas"], 15)
    for text in built.values():
        words = set(text.replace(",", " ").replace(":", " ").split())
        assert set(prompts.all_labels(written)) <= words
        assert len(text) / 3 < CONFIG["old_model"]["options"]["num_ctx"]  # a cautious token count


def entry(size, on_gpu):
    return {"size": size, "size_vram": on_gpu}


GB = 1024**3


def test_a_model_fully_on_the_gpu_is_accepted():
    log = "offloaded 33/33 layers to GPU\noffloaded 4/4 layers to GPU"
    assert ollama.check_placement(entry(4 * GB, 4 * GB), log, 4500)["layers_on_gpu"] == "33/33"
    assert ollama.check_placement(entry(4 * GB, 4 * GB), "", 4500)["layers_on_gpu"] == "not logged"


@pytest.mark.parametrize("found, log, used, reason", [
    (entry(4 * GB, 0), "", 4500, "on the CPU"),
    (entry(4 * GB, 3 * GB), "", 4500, "on the CPU"),
    (entry(4 * GB, 4 * GB), "offloaded 20/33 layers to GPU", 4500, "some layers"),
    (entry(4 * GB, 4 * GB), "offloaded 20/33 layers to GPU\noffloaded 4/4 layers to GPU", 4500, "some layers"),
    (entry(4 * GB, 4 * GB), "", 10, "looks empty"),  # Ollama claims a full GPU, but nothing is there
])
def test_any_sign_of_the_cpu_stops_the_run(found, log, used, reason):
    with pytest.raises(SystemExit, match=reason):
        ollama.check_placement(found, log, used)


def test_ollama_never_starts_on_this_computer(monkeypatch, tmp_path):
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(ollama.Ollama, "install", lambda self: pytest.fail("tried to install"))
    with pytest.raises(SystemExit, match="only on Kaggle"):
        ollama.Ollama(CONFIG["old_model"], tmp_path).start()


def test_the_server_sees_no_secrets_and_no_cloud(monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "made-up")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    settings = ollama.server_settings(tmp_path)
    assert "made-up" not in settings.values()
    assert settings["OLLAMA_NO_CLOUD"] == "1" and settings["CUDA_VISIBLE_DEVICES"] == "0"
    assert settings["OLLAMA_HOST"].startswith("127.0.0.1")


def test_pinned_models_are_local_and_small_enough():
    names = [m["name"] for m in CONFIG["old_model"]["candidates"]]
    assert len(names) == 3 and not any("cloud" in n for n in names)
    assert all(len(m["fingerprint"]) == 64 for m in CONFIG["old_model"]["candidates"])
    assert CONFIG["old_model"]["ollama"]["version"] in CONFIG["old_model"]["ollama"]["url"]


@pytest.fixture
def server(monkeypatch, tmp_path):
    """An Ollama object whose requests go to a small pretend server."""
    made = ollama.Ollama(CONFIG["old_model"], tmp_path)
    made.log.write_text("offloaded 1/99 layers to GPU\n")  # an earlier model's line, to be ignored
    model = CONFIG["old_model"]["candidates"][0]
    made.requests, made.digests, made.loaded = [], {}, [{"name": "older", "size": 1, "size_vram": 1}]

    def call(name, body=None, attempts=3):
        made.requests.append((name, body))
        if name == "tags":
            return {"models": [{"name": n, "digest": d} for n, d in made.digests.items()]}
        if name == "pull":
            made.digests[body["model"]] = model["fingerprint"]
        if name == "generate" and body["keep_alive"] == 0:
            made.loaded = [m for m in made.loaded if m["name"] != body["model"]]
        elif name == "generate":
            made.loaded.append({"name": body["model"], "size": 4 * GB, "size_vram": 4 * GB})
        if name == "ps":
            return {"models": list(made.loaded)}
        if name == "chat":
            return {"message": {"content": "yes"}, "prompt_eval_count": made.tokens, "eval_count": 2}
        return {}

    made.call, made.tokens = call, 900
    monkeypatch.setattr(ollama.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "4500\n"}))
    return made


def test_loading_downloads_once_and_unloads_other_models(server):
    model = CONFIG["old_model"]["candidates"][0]
    assert server.load(model)["layers_on_gpu"] == "not logged"
    assert [m["name"] for m in server.loaded] == [model["name"]]
    server.load(model)
    assert [name for name, _ in server.requests].count("pull") == 1


def test_a_different_fingerprint_stops_the_run(server):
    model = CONFIG["old_model"]["candidates"][0]
    server.digests[model["name"]] = "0" * 64
    with pytest.raises(SystemExit, match="fingerprint"):
        server.load(model)
    assert "generate" not in [name for name, _ in server.requests]


def test_questions_are_sent_with_the_fixed_settings(server):
    reply = server.ask("m", "the prompt", "the question")
    body = server.requests[-1][1]
    assert (reply.text, reply.prompt_tokens, reply.output_tokens) == ("yes", 900, 2)
    assert body["options"] == {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 24}
    assert body["think"] is False
    assert [m["content"] for m in body["messages"]] == ["the prompt", "the question"]
    server.tokens = 4095
    with pytest.raises(SystemExit, match="doesn't fit"):
        server.ask("m", "p", "q")


def test_requests_are_json_and_lost_connections_are_retried(monkeypatch, tmp_path):
    tries = []

    class Response:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"version": "x"}'

    def urlopen(request, timeout):
        tries.append(json.loads(request.data) if request.data else None)
        if len(tries) == 1:
            raise ConnectionResetError
        return Response()

    monkeypatch.setattr(ollama.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(ollama.time, "sleep", lambda s: None)
    assert ollama.Ollama(CONFIG["old_model"], tmp_path).call("version", {"a": 1}) == {"version": "x"}
    assert tries == [{"a": 1}, {"a": 1}]


@pytest.fixture
def leftover(monkeypatch, tmp_path):
    """A pretend process list: an Ollama of ours from a stopped cell, and somebody else's program."""
    made = ollama.Ollama(CONFIG["old_model"], tmp_path / "ollama")
    program = tmp_path / "ollama/program/bin/ollama"
    program.parent.mkdir(parents=True)
    program.touch()
    processes = tmp_path / "proc"
    for number, target in (("101", program), ("102", tmp_path / "python")):
        (processes / number).mkdir(parents=True)
        (processes / number / "exe").symlink_to(target)
    made.killed, made.memory = [], [6500]
    find = ollama.running_from
    monkeypatch.setattr(ollama, "running_from", lambda folder: find(folder, processes))
    monkeypatch.setattr(ollama, "gpu_megabytes_used", lambda: made.memory[0])
    monkeypatch.setattr(ollama.time, "sleep", lambda seconds: None)

    def kill(process, number):
        made.killed.append(process)
        (processes / str(process) / "exe").unlink()
        made.memory[0] = made.memory_after

    monkeypatch.setattr(ollama.os, "kill", kill)
    return made


def test_a_leftover_ollama_is_stopped_and_nothing_else(leftover):
    leftover.memory_after = 3
    leftover.free_gpu()
    assert leftover.killed == [101]
    leftover.free_gpu()
    assert leftover.killed == [101]


def test_a_gpu_that_stays_busy_stops_the_stage(leftover):
    leftover.memory_after = 6000
    with pytest.raises(SystemExit, match="still using 6000 MB"):
        leftover.free_gpu()


def test_a_leftover_is_cleared_before_a_new_server_starts(monkeypatch, tmp_path):
    """Otherwise the new server can't open its port, and the old one would answer."""
    steps = []
    made = ollama.Ollama(CONFIG["old_model"], tmp_path)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setattr(made, "install", lambda: tmp_path / "ollama")
    monkeypatch.setattr(made, "free_gpu", lambda: steps.append("free"))
    monkeypatch.setattr(made, "call", lambda *a, **k: {"version": CONFIG["old_model"]["ollama"]["version"]})
    monkeypatch.setattr(ollama.atexit, "register", lambda f: None)
    monkeypatch.setattr(ollama.subprocess, "Popen", lambda *a, **k: steps.append("start") or type(
        "Server", (), {"poll": lambda self: None})())
    made.start()
    assert steps == ["free", "start"]
