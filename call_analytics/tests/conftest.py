"""Shared test helpers: a config whose data folders live in a temp directory."""
from pathlib import Path

import pytest
import yaml

from call_analytics.config import DEFAULT_CONFIG, Config


@pytest.fixture
def make_config(tmp_path):
    """make_config(**overrides) -> Config based on the real file, with data paths under tmp_path.

    Overrides use dotted keys: make_config(**{"channels.agent_channel": 1}).
    """
    def _make(**overrides) -> Config:
        data = yaml.safe_load(DEFAULT_CONFIG.read_text())
        for name in ("data_dir", "incoming", "manifest_db", "raw_transcripts", "transcripts",
                     "analysis", "analytics_db", "knowledge_db", "knowledge_export"):
            data["paths"][name] = str(tmp_path / Path(data["paths"][name]).relative_to("data")
                                      if data["paths"][name] != "data" else tmp_path)
        data.setdefault("dashboard", {})["added_calls_only"] = False   # page tests use the loaded data
        data.setdefault("chat", {})["stand_in"] = False                # and test the chat without a model
        for dotted, value in overrides.items():
            node = data
            *parents, last = dotted.split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[last] = value
        return Config(data)
    return _make


@pytest.fixture
def incoming(tmp_path) -> Path:
    folder = tmp_path / "incoming"
    folder.mkdir()
    return folder


def write_audio(folder: Path, name: str, content: bytes = b"RIFF fake audio") -> Path:
    p = folder / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return p


# ---- a fake OpenAI client for LLM tests -------------------------------------------
import importlib.util  # noqa: E402
import json  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from call_analytics.config import REPO_ROOT  # noqa: E402


def load_mock_llm():
    """gateway/mock_llm.py as a module (the gateway folder is not a package)."""
    spec = importlib.util.spec_from_file_location("mock_llm", REPO_ROOT / "gateway" / "mock_llm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeClient:
    """Looks like openai.OpenAI for chat.completions.create. Each reply comes from `answer`,
    a function of the request body (default: the mock LLM). Records every request."""

    def __init__(self, answer=None):
        self.requests = []
        self.answer = answer or load_mock_llm().respond
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **body):
        self.requests.append(body)
        out = self.answer(body)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])


@pytest.fixture
def mock_llm():
    return load_mock_llm()


@pytest.fixture
def redacted_fixtures(make_config):
    """Fixtures registered and 'redacted' without Presidio (copied, marked redacted), so LLM tests
    run fast. Returns (cfg, manifest)."""
    from call_analytics.ingest import ingest_fixtures
    from call_analytics.manifest import Manifest
    cfg = make_config()
    m = Manifest(cfg.path("manifest_db"))
    ingest_fixtures(cfg, m)
    out = cfg.path("transcripts")
    out.mkdir(parents=True, exist_ok=True)
    for row in m.pending("redact"):
        doc = json.loads((cfg.path("raw_transcripts") / f"{row['file_id']}.json").read_text())
        doc["processing"]["redaction"] = "test-copy"
        (out / f"{row['file_id']}.json").write_text(json.dumps(doc))
        m.mark_done(row["file_id"], "redact")
    yield cfg, m
    m.close()


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    """Tests never read the developer's .env (it holds the real batch key)."""
    import call_analytics.llm as llm_mod
    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **k: False)
