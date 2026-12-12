"""组件契约：清单、进程内入口、CLI、HTTP 服务，以及 BabyLens 宿主的安装/调用。"""
import json
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

from babycry import __version__
from babycry.plugin import get_manifest, handle
from babycry.server import make_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integrations" / "babylens"))
from plugin_host import PluginError, PluginHost, validate_manifest  # noqa: E402


def test_manifest_valid_and_versions_match():
    m = validate_manifest(get_manifest())
    assert m["id"] == "babycry"
    assert m["version"] == __version__
    assert {"audio.cry.detect", "audio.cry.meaning"} <= set(m["capabilities"])
    import tomllib
    assert tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"] == __version__


def test_manifest_context_args_match_analyzer_context():
    from babycry.context import CareContext
    from dataclasses import fields
    m = get_manifest()
    names = {f.name for f in fields(CareContext)}
    assert set(m["entrypoints"]["cli"]["context_args"]) == names
    assert set(m["input"]["context"]) == names


def test_python_entrypoint(cry_wav):
    r = handle({"audio": str(cry_wav), "context": {"minutes_since_feed": 200}})
    assert r["is_crying"] and r["predictions"][0]["label"] == "hungry"


@pytest.mark.parametrize("req", [{}, {"audio": b"garbage"}, {"audio": "/no/such.wav"},
                                 {"audio": b"", "context": {"bad": 1}}])
def test_python_entrypoint_errors_are_returned_not_raised(req):
    assert handle(req)["status"] == "error"


def test_cli_json(cry_wav, silence_wav):
    run = lambda *a: subprocess.run([sys.executable, "-m", "babycry", *a], capture_output=True, text=True, cwd=ROOT)
    r = json.loads(run("analyze", "--json", str(cry_wav), "--feed-min", "10").stdout)
    assert r["is_crying"] and r["predictions"][0]["label"] == "burping"
    assert json.loads(run("analyze", "--json", str(silence_wav)).stdout)["is_crying"] is False
    text = run("analyze", str(cry_wav)).stdout
    assert "检测到宝宝哭声" in text and "仅供参考" in text
    bad = run("analyze", "--json", "/no/such.wav")
    assert bad.returncode == 2 and json.loads(bad.stdout)["status"] == "error"


@pytest.fixture
def http_server():
    srv = make_server("127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _req(url, data=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_api(http_server, cry_wav):
    assert _req(http_server + "/v1/health") == (200, {"status": "ok", "version": __version__})
    assert _req(http_server + "/v1/manifest")[1]["id"] == "babycry"
    code, r = _req(http_server + "/v1/analyze?minutes_since_feed=200", cry_wav.read_bytes())
    assert code == 200 and r["is_crying"] and r["predictions"][0]["label"] == "hungry"
    assert _req(http_server + "/v1/analyze", b"not a wav")[0] == 400
    assert _req(http_server + "/v1/analyze?minutes_since_feed=abc", cry_wav.read_bytes())[0] == 400
    assert _req(http_server + "/v1/nope")[0] == 404


# ---------- BabyLens 宿主 ----------

@pytest.fixture(scope="module")
def installed_host(tmp_path_factory):
    host = PluginHost(tmp_path_factory.mktemp("babylens"))
    # --no-deps：测试环境已有 numpy/scipy；正式安装会把依赖一起装到组件目录
    host.install(str(ROOT), pip_args=("--no-deps",))
    return host


def test_host_install_and_discover(installed_host):
    assert [p["id"] for p in installed_host.list()] == ["babycry"]
    assert installed_host.find("audio.cry.meaning") == ["babycry"]
    assert installed_host.find("video.sleep") == []
    lib = Path(installed_host.get("babycry")["lib"])
    assert (lib / "babycry" / "models" / "detector_model.json").exists()


def test_host_invokes_installed_copy_not_source_tree(installed_host, cry_wav, silence_wav):
    r = installed_host.analyze_audio("babycry", cry_wav, context={"minutes_since_feed": 10, "age_weeks": 4})
    assert r["is_crying"] and r["predictions"][0]["label"] == "burping"
    assert installed_host.analyze_audio("babycry", silence_wav)["is_crying"] is False


def test_host_rejects_unsupported_context(installed_host, cry_wav):
    with pytest.raises(PluginError):
        installed_host.analyze_audio("babycry", cry_wav, context={"mood": "sad"})


def test_host_registry_persists_and_uninstall(installed_host):
    again = PluginHost(installed_host.root)
    assert again.find("audio.cry.detect") == ["babycry"]


def test_host_uninstall(tmp_path):
    host = PluginHost(tmp_path)
    host.install(str(ROOT), pip_args=("--no-deps",))
    host.uninstall("babycry")
    assert host.list() == [] and not (tmp_path / "plugins" / "babycry").exists()
    with pytest.raises(PluginError):
        host.get("babycry")


@pytest.mark.parametrize("bad", [
    {},
    {**get_manifest(), "id": "Bad Id"},
    {**get_manifest(), "manifest_version": 99},
    {**get_manifest(), "capabilities": []},
    {**get_manifest(), "entrypoints": {"cli": {"command": ["x"]}}},
])
def test_manifest_validation_rejects_bad(bad):
    with pytest.raises(PluginError):
        validate_manifest(bad)


def test_install_failure_leaves_no_trace(tmp_path):
    host = PluginHost(tmp_path)
    with pytest.raises(PluginError):
        host.install(str(tmp_path / "does-not-exist"), pip_args=("--no-deps", "--no-index"))
    assert host.list() == [] and list((tmp_path / "plugins").iterdir()) == []
