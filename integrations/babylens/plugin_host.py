"""BabyLens 组件宿主（参考实现，单文件、仅标准库，可直接复制进 BabyLens）。

组件与 BabyLens 之间只通过两样东西耦合：
  1. 组件包里的 babylens-plugin.json 清单；
  2. 入口命令输出的 JSON 结果（schema 见清单 output_schema_version）。
组件以独立进程运行、安装在各自的目录里，崩溃或依赖冲突不会影响 BabyLens 本身。

    host = PluginHost("~/.babylens")
    host.install("babycry")                       # 或本地路径 / git URL / wheel
    host.analyze_audio("babycry", "cry.wav", context={"minutes_since_feed": 150})
    host.find("audio.cry.meaning")                # 按能力查找已安装组件
    host.uninstall("babycry")
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MANIFEST_NAME = "babylens-plugin.json"
SUPPORTED_MANIFEST_VERSIONS = {1}
_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")


class PluginError(Exception):
    pass


def validate_manifest(m: dict) -> dict:
    missing = [k for k in ("manifest_version", "id", "name", "version", "capabilities", "entrypoints") if k not in m]
    if missing:
        raise PluginError(f"清单缺少字段: {missing}")
    if m["manifest_version"] not in SUPPORTED_MANIFEST_VERSIONS:
        raise PluginError(f"不支持的清单版本: {m['manifest_version']}")
    if not _ID_RE.match(str(m["id"])):
        raise PluginError(f"非法组件 id: {m['id']!r}")
    if not isinstance(m["capabilities"], list) or not m["capabilities"]:
        raise PluginError("capabilities 必须是非空列表")
    cli = m["entrypoints"].get("cli")
    if not cli or not isinstance(cli.get("command"), list) or "{audio_path}" not in cli["command"]:
        raise PluginError("entrypoints.cli.command 必须是包含 {audio_path} 的列表")
    return m


class PluginHost:
    def __init__(self, root: str | os.PathLike, python: str = sys.executable):
        self.root = Path(root).expanduser()
        self.plugins_dir = self.root / "plugins"
        self.registry_path = self.root / "plugins.json"
        self.python = python
        self.plugins_dir.mkdir(parents=True, exist_ok=True)

    # ---- 注册表 ----
    def _load(self) -> dict:
        return json.loads(self.registry_path.read_text()) if self.registry_path.exists() else {}

    def _save(self, reg: dict):
        tmp = self.registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=1))
        tmp.replace(self.registry_path)

    def list(self) -> list[dict]:
        return [{"id": k, "name": v["manifest"]["name"], "version": v["manifest"]["version"],
                 "capabilities": v["manifest"]["capabilities"]} for k, v in self._load().items()]

    def get(self, plugin_id: str) -> dict:
        reg = self._load()
        if plugin_id not in reg:
            raise PluginError(f"组件未安装: {plugin_id}")
        return reg[plugin_id]

    def find(self, capability: str) -> list[str]:
        return [k for k, v in self._load().items() if capability in v["manifest"]["capabilities"]]

    # ---- 安装 / 卸载 ----
    def install(self, source: str, pip_args: tuple[str, ...] = (), timeout: int = 600) -> dict:
        """source: PyPI 包名 / 本地目录 / wheel / git URL（任何 pip 能安装的东西）。"""
        staging = Path(tempfile.mkdtemp(prefix="install-", dir=self.plugins_dir))
        try:
            cmd = [self.python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                   "--target", str(staging / "lib"), *pip_args, source]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if proc.returncode != 0:
                raise PluginError(f"pip 安装失败: {proc.stderr.strip()[-800:]}")
            found = list((staging / "lib").glob(f"*/{MANIFEST_NAME}"))
            if len(found) != 1:
                raise PluginError(f"安装包中应恰好有一个 {MANIFEST_NAME}，实际 {len(found)} 个")
            manifest = validate_manifest(json.loads(found[0].read_text(encoding="utf-8")))
            dest = self.plugins_dir / manifest["id"]
            if dest.exists():
                shutil.rmtree(dest)        # 升级：覆盖旧版本
            staging.rename(dest)
            reg = self._load()
            reg[manifest["id"]] = {"manifest": manifest, "path": str(dest), "lib": str(dest / "lib"), "source": source}
            self._save(reg)
            return manifest
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    def uninstall(self, plugin_id: str):
        reg = self._load()
        entry = reg.pop(plugin_id, None)
        if entry is None:
            raise PluginError(f"组件未安装: {plugin_id}")
        shutil.rmtree(entry["path"], ignore_errors=True)
        self._save(reg)

    # ---- 调用 ----
    def _env(self, entry: dict) -> dict:
        env = dict(os.environ)
        env["PYTHONPATH"] = entry["lib"] + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def analyze_audio(self, plugin_id: str, audio_path: str | os.PathLike, context: dict | None = None,
                      timeout: int = 60) -> dict:
        entry = self.get(plugin_id)
        cli = entry["manifest"]["entrypoints"]["cli"]
        cmd = [part.replace("{python}", self.python).replace("{audio_path}", str(audio_path)) for part in cli["command"]]
        for key, value in (context or {}).items():
            flag = cli.get("context_args", {}).get(key)
            if flag is None:
                raise PluginError(f"组件不支持上下文字段: {key}")
            if value is not None:
                cmd += [flag, str(value)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=self._env(entry))
        except subprocess.TimeoutExpired as e:
            raise PluginError(f"组件 {plugin_id} 超时") from e
        try:
            result = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise PluginError(f"组件输出不是 JSON（退出码 {proc.returncode}）: {proc.stderr.strip()[-500:]}") from e
        return result
