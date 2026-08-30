"""应用配置:项目 config.json 不放密钥。

密钥只来自环境变量 LCODE_API_KEY,或 ~/.lcode/secrets.json。
若旧版 config.json 里还有 apiKey,启动时搬走并从项目文件删掉。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HOME_DIR = Path.home() / ".lcode"
SECRETS_PATH = HOME_DIR / "secrets.json"
SETTINGS_PATH = HOME_DIR / "settings.json"
PROJECT_CONFIG = Path(__file__).parent.parent / "config.json"
# 打包成 exe 后,项目里的 config.json 是只读默认值;用户改动落到这里
USER_CONFIG = HOME_DIR / "config.json"

_runtime: dict | None = None


def _is_frozen() -> bool:
    """PyInstaller / cx_Freeze 打包后为 True。"""
    return bool(getattr(sys, "frozen", False))


def _writable_config_path() -> Path:
    """模型这类用户改动写哪里:开发态写项目 config.json,打包态写 ~/.lcode。"""
    return USER_CONFIG if _is_frozen() else PROJECT_CONFIG


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _migrate_key_from_project(project: dict, secrets: dict) -> tuple[dict, dict, bool]:
    leaked = str(project.get("apiKey") or "").strip()
    if not leaked:
        if "apiKey" in project:
            project = dict(project)
            project.pop("apiKey", None)
            return project, secrets, True
        return project, secrets, False
    secrets = dict(secrets)
    if not str(secrets.get("apiKey") or "").strip():
        secrets["apiKey"] = leaked
        _write_json(SECRETS_PATH, secrets)
    project = dict(project)
    project.pop("apiKey", None)
    return project, secrets, True


def _migrate_key_from_git(secrets: dict) -> dict:
    """旧提交里若有密钥,搬到 ~/.lcode/secrets.json,不写回项目文件。"""
    import subprocess

    root = PROJECT_CONFIG.parent
    try:
        log = subprocess.check_output(
            ["git", "log", "--format=%H", "--", "config.json"],
            cwd=str(root),
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return secrets
    for commit in log.split():
        try:
            raw = subprocess.check_output(
                ["git", "show", f"{commit}:config.json"],
                cwd=str(root),
                text=True,
                timeout=15,
                stderr=subprocess.DEVNULL,
            )
            data = json.loads(raw)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            continue
        key = str(data.get("apiKey") or "").strip()
        if not key:
            continue
        secrets = dict(secrets)
        secrets["apiKey"] = key
        _write_json(SECRETS_PATH, secrets)
        return secrets
    return secrets


def load_runtime() -> dict:
    """合并项目配置 + 用户覆盖 + 本地密钥 + 权限设置。apiKey 只留在内存里。

    读取顺序:项目 config.json(默认值) ← ~/.lcode/config.json(打包后用户的改动覆盖)。
    """
    global _runtime
    project = _read_json(PROJECT_CONFIG)
    user = _read_json(USER_CONFIG)
    if user:
        project = {**project, **user}
    secrets = _read_json(SECRETS_PATH)
    settings = _read_json(SETTINGS_PATH)
    project, secrets, stripped = _migrate_key_from_project(project, secrets)
    if not str(os.environ.get("LCODE_API_KEY") or secrets.get("apiKey") or "").strip():
        secrets = _migrate_key_from_git(secrets)
    if stripped:
        _write_json(PROJECT_CONFIG, project)
    key = str(os.environ.get("LCODE_API_KEY") or secrets.get("apiKey") or "").strip()
    mode = str(settings.get("permissionMode") or "ask").strip().lower()
    if mode not in ("ask", "pass"):
        mode = "ask"
    out = dict(project)
    out["apiKey"] = key
    out["permissionMode"] = mode
    _runtime = out
    return out


def get_runtime() -> dict:
    if _runtime is None:
        return load_runtime()
    return _runtime


def api_key() -> str:
    return str(get_runtime().get("apiKey") or "")


def get_permission_mode() -> str:
    mode = str(get_runtime().get("permissionMode") or "ask").strip().lower()
    return mode if mode in ("ask", "pass") else "ask"


def save_permission_mode(mode: str) -> str:
    mode = "pass" if str(mode).strip().lower() == "pass" else "ask"
    settings = _read_json(SETTINGS_PATH)
    settings["permissionMode"] = mode
    _write_json(SETTINGS_PATH, settings)
    runtime = get_runtime()
    runtime["permissionMode"] = mode
    return mode


def save_project_config(fields: dict) -> dict:
    """把少量字段(如 model)写回配置文件,并同步进运行时。

    开发态写项目 config.json;打包态写 ~/.lcode/config.json(exe 旁边未必可写)。
    """
    target = _writable_config_path()
    base = _read_json(target)
    base.update(fields)
    _write_json(target, base)
    runtime = get_runtime()
    runtime.update(fields)
    return runtime
