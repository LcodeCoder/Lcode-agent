"""Grok Build 同名内置工具:读改搜列、终端、待办、网页。

参数名和 Grok 对齐。默认只动当前工作目录里的文件。
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
from pathlib import Path

import aiohttp

ROOT = Path.cwd().resolve()
_SKIP_DIR = {".git", "__pycache__", ".venv", "node_modules", ".lcode"}
_before_write = None


def set_write_hook(fn) -> None:
    """改文件前打快照。fn(path: Path) -> None。"""
    global _before_write
    _before_write = fn


def _note_write(path: Path) -> None:
    hook = _before_write
    if hook is None:
        return
    try:
        hook(path)
    except Exception:
        pass


def _safe_path(raw: str) -> Path:
    text = (raw or "").strip() or "."
    path = Path(text)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    try:
        path.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError(f"路径超出项目目录: {path}") from exc
    return path


def _clip(text: str, limit: int = 80_000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…(截断,共 {len(text)} 字)"


def openai_tools() -> list[dict]:
    """chat/completions 用的 tools 数组。"""
    return [{"type": "function", "function": spec} for spec in _SPECS]


def responses_tools() -> list[dict]:
    """responses 用的 tools 数组。"""
    out = []
    for spec in _SPECS:
        out.append(
            {
                "type": "function",
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            }
        )
    return out


_SPECS: list[dict] = [
    {
        "name": "read_file",
        "description": "Read a file. Line numbers appear as LINE|content.",
        "parameters": {
            "type": "object",
            "properties": {
                "target_file": {"type": "string", "description": "Path relative to workspace or absolute."},
                "offset": {"type": "integer", "description": "1-based start line."},
                "limit": {"type": "integer", "description": "Max lines to read."},
            },
            "required": ["target_file"],
        },
    },
    {
        "name": "write",
        "description": "Create or overwrite a file. Parent directories are created. Prefer search_replace for small edits.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "contents": {"type": "string", "description": "Full file contents."},
            },
            "required": ["file_path", "contents"],
        },
    },
    {
        "name": "write_file",
        "description": "Alias of write.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "contents": {"type": "string"},
            },
            "required": ["file_path", "contents"],
        },
    },
    {
        "name": "search_replace",
        "description": "Replace an exact string in a file. old_string must match once unless replace_all.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean", "default": False},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
    {
        "name": "list_dir",
        "description": "List files and directories. Dot files hidden. gitignored-style junk skipped.",
        "parameters": {
            "type": "object",
            "properties": {
                "target_directory": {"type": "string"},
            },
            "required": ["target_directory"],
        },
    },
    {
        "name": "grep",
        "description": "Search file contents with a regex. ripgrep-style filters.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
                "head_limit": {"type": "integer"},
                "-i": {"type": "boolean"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "grep_search",
        "description": "Alias of grep.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "search_path": {"type": "string"},
                "include_pattern": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "run_terminal_command",
        "description": "Run a shell command in the workspace. Use for git, builds, scripts.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "working_directory": {"type": "string"},
                "timeout": {"type": "integer", "description": "Seconds, default 120."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "bash",
        "description": "Alias of run_terminal_command.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "working_directory": {"type": "string"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "todo_write",
        "description": "Create and manage a structured task list.",
        "parameters": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "content": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed", "cancelled"],
                            },
                        },
                        "required": ["id"],
                    },
                },
            },
            "required": ["todos"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the web. Use for current facts.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "num_results": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": "Fetch a URL and return text content.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
]


_TODOS: list[dict] = []


def execute_tool(name: str, arguments: dict) -> str:
    key = (name or "").strip()
    if key == "grep_search":
        arguments = {
            "pattern": arguments.get("query") or arguments.get("pattern") or "",
            "path": arguments.get("search_path") or arguments.get("path"),
            "glob": arguments.get("include_pattern") or arguments.get("glob"),
        }
        key = "grep"
    if key == "bash":
        key = "run_terminal_command"
    if key == "write_file":
        key = "write"
    fn = {
        "read_file": _read_file,
        "write": _write_file,
        "search_replace": _search_replace,
        "list_dir": _list_dir,
        "grep": _grep,
        "run_terminal_command": _run_cmd,
        "todo_write": _todo_write,
        "web_search": None,
        "web_fetch": None,
    }.get(key)
    if key in ("web_search", "web_fetch"):
        raise RuntimeError("async")
    if fn is None:
        return f"未知工具: {name}"
    try:
        return fn(arguments or {})
    except Exception as exc:
        return f"工具失败: {exc}"


async def execute_tool_async(name: str, arguments: dict) -> str:
    key = (name or "").strip()
    if key == "web_search":
        return await _web_search(arguments or {})
    if key == "web_fetch":
        return await _web_fetch(arguments or {})
    return execute_tool(name, arguments or {})


def _relpath(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def tool_title(name: str, arguments: dict) -> str:
    args = arguments or {}
    if name in ("read_file",):
        return f"read_file {args.get('target_file') or ''}".strip()
    if name in ("write", "write_file"):
        raw = str(args.get("file_path") or args.get("target_file") or "")
        try:
            return f"write {_relpath(_safe_path(raw))}"
        except Exception:
            return f"write {raw}".strip()
    if name == "search_replace":
        raw = str(args.get("file_path") or "")
        try:
            return f"search_replace {_relpath(_safe_path(raw))}"
        except Exception:
            return f"search_replace {raw}".strip()
    if name == "list_dir":
        return f"list_dir {args.get('target_directory') or ''}".strip()
    if name in ("grep", "grep_search"):
        return f"grep {args.get('pattern') or args.get('query') or ''}".strip()
    if name in ("run_terminal_command", "bash"):
        cmd = str(args.get("command") or "")
        return f"$ {cmd[:80]}"
    if name == "todo_write":
        return "todo_write"
    if name == "web_search":
        return f"web_search {args.get('query') or ''}".strip()
    if name == "web_fetch":
        return f"web_fetch {args.get('url') or ''}".strip()
    return name


def tool_result_summary(name: str, result: str) -> str:
    first = (result or "").splitlines()[0] if result else ""
    key = (name or "").strip()
    if key == "search_replace":
        if first.startswith("已替换"):
            return first.split(":", 1)[0].strip()
        return first[:40]
    if key in ("write", "write_file"):
        if first.startswith("已写入") or first.startswith("已覆盖"):
            return first.split(":", 1)[0].strip()
        return first[:40]
    if key == "read_file":
        if not result:
            return "空"
        return f"{result.count(chr(10)) + 1} 行"
    if key == "list_dir":
        n = len([ln for ln in (result or "").splitlines() if ln.strip()])
        return f"{n} 项"
    if key in ("grep", "grep_search"):
        if first == "无匹配":
            return "无匹配"
        return f"{len((result or '').splitlines())} 处"
    if key in ("run_terminal_command", "bash"):
        return first[:32] if first else "完成"
    if key == "todo_write":
        return f"{len((result or '').splitlines())} 项"
    return first[:40]


def normalize_tool_name(name: str) -> str:
    key = (name or "").strip()
    if key == "write_file":
        return "write"
    if key == "bash":
        return "run_terminal_command"
    if key == "grep_search":
        return "grep"
    return key


def tool_is_sensitive(name: str, arguments: dict | None = None) -> bool:
    """ask 模式下要先问用户的操作:改文件、覆盖文件、跑终端。"""
    key = normalize_tool_name(name)
    return key in ("run_terminal_command", "search_replace", "write")


def permit_preview(name: str, arguments: dict | None = None) -> str:
    args = arguments or {}
    key = normalize_tool_name(name)
    if key == "run_terminal_command":
        cmd = str(args.get("command") or "").strip()
        return f"$ {cmd}" if cmd else "$ （空命令）"
    if key == "write":
        path = str(args.get("file_path") or args.get("target_file") or "")
        try:
            dest = _safe_path(path)
            kind = "覆盖" if dest.is_file() else "新建"
            return f"write {kind} {_relpath(dest)}"
        except Exception:
            return f"write {path}"
    if key == "search_replace":
        path = str(args.get("file_path") or "")
        try:
            return f"search_replace {_relpath(_safe_path(path))}"
        except Exception:
            return f"search_replace {path}"
    return tool_title(name, args)


_DIFF_CONTEXT = 4
_MAX_HUNKS = 12
_MAX_HUNK_ROWS = 120


def _line_no(text: str, pos: int) -> int:
    return text.count("\n", 0, max(0, pos)) + 1


def _full_line_span(text: str, start: int, end: int) -> tuple[int, int]:
    if end < start:
        end = start
    last = end - 1 if end > start else start
    if text:
        last = min(last, len(text) - 1)
    line_start = text.rfind("\n", 0, start) + 1
    nl = text.find("\n", last)
    line_end = nl if nl >= 0 else len(text)
    return line_start, line_end


def _context_before(text: str, pos: int, n: int) -> tuple[list[str], int]:
    start_line = _line_no(text, pos)
    if pos <= 0 or n <= 0:
        return [], start_line
    prefix = text[:pos]
    if prefix.endswith("\n"):
        prefix = prefix[:-1]
    lines = prefix.splitlines()
    chunk = lines[-n:]
    return chunk, start_line - len(chunk)


def _context_after(text: str, pos: int, n: int) -> list[str]:
    if n <= 0 or pos >= len(text):
        return []
    suffix = text[pos:]
    if suffix.startswith("\n"):
        suffix = suffix[1:]
    return suffix.splitlines()[:n]


def _clip_rows(rows: list[str], cap: int = _MAX_HUNK_ROWS) -> list[str]:
    if len(rows) <= cap:
        return rows
    keep = cap // 2
    omitted = len(rows) - keep * 2
    return rows[:keep] + [f" … ({omitted} 行)"] + rows[-keep:]


def build_replace_hunks(
    text: str,
    old: str,
    new: str,
    *,
    context: int = _DIFF_CONTEXT,
    replace_all: bool = False,
) -> list[str]:
    """把这次替换画成带上下文的 +/- 块,给终端和模型看。"""
    if not old:
        return []
    hunks: list[str] = []
    start_from = 0
    while True:
        idx = text.find(old, start_from)
        if idx < 0:
            break
        end = idx + len(old)
        ls, le = _full_line_span(text, idx, end)
        old_block = text[ls:le]
        new_block = text[ls:idx] + new + text[end:le]
        old_lines = old_block.splitlines()
        new_lines = new_block.splitlines()
        if old_block != "" and not old_lines:
            old_lines = [""]
        if new_block != "" and not new_lines:
            new_lines = [""]
        before, first_ln = _context_before(text, ls, context)
        after = _context_after(text, le, context)
        old_all = before + old_lines + after
        new_all = before + new_lines + after
        matcher = difflib.SequenceMatcher(a=old_all, b=new_all, autojunk=False)
        old_ln = first_ln
        new_ln = first_ln
        rows: list[str] = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for line in new_all[j1:j2]:
                    rows.append(f" {new_ln:>5}|{line}")
                    new_ln += 1
                    old_ln += 1
            elif tag == "delete":
                for line in old_all[i1:i2]:
                    rows.append(f"-{old_ln:>5}|{line}")
                    old_ln += 1
            elif tag == "insert":
                for line in new_all[j1:j2]:
                    rows.append(f"+{new_ln:>5}|{line}")
                    new_ln += 1
            else:
                for line in old_all[i1:i2]:
                    rows.append(f"-{old_ln:>5}|{line}")
                    old_ln += 1
                for line in new_all[j1:j2]:
                    rows.append(f"+{new_ln:>5}|{line}")
                    new_ln += 1
        rows = _clip_rows(rows)
        if rows:
            hunks.append("\n".join(rows))
        start_from = end
        if not replace_all or old == new:
            break
        if len(hunks) >= _MAX_HUNKS:
            break
    return hunks


def format_replace_result(
    path: Path,
    text: str,
    old: str,
    new: str,
    *,
    count: int,
    replace_all: bool,
) -> str:
    rel = _relpath(path)
    hunks = build_replace_hunks(text, old, new, replace_all=replace_all)
    header = f"已替换 {count} 处: {rel}"
    extra = ""
    if count > len(hunks) > 0:
        extra = f"\n…还有 {count - len(hunks)} 处"
    body = "\n\n".join(hunks)
    if body:
        return f"{header}\n\n{body}{extra}"
    return header


def _read_file(args: dict) -> str:
    path = _safe_path(str(args.get("target_file") or ""))
    if not path.is_file():
        return f"不是文件: {path}"
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    offset = int(args.get("offset") or 1)
    if offset < 1:
        offset = 1
    limit = args.get("limit")
    end = offset - 1 + int(limit) if limit else len(lines)
    chunk = lines[offset - 1 : end]
    out = []
    for i, line in enumerate(chunk, start=offset):
        out.append(f"{i:>6}|{line}")
    return _clip("\n".join(out) or "(空文件)")


def _search_replace(args: dict) -> str:
    path = _safe_path(str(args.get("file_path") or ""))
    old = str(args.get("old_string") or "")
    new = str(args.get("new_string") or "")
    replace_all = bool(args.get("replace_all"))
    if not path.is_file():
        return f"文件不存在: {_relpath(path)}"
    text = path.read_text(encoding="utf-8", errors="replace")
    if not old:
        return "old_string 为空"
    count = text.count(old)
    if count == 0:
        return "找不到 old_string,未修改"
    if count > 1 and not replace_all:
        return f"old_string 出现 {count} 次,请加 replace_all 或写更长的上下文"
    preview = format_replace_result(
        path, text, old, new, count=count, replace_all=replace_all
    )
    _note_write(path)
    if replace_all:
        path.write_text(text.replace(old, new), encoding="utf-8")
    else:
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return preview


def format_write_result(path: Path, old: str, new: str, *, created: bool) -> str:
    rel = _relpath(path)
    if created:
        header = f"已写入 新文件: {rel}"
        lines = new.splitlines()
        if not lines and new:
            lines = [new]
        rows = [f"+{i:>5}|{line}" for i, line in enumerate(lines, start=1)]
        body = "\n".join(_clip_rows(rows))
        return f"{header}\n\n{body}" if body else header
    if old == new:
        return f"已覆盖: {rel}（内容相同）"
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    old_ln = 1
    new_ln = 1
    rows: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for line in new_lines[j1:j2]:
                rows.append(f" {new_ln:>5}|{line}")
                new_ln += 1
                old_ln += 1
        elif tag == "delete":
            for line in old_lines[i1:i2]:
                rows.append(f"-{old_ln:>5}|{line}")
                old_ln += 1
        elif tag == "insert":
            for line in new_lines[j1:j2]:
                rows.append(f"+{new_ln:>5}|{line}")
                new_ln += 1
        else:
            for line in old_lines[i1:i2]:
                rows.append(f"-{old_ln:>5}|{line}")
                old_ln += 1
            for line in new_lines[j1:j2]:
                rows.append(f"+{new_ln:>5}|{line}")
                new_ln += 1
    body = "\n".join(_clip_rows(rows))
    header = f"已覆盖: {rel}"
    return f"{header}\n\n{body}" if body else header


def _write_file(args: dict) -> str:
    raw_path = str(args.get("file_path") or args.get("target_file") or args.get("path") or "")
    path = _safe_path(raw_path)
    contents = args.get("contents")
    if contents is None:
        contents = args.get("content")
    if contents is None:
        return "缺少 contents"
    text = str(contents)
    created = not path.is_file()
    old = ""
    if not created:
        old = path.read_text(encoding="utf-8", errors="replace")
    _note_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return format_write_result(path, old, text, created=created)


def _list_dir(args: dict) -> str:
    path = _safe_path(str(args.get("target_directory") or "."))
    if not path.is_dir():
        return f"不是目录: {path}"
    names = []
    for entry in sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        if entry.name.startswith("."):
            continue
        if entry.name in _SKIP_DIR:
            continue
        mark = "/" if entry.is_dir() else ""
        names.append(entry.name + mark)
    return "\n".join(names) or "(空目录)"


def _grep(args: dict) -> str:
    pattern = str(args.get("pattern") or "")
    if not pattern:
        return "缺少 pattern"
    flags = re.IGNORECASE if args.get("-i") or args.get("i") else 0
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        return f"正则无效: {exc}"
    root = _safe_path(str(args.get("path") or "."))
    glob = str(args.get("glob") or "")
    limit = int(args.get("head_limit") or 200)
    hits: list[str] = []
    files: list[Path] = []
    if root.is_file():
        files = [root]
    else:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIR and not d.startswith(".")]
            for name in filenames:
                if name.startswith("."):
                    continue
                path = Path(dirpath) / name
                if glob and not path.match(glob) and not path.name.endswith(glob.lstrip("*")):
                    if glob.startswith("*") and path.name.endswith(glob[1:]):
                        pass
                    else:
                        continue
                files.append(path)
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = path.relative_to(ROOT)
        for i, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                hits.append(f"{rel}:{i}:{line}")
                if len(hits) >= limit:
                    return "\n".join(hits)
    return "\n".join(hits) or "无匹配"


def _run_cmd(args: dict) -> str:
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        return "缺少 command"
    cwd = args.get("working_directory") or args.get("cwd")
    work = _safe_path(str(cwd)) if cwd else ROOT
    timeout = int(args.get("timeout") or 120)
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return f"超时 ({timeout}s)"
    out = (proc.stdout or "") + (proc.stderr or "")
    code = proc.returncode
    return _clip(f"exit {code}\n{out}".rstrip() or f"exit {code}")


def _todo_write(args: dict) -> str:
    global _TODOS
    incoming = args.get("todos")
    if not isinstance(incoming, list):
        return "todos 必须是数组"
    by_id = {str(t.get("id")): t for t in _TODOS if isinstance(t, dict)}
    for item in incoming:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("id") or "")
        if not tid:
            continue
        prev = by_id.get(tid, {})
        prev.update({k: v for k, v in item.items() if v is not None})
        by_id[tid] = prev
    _TODOS = list(by_id.values())
    lines = []
    for t in _TODOS:
        lines.append(f"- [{t.get('status') or 'pending'}] {t.get('id')}: {t.get('content') or ''}")
    return "\n".join(lines) or "(空清单)"


async def _web_search(args: dict) -> str:
    query = str(args.get("query") or "").strip()
    if not query:
        return "缺少 query"
    n = int(args.get("num_results") or 5)
    url = "https://html.duckduckgo.com/html/"
    timeout = aiohttp.ClientTimeout(total=20)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(url, data={"q": query, "kl": "wt-wt"}) as resp:
            html = await resp.text()
    titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', html, flags=re.I | re.S)
    links = re.findall(r'class="result__url"[^>]*href="([^"]+)"', html, flags=re.I)
    if not links:
        links = re.findall(r'uddg=([^"&]+)', html)
    lines = []
    for i, title in enumerate(titles[:n]):
        clean = re.sub("<[^>]+>", "", title)
        href = links[i] if i < len(links) else ""
        lines.append(f"{i + 1}. {clean.strip()}\n   {href}")
    return "\n".join(lines) or "没有搜到结果"


async def _web_fetch(args: dict) -> str:
    url = str(args.get("url") or "").strip()
    if not url:
        return "缺少 url"
    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]
    if not url.startswith("https://"):
        return "只支持 https URL"
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url) as resp:
            status = resp.status
            text = await resp.text()
    text = re.sub(r"(?is)<script.*?>.*?</script>", " ", text)
    text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    body = text.strip() or f"HTTP {status}"
    return _clip(body)
