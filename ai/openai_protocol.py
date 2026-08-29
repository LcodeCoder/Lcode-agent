"""OpenAI 兼容协议。

运行方式:
    uv run python -m ai.openai_protocol

读 config.json 里的:
    url          基础地址,已经带 /v1
    apiKey       密钥
    requestType  completions = 旧协议, responses = 新协议
    model        用哪个模型

TUI 用 ask_stream(messages):每来一块就 yield ("thinking", 文本)、("answer", 文本)
或 ("usage", 用量 dict)。messages 是多轮 [{role, content}, ...]。
本文件单独跑时还是用 ask(),打一句 ping 看通不通。
"""

import asyncio
import json
from pathlib import Path

import aiohttp

CONFIG_PATH = Path(__file__).parent.parent / "config.json"


def load_config() -> dict:
    """读配置;文件没有或坏了就返回空 dict。"""
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


CONFIG = load_config()

BASE_URL = str(CONFIG.get("url") or "").rstrip("/")
API_KEY = str(CONFIG.get("apiKey") or "")
REQUEST_TYPE = str(CONFIG.get("requestType") or "completions").strip().lower()
MODEL = str(CONFIG.get("model") or "deepseek-v4-flash")

# url 已经是 .../v1,这里只加后半段,不要再写 /v1
COMPLETIONS_URL = BASE_URL + "/chat/completions"
RESPONSES_URL = BASE_URL + "/responses"
MODELS_URL = BASE_URL + "/models"

# 拉 /models 失败时的输入预算,宁可偏小也不要按 100 万硬灌
DEFAULT_INPUT_BUDGET = 128_000

_model_limits_cache: dict | None = None


def headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


def _positive_int(*values) -> int:
    for value in values:
        if value is None:
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return 0


def input_budget(context_length: int, max_output: int = 0) -> int:
    """上下文窗口减去输出预留,至少留 1/4 给输入。"""
    if context_length <= 0:
        return DEFAULT_INPUT_BUDGET
    reserve = max_output if max_output > 0 else context_length // 4
    reserve = min(reserve, context_length * 3 // 4)
    return max(1024, context_length - reserve)


async def fetch_model_limits(model: str | None = None) -> dict:
    """GET /models,取出当前模型的 context_length / max_completion_tokens。"""
    global _model_limits_cache
    name = (model or MODEL).strip()
    if _model_limits_cache and _model_limits_cache.get("id") == name:
        return _model_limits_cache
    info = {
        "id": name,
        "context_length": 0,
        "max_output": 0,
        "input_budget": DEFAULT_INPUT_BUDGET,
    }
    if not BASE_URL:
        _model_limits_cache = info
        return info
    timeout = aiohttp.ClientTimeout(total=20)
    try:
        async with aiohttp.ClientSession(timeout=timeout, headers=headers()) as session:
            async with session.get(MODELS_URL) as resp:
                if resp.status != 200:
                    _model_limits_cache = info
                    return info
                payload = await resp.json()
    except Exception:
        _model_limits_cache = info
        return info
    data = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(data, list):
        data = []
    hit = None
    for item in data:
        if isinstance(item, dict) and str(item.get("id") or "") == name:
            hit = item
            break
    if hit:
        info["context_length"] = _positive_int(
            hit.get("context_length"),
            hit.get("context_window"),
            hit.get("max_model_len"),
            hit.get("max_input_tokens"),
        )
        info["max_output"] = _positive_int(
            hit.get("max_completion_tokens"),
            hit.get("max_output_tokens"),
            hit.get("max_tokens"),
        )
        info["input_budget"] = input_budget(info["context_length"], info["max_output"])
    _model_limits_cache = info
    return info


def _extract_usage(obj: dict) -> dict | None:
    """从一块 SSE JSON 里拿出 token 用量;没有就返回 None。"""
    usage = obj.get("usage")
    if isinstance(usage, dict) and usage:
        return usage
    response = obj.get("response")
    if isinstance(response, dict):
        usage = response.get("usage")
        if isinstance(usage, dict) and usage:
            return usage
    return None


def _pick_stream_pieces(obj: dict) -> list[tuple[str, object]]:
    """从一块 SSE JSON 里挑出思考/正文/用量。认不出就返回空列表。"""
    pieces: list[tuple[str, object]] = []
    usage = _extract_usage(obj)

    # 旧协议: choices[0].delta.reasoning_content / content
    # 最后一块常常是 choices=[] 只带 usage
    choices = obj.get("choices")
    if isinstance(choices, list):
        if choices:
            delta = choices[0].get("delta") or {}
            thinking = (
                delta.get("reasoning_content")
                or delta.get("reasoning")
                or delta.get("thinking")
                or ""
            )
            answer = delta.get("content") or ""
            if thinking:
                pieces.append(("thinking", thinking))
            if answer:
                pieces.append(("answer", answer))
        if usage:
            pieces.append(("usage", usage))
        if pieces:
            return pieces

    # 新协议:只吃带 delta 的增量事件,完成事件会带全文,再拼会重复
    # 用量多半在 response.completed 里,没有 delta
    if usage:
        pieces.append(("usage", usage))
    typ = str(obj.get("type") or "")
    if "delta" not in typ:
        return pieces
    delta = obj.get("delta")
    if isinstance(delta, str):
        text = delta
    elif isinstance(delta, dict):
        text = delta.get("text") or delta.get("content") or ""
    else:
        text = ""
    if not text:
        return pieces
    if "reasoning" in typ:
        pieces.append(("thinking", text))
    else:
        pieces.append(("answer", text))
    return pieces


async def _iter_sse(resp: aiohttp.ClientResponse):
    """按行拆 SSE,吐出 data: 后面的 JSON。"""
    buf = ""
    async for raw in resp.content:
        buf += raw.decode("utf-8", errors="ignore")
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                return
            try:
                yield json.loads(payload)
            except json.JSONDecodeError:
                continue


def as_messages(prompt: str | list[dict]) -> list[dict]:
    """单句或已有多轮,都收成 role+content 列表。"""
    if isinstance(prompt, str):
        text = prompt.strip()
        return [{"role": "user", "content": text}] if text else []
    out: list[dict] = []
    for item in prompt:
        role = str(item.get("role") or "")
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant", "system") and content:
            out.append({"role": role, "content": content})
    return out


def _responses_input(messages: list[dict]):
    """responses 单句仍走字符串;带 tool 的走完整 item 列表。"""
    if len(messages) == 1 and messages[0].get("role") == "user" and not messages[0].get("tool_calls"):
        return messages[0].get("content") or ""
    out: list[dict] = []
    for msg in messages:
        if msg.get("type"):
            out.append(msg)
            continue
        if msg.get("role") == "tool":
            out.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.get("tool_call_id") or msg.get("id") or "",
                    "output": msg.get("content") or "",
                }
            )
            continue
        if msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                fn = call.get("function") or {}
                out.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id") or "",
                        "name": fn.get("name") or "",
                        "arguments": fn.get("arguments") or "",
                    }
                )
            if msg.get("content"):
                out.append({"role": "assistant", "content": msg["content"]})
            continue
        out.append({"role": msg.get("role") or "user", "content": msg.get("content") or ""})
    return out


class _ToolAcc:
    def __init__(self) -> None:
        self.by_index: dict[int, dict[str, str]] = {}
        self.by_id: dict[str, dict[str, str]] = {}

    def ingest_completions(self, obj: dict) -> None:
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        delta = choices[0].get("delta") or {}
        for item in delta.get("tool_calls") or []:
            if not isinstance(item, dict):
                continue
            idx = int(item.get("index") or 0)
            slot = self.by_index.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if item.get("id"):
                slot["id"] = str(item["id"])
            fn = item.get("function") or {}
            if fn.get("name"):
                slot["name"] += str(fn["name"])
            if fn.get("arguments"):
                slot["arguments"] += str(fn["arguments"])

    def ingest_responses(self, obj: dict) -> None:
        typ = str(obj.get("type") or "")
        item = obj.get("item")
        if isinstance(item, dict) and (
            "function_call" in str(item.get("type") or "") or item.get("name")
        ):
            call_id = str(item.get("call_id") or item.get("id") or "")
            if call_id:
                slot = self.by_id.setdefault(call_id, {"id": call_id, "name": "", "arguments": ""})
                if item.get("name"):
                    slot["name"] = str(item["name"])
                if item.get("arguments"):
                    slot["arguments"] = str(item["arguments"])
        if "function_call_arguments" in typ:
            call_id = str(obj.get("call_id") or obj.get("item_id") or "")
            if not call_id:
                return
            slot = self.by_id.setdefault(call_id, {"id": call_id, "name": "", "arguments": ""})
            delta = obj.get("delta")
            if isinstance(delta, str):
                slot["arguments"] += delta
            if obj.get("name"):
                slot["name"] = str(obj["name"])
            if obj.get("arguments") and "delta" not in typ:
                slot["arguments"] = str(obj["arguments"])

    def finished(self) -> list[dict[str, str]]:
        rows = list(self.by_index.values()) + list(self.by_id.values())
        out = []
        seen = set()
        for row in rows:
            name = (row.get("name") or "").strip()
            if not name:
                continue
            key = row.get("id") or name
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "id": row.get("id") or key,
                    "name": name,
                    "arguments": row.get("arguments") or "{}",
                }
            )
        return out


async def stream_completions(
    session: aiohttp.ClientSession,
    messages: list[dict],
    tools: list[dict] | None = None,
):
    """旧协议流式:POST /chat/completions, stream=true。"""
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 4096,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    acc = _ToolAcc()
    async with session.post(COMPLETIONS_URL, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"completions 失败 HTTP {resp.status}: {body[:500]}")
        async for obj in _iter_sse(resp):
            acc.ingest_completions(obj)
            for kind, text in _pick_stream_pieces(obj):
                yield kind, text
    calls = acc.finished()
    if calls:
        yield "tool_calls", calls


async def stream_responses(
    session: aiohttp.ClientSession,
    messages: list[dict],
    tools: list[dict] | None = None,
):
    """新协议流式:POST /responses, stream=true。"""
    payload = {
        "model": MODEL,
        "input": _responses_input(messages),
        "max_output_tokens": 4096,
        "stream": True,
    }
    if tools:
        payload["tools"] = tools
    acc = _ToolAcc()
    async with session.post(RESPONSES_URL, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"responses 失败 HTTP {resp.status}: {body[:500]}")
        async for obj in _iter_sse(resp):
            acc.ingest_responses(obj)
            for kind, text in _pick_stream_pieces(obj):
                yield kind, text
    calls = acc.finished()
    if calls:
        yield "tool_calls", calls


async def ask_stream(prompt: str | list[dict], tools: list[dict] | None = None):
    """给 TUI 用:一块一块 yield thinking / answer / usage / tool_calls。"""
    if isinstance(prompt, str):
        messages = as_messages(prompt)
    else:
        messages = list(prompt)
    if not messages:
        return
    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(timeout=timeout, headers=headers()) as session:
        if tools:
            try:
                async for piece in stream_completions(session, messages, tools):
                    yield piece
                return
            except RuntimeError:
                pass
            async for piece in stream_responses(session, messages, responses_tools_from(tools)):
                yield piece
            return
        if REQUEST_TYPE == "responses":
            try:
                async for piece in stream_responses(session, messages):
                    yield piece
                return
            except RuntimeError:
                pass
        async for piece in stream_completions(session, messages):
            yield piece


def responses_tools_from(openai_tools: list[dict]) -> list[dict]:
    out = []
    for item in openai_tools:
        fn = item.get("function") if item.get("type") == "function" else item
        if not isinstance(fn, dict):
            continue
        name = fn.get("name") or item.get("name")
        if not name:
            continue
        out.append(
            {
                "type": "function",
                "name": name,
                "description": fn.get("description") or item.get("description") or "",
                "parameters": fn.get("parameters") or item.get("parameters") or {},
            }
        )
    return out


async def ask(prompt: str | list[dict]) -> str:
    """非流式,给本文件单独测试用。思考和正文拼在一起。"""
    thinking = []
    answer = []
    async for kind, text in ask_stream(prompt):
        if kind == "usage":
            continue
        if kind == "thinking":
            thinking.append(text)
        else:
            answer.append(text)
    text = "".join(answer).strip()
    if not text and thinking:
        text = "".join(thinking).strip()
    return text


async def main() -> None:
    if not BASE_URL or not API_KEY:
        raise SystemExit("config.json 里缺少 url 或 apiKey")

    print("url   =", BASE_URL)
    print("协议  =", REQUEST_TYPE)
    print("模型  =", MODEL)
    print()

    print("流式:")
    async for kind, text in ask_stream("只回复一个词: pong"):
        print(f"  [{kind}] {text!r}")
    print("通了")


if __name__ == "__main__":
    asyncio.run(main())
