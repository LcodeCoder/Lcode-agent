"""OpenAI 兼容协议。

运行方式:
    uv run python -m ai.openai_protocol

读 config.json 里的:
    url          基础地址,已经带 /v1
    apiKey       密钥
    requestType  completions = 旧协议, responses = 新协议
    model        用哪个模型

TUI 用 ask_stream():每来一块就 yield ("thinking", 文本)、("answer", 文本)
或 ("usage", 用量 dict)。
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


def headers() -> dict:
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }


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


async def stream_completions(session: aiohttp.ClientSession, prompt: str):
    """旧协议流式:POST /chat/completions, stream=true。"""
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4096,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with session.post(COMPLETIONS_URL, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"completions 失败 HTTP {resp.status}: {body[:500]}")
        async for obj in _iter_sse(resp):
            for kind, text in _pick_stream_pieces(obj):
                yield kind, text


async def stream_responses(session: aiohttp.ClientSession, prompt: str):
    """新协议流式:POST /responses, stream=true。"""
    payload = {
        "model": MODEL,
        "input": prompt,
        "max_output_tokens": 4096,
        "stream": True,
    }
    async with session.post(RESPONSES_URL, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"responses 失败 HTTP {resp.status}: {body[:500]}")
        async for obj in _iter_sse(resp):
            for kind, text in _pick_stream_pieces(obj):
                yield kind, text


async def ask_stream(prompt: str):
    """给 TUI 用:一块一块 yield thinking / answer / usage。"""
    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(timeout=timeout, headers=headers()) as session:
        if REQUEST_TYPE == "responses":
            try:
                async for piece in stream_responses(session, prompt):
                    yield piece
                return
            except RuntimeError:
                pass
        async for piece in stream_completions(session, prompt):
            yield piece


async def ask(prompt: str) -> str:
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
