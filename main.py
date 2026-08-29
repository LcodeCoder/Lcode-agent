"""一个最小的 Textual TUI agent 骨架。

运行方式:
    uv run main.py               普通运行
    uv run textual run main.py   开发模式(多一个 dev console)

这个文件演示了 Textual 的五个核心概念:
    1. App 子类 = 整个应用
    2. compose() = 声明界面有哪些部件
    3. on_<部件>_<事件> = 事件处理
    4. @work 装饰器 = 后台任务(不卡 UI)
    5. 内联 CSS = 布局和样式
"""

import asyncio
import json
import math
import time
from pathlib import Path

from rich.console import RenderableType
from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.reactive import reactive
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Button, Collapsible, Footer, Input, Label, Static
from textual.worker import get_current_worker

from ai.compress import prepare_context
from ai.openai_protocol import ask_stream, fetch_model_limits
from ai.store import Store

# config.json 的路径:与 main.py 同目录
CONFIG_PATH = Path(__file__).parent / "config.json"


def load_config() -> dict:
    """读取 config.json;文件缺失或格式错误时返回空 dict,程序不会崩溃。"""
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


CONFIG = load_config()


def _est_tokens(text: str) -> int:
    """本地粗估 token:汉字约 1 个,英文约 4 字符 1 个。接口正式用量到了会再校准。"""
    if not text:
        return 0
    cjk = 0
    other = 0
    for ch in text:
        if ord(ch) >= 0x2E80:
            cjk += 1
        else:
            other += 1
    return cjk + (other + 3) // 4


# ---------- 欢迎横幅 ----------

# "LCODE" 细体:每个字母 5 列宽、5 行高,用 █▀▄ 勾边,不套框
_LETTERS: dict[str, list[str]] = {
    "L": ["█    ", "█    ", "█    ", "█    ", "█▄▄▄▄"],
    "C": ["█▀▀▀▄", "█    ", "█    ", "█    ", "█▄▄▄▀"],
    "O": ["▄▀▀▀▄", "█   █", "█   █", "█   █", "▀▄▄▄▀"],
    "D": ["█▀▀▀▄", "█   █", "█   █", "█   █", "█▄▄▄▀"],
    "E": ["█▀▀▀▀", "█    ", "█▀▀▀ ", "█    ", "█▄▄▄▄"],
}

# 字母配色:L 黄色,CODE 灰色
_YELLOW = "#f5d90a"
_GREY = "#7a7f8a"

# 中国结配色:红绳 + 金线
_RED = "#e33333"
_GOLD = "#f5d90a"

# 中国结:11 行 × 7 列,中轴第 4 格,跟 5 行字标对齐。短行空格必须留够,否则中轴会跳。
_KNOT_AXIS = 3
_KNOT: list[str] = [
    "   ║   ",
    "  ╔█╗  ",
    "╔═╝█╚═╗",
    "║ ╔█╗ ║",
    "╚═╗█╔═╝",
    "  ║█║  ",
    "╔═╝█╚═╗",
    "║ ╚█╝ ║",
    "╚═╗█╔═╝",
    " ╚███╝ ",
    "  ║ ║  ",
]
_GOLD_DIM = "#8a6a08"
_GOLD_LIT = "#fff3a0"
_RED_DIM = "#8a1c1c"
_RED_LIT = "#ff6a6a"


def _lcode_word() -> Text:
    """细体 LCODE:L 黄色,CODE 灰色,字母间空 2 格。"""
    lines: list[Text | str] = []
    for y in range(5):
        if y:
            lines.append("\n")
        row = Text()
        for i, letter in enumerate("LCODE"):
            if i:
                row.append("  ")
            row.append(_LETTERS[letter][y], style=_YELLOW if letter == "L" else _GREY)
        lines.append(row)
    return Text.assemble(*lines)


def _lerp_hex(dark: str, lit: str, k: float) -> str:
    k = max(0.0, min(1.0, k))
    dr, dg, db = int(dark[1:3], 16), int(dark[3:5], 16), int(dark[5:7], 16)
    lr, lg, lb = int(lit[1:3], 16), int(lit[3:5], 16), int(lit[5:7], 16)
    r = int(dr + (lr - dr) * k)
    g = int(dg + (lg - dg) * k)
    b = int(db + (lb - db) * k)
    return f"#{r:02x}{g:02x}{b:02x}"


def _wind_lit(t: float, row: int, col: int) -> float:
    """风从斜上方扫过,亮度 0~1,结身不动,只是光在绳上走。"""
    wave = math.sin(t * 1.7 - row * 0.45 - col * 0.22)
    slow = math.sin(t * 0.55 + row * 0.12)
    k = 0.5 + 0.5 * (0.72 * wave + 0.28 * slow)
    return max(0.0, min(1.0, k))


def _chinese_knot(t: float = 0.0) -> Text:
    """中国结挂着不动;光在红绳金线上走,底穗用粗细变化像被风吹,不整块挪位置。"""
    knot = Text(no_wrap=True, overflow="crop")
    last = len(_KNOT) - 1
    for i, line in enumerate(_KNOT):
        if i:
            knot.append("\n")
        chars = list(line)
        if i == last:
            # 穗子位置不动,只在 ║ / │ 之间换,像线被风吹得忽明忽细
            left_n = math.sin(t * 2.05)
            right_n = math.sin(t * 2.05 + 1.3)
            chars[2] = "│" if left_n > 0.25 else "║"
            chars[4] = "│" if right_n > 0.25 else "║"
        for j, ch in enumerate(chars):
            if ch == " ":
                knot.append(" ")
                continue
            glow = _wind_lit(t, i, j)
            if j == _KNOT_AXIS or i in (0, last) or ch == "█":
                knot.append(ch, style=_lerp_hex(_GOLD_DIM, _GOLD_LIT, glow))
            else:
                knot.append(ch, style=_lerp_hex(_RED_DIM, _RED_LIT, glow))
    return knot


def _cwd_display() -> str:
    """当前文件夹路径;家目录前缀缩写成 ~。"""
    cwd = str(Path.cwd())
    home = str(Path.home())
    if cwd.startswith(home):
        cwd = "~" + cwd[len(home):]
    return cwd


def _lcode_mark(version: str) -> Table:
    """版本号贴着字标上方;路径下面紧跟状态、退出键、当前模型。"""
    brand = Text()
    brand.append("Lcode agent", style="bold")
    brand.append(f"  v{version}", style="dim")

    status = Text()
    status.append("◆ ", style=_RED)
    status.append("中国结", style=f"bold {_RED}")
    status.append("已挂好！", style=f"bold {_YELLOW}")
    status.append("    ", style="dim")
    status.append("Ctrl+Q 退出", style="dim")

    block = Table.grid(expand=False)
    block.add_row(brand)
    block.add_row(_lcode_word())
    block.add_row(Text())
    block.add_row(Text(_cwd_display(), style="dim"))
    block.add_row(status)
    model = str(CONFIG.get("model") or "")
    if model:
        # "当前模型:" 是 str,Text(...) 是对象,str + Text 会报 TypeError
        # 字重跟「中国结已挂好」一样用 bold,颜色另起一套
        model_line = Text()
        model_line.append("当前模型: ", style="bold cyan")
        model_line.append(model, style=f"bold {_YELLOW}")
        block.add_row(model_line)
    return block


def _welcome_banner(version: str, t: float = 0.0) -> RenderableType:
    """欢迎横幅:左边字标,右边中国结随风轻摆。"""
    art = Table.grid(padding=(0, 3), expand=False, pad_edge=False)
    art.add_column(vertical="top")
    art.add_column(vertical="top", no_wrap=True)
    art.add_row(_lcode_mark(version), _chinese_knot(t))
    return art


class Hero(Static):
    """欢迎横幅:躺在对话流最上面,往下滚就滑走。"""

    def on_mount(self) -> None:
        self._t0 = time.monotonic()
        version = getattr(self.app, "VERSION", "0.0.0")
        self.update(_welcome_banner(version, 0.0))
        self.set_interval(0.08, self._tick)

    def _tick(self) -> None:
        # 滚出视口就别再重绘,省刷新
        parent = self.parent
        if parent is not None and getattr(parent, "scroll_offset", None) is not None:
            if parent.scroll_offset.y >= max(1, self.outer_size.height):
                return
        version = getattr(self.app, "VERSION", "0.0.0")
        self.update(_welcome_banner(version, time.monotonic() - self._t0))


class ChatLog(VerticalScroll):
    """对话区:用户句、思考折叠、正文,都能点选展开。"""

    can_focus = True

    def compose(self) -> ComposeResult:
        yield Hero(id="hero")


class UserTurn(Static):
    """用户说的那一句。"""

    DEFAULT_CSS = """
    UserTurn {
        width: 1fr;
        height: auto;
        background: ansi_default;
        text-wrap: wrap;
        margin-bottom: 0;
    }
    """

    def __init__(self, prompt: str, **kwargs) -> None:
        body = Text()
        body.append("您: ", style="bold cyan")
        body.append(prompt)
        super().__init__(body, **kwargs)


class AgentTurn(Widget):
    """一轮回复:等待动画、默认折叠的思考、正文。"""

    DEFAULT_CSS = """
    AgentTurn {
        width: 1fr;
        height: auto;
        layout: vertical;
        background: ansi_default;
        margin: 0 0 1 0;
    }
    AgentTurn > #who, AgentTurn > #wait {
        width: 1fr;
        height: auto;
        background: ansi_default;
        text-wrap: wrap;
    }
    AgentTurn > #thinking {
        width: 1fr;
        height: auto;
        background: ansi_default;
        border: none;
        padding: 0;
        margin: 0 0 1 0;
    }
    AgentTurn > #thinking.-collapsed > Contents {
        display: none;
    }
    AgentTurn Collapsible Contents {
        width: 1fr;
        height: auto;
        padding: 0;
        background: ansi_default;
    }
    AgentTurn CollapsibleTitle {
        width: auto;
        height: 1;
        background: ansi_default;
        padding: 0 1 0 0;
        color: #d4bc0c;
        text-style: bold;
    }
    AgentTurn CollapsibleTitle:hover {
        background: ansi_default;
        color: #f5d90a;
    }
    AgentTurn CollapsibleTitle:focus {
        background: ansi_default;
        color: #f5d90a;
        text-style: bold;
    }
    AgentTurn #thinking-body {
        width: 1fr;
        height: auto;
        background: ansi_default;
        text-wrap: wrap;
        color: grey;
        text-style: italic;
        padding: 0 0 0 2;
        margin: 0 0 1 0;
    }
    AgentTurn > #answer {
        width: 1fr;
        height: auto;
        background: ansi_default;
        text-wrap: wrap;
        margin: 0;
        padding: 0;
    }
    """

    def compose(self) -> ComposeResult:
        yield Static(Text("Lcode:", style="bold magenta"), id="who")
        yield Static(id="wait")
        yield Collapsible(
            Static(id="thinking-body"),
            title="思考",
            collapsed=True,
            collapsed_symbol="▶",
            expanded_symbol="▼",
            id="thinking",
        )
        yield Static(id="answer")

    def on_mount(self) -> None:
        self._thinking_cache = ""
        self._answer_cache = ""
        self.query_one("#who").display = False
        self.query_one("#thinking").display = False
        self.query_one("#answer").display = False

    def _set_thinking_title(self, elapsed: float, tokens: int) -> None:
        box = self.query_one("#thinking", Collapsible)
        if not box.display:
            return
        # 标题只统计思考本身,不要把正文 token 算进来
        box.title = f"思考  {elapsed:.1f}s" + (f"  {tokens}" if tokens else "")

    def _flush_thinking(self) -> None:
        self.query_one("#thinking-body", Static).update(
            Text(self._thinking_cache, style="dim italic") if self._thinking_cache else Text()
        )

    def on_collapsible_expanded(self, event: Collapsible.Expanded) -> None:
        event.stop()
        self._flush_thinking()

    def show_wait(self, text: Text) -> None:
        self.query_one("#who").display = False
        wait = self.query_one("#wait", Static)
        wait.display = True
        wait.update(text)
        self.query_one("#thinking").display = False
        self.query_one("#answer").display = False

    def show_stream(
        self,
        thinking: str,
        answer: str,
        *,
        elapsed: float = 0.0,
        out_tokens: int = 0,
    ) -> None:
        self.query_one("#wait", Static).display = False
        self.query_one("#who", Static).display = True
        box = self.query_one("#thinking", Collapsible)
        if thinking:
            box.display = True
            self._thinking_cache = thinking
            self._set_thinking_title(elapsed, out_tokens)
            # 折叠时只改标题;展开才写入思考正文,避免正文和思考糊成一块
            if not box.collapsed:
                self._flush_thinking()
        else:
            box.display = False
        ans = self.query_one("#answer", Static)
        if answer:
            ans.display = True
            if answer != self._answer_cache:
                self._answer_cache = answer
                body = Text(no_wrap=False, overflow="fold")
                body.append(answer)
                ans.update(body)
        else:
            ans.display = False

    def pulse_title(self, elapsed: float, out_tokens: int) -> None:
        """思考折叠时标题上的秒数和 token 也要跟着走。"""
        self._set_thinking_title(elapsed, out_tokens)

    def show_error(self, message: str) -> None:
        self.query_one("#wait", Static).display = False
        self.query_one("#thinking").display = False
        self.query_one("#who", Static).display = True
        ans = self.query_one("#answer", Static)
        ans.display = True
        ans.update(Text(f"请求失败: {message}"))

    def show_empty(self) -> None:
        self.query_one("#wait", Static).display = False
        self.query_one("#thinking").display = False
        self.query_one("#who", Static).display = True
        ans = self.query_one("#answer", Static)
        ans.display = True
        ans.update(Text("(空回复)", style="dim"))

    def show_interrupted(self, thinking: str, answer: str) -> None:
        """Esc / Ctrl+C 打断后留下已到的字,并标明已打断。"""
        self.query_one("#wait", Static).display = False
        self.query_one("#who", Static).display = True
        box = self.query_one("#thinking", Collapsible)
        if thinking:
            box.display = True
            self._thinking_cache = thinking
            self._set_thinking_title(0.0, 0)
        else:
            box.display = False
        ans = self.query_one("#answer", Static)
        ans.display = True
        body = Text(no_wrap=False, overflow="fold")
        if answer:
            body.append(answer)
            body.append("\n")
        body.append("(已打断)", style="dim")
        self._answer_cache = answer + "\n(已打断)"
        ans.update(body)


class QueueItem(Horizontal):
    """输入框上方的一条排队稿:左边预览,右边编辑/发送图标。"""

    DEFAULT_CSS = """
    QueueItem {
        width: 1fr;
        height: 3;
        layout: horizontal;
        background: ansi_default;
        border: round grey;
        margin: 0 1 1 1;
        padding: 0 0 0 1;
        align: left middle;
    }
    QueueItem #q-text {
        width: 1fr;
        height: 1;
        background: ansi_default;
        text-wrap: nowrap;
        overflow: hidden;
        padding: 0 1 0 0;
    }
    QueueItem #q-input {
        width: 1fr;
        height: 1;
        background: ansi_default;
        border: none;
        padding: 0 1 0 0;
        margin: 0;
    }
    QueueItem #q-edit, QueueItem #q-send {
        width: 3;
        min-width: 3;
        height: 3;
        border: none;
        background: ansi_default;
        padding: 0;
        margin: 0;
    }
    """

    class Send(Message):
        def __init__(self, ticket_id: int) -> None:
            super().__init__()
            self.ticket_id = ticket_id

    class Edited(Message):
        def __init__(self, ticket_id: int, text: str) -> None:
            super().__init__()
            self.ticket_id = ticket_id
            self.text = text

    def __init__(self, ticket_id: int, text: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.ticket_id = ticket_id
        self._text = text

    @property
    def text(self) -> str:
        return self._text

    def compose(self) -> ComposeResult:
        yield Static(self._text, id="q-text")
        yield Button("✎", id="q-edit", compact=True, tooltip="编辑")
        yield Button("➤", id="q-send", compact=True, tooltip="发送")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "q-edit":
            self._start_edit()
        elif event.button.id == "q-send":
            sender = getattr(self.app, "force_send_queued", None)
            if callable(sender):
                sender(self.ticket_id)

    def _start_edit(self) -> None:
        if self.query("#q-input"):
            self.query_one("#q-input", Input).focus()
            return
        self.query_one("#q-text").display = False
        field = Input(value=self._text, id="q-input")
        self.mount(field, before=self.query_one("#q-edit"))
        field.focus()

    def _finish_edit(self, value: str) -> None:
        text = value.strip() or self._text
        self._text = text
        label = self.query_one("#q-text", Static)
        label.update(text)
        label.display = True
        if self.query("#q-input"):
            self.query_one("#q-input").remove()
        self.post_message(self.Edited(self.ticket_id, text))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "q-input":
            return
        event.stop()
        self._finish_edit(event.value)

    def on_input_blurred(self, event: Input.Blurred) -> None:
        if event.input.id != "q-input":
            return
        event.stop()
        self._finish_edit(event.value)


class QueueList(Vertical):
    """输入框上方的排队弹窗列表,有几条就显示几条。"""

    DEFAULT_CSS = """
    QueueList {
        width: 1fr;
        height: auto;
        background: ansi_default;
        display: none;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._items: list[QueueItem] = []

    def enqueue(self, ticket_id: int, text: str) -> None:
        item = QueueItem(ticket_id, text)
        self._items.append(item)
        self.display = True
        self.mount(item)

    def _sync_display(self) -> None:
        self.display = bool(self._items)

    def take(self, ticket_id: int) -> str | None:
        for i, item in enumerate(self._items):
            if item.ticket_id == ticket_id:
                text = item.text
                self._items.pop(i)
                item.remove()
                self._sync_display()
                return text
        return None

    def pop_front(self) -> str | None:
        if not self._items:
            return None
        item = self._items.pop(0)
        text = item.text
        item.remove()
        self._sync_display()
        return text

    def move_front(self, ticket_id: int) -> None:
        idx = next(
            (i for i, item in enumerate(self._items) if item.ticket_id == ticket_id),
            -1,
        )
        if idx <= 0:
            return
        item = self._items.pop(idx)
        self._items.insert(0, item)
        others = [c for c in self.children if c is not item]
        if others:
            self.move_child(item, before=others[0])


class AgentFooter(Footer):
    """底部栏:左边模型名和 token,右边仍是快捷键 / palette。"""

    meta = reactive("")

    def compose(self) -> ComposeResult:
        yield Label(self.meta, id="footer-meta")
        yield from super().compose()

    def watch_meta(self, value: str) -> None:
        try:
            self.query_one("#footer-meta", Label).update(value)
        except Exception:
            pass


class AgentApp(App):
    """一个聊天风格的终端 agent 外壳。"""

    # 窗口标题,显示在 Header 里
    TITLE = CONFIG.get("name", "Agent TUI")
    # agent 版本号,来自 config.json,欢迎语里会显示
    VERSION = CONFIG.get("version", "0.0.0")

    BINDINGS = [
        Binding("escape", "interrupt", "打断", show=False, priority=True),
        Binding("ctrl+c", "interrupt_or_quit", "打断", show=False, priority=True),
    ]

    # 内联样式表。Textual 用 CSS 描述布局和外观。
    # 颜色用十六进制值或内置色名(grey/white 等)都可以。
    #
    # 背景必须用 ansi_default,不能用 transparent:
    #   transparent 的 RGB 是 (0,0,0)、alpha 是 0;Textual 画底时会丢掉 alpha,
    #   变成纯黑 #000000,于是日志区四周、输入框左右会出现一圈黑边。
    #   ansi_default 发给终端的是"用你自己的底色"(SGR 49),终端透明底才能透出来。
    CSS = """
    App {
        background: ansi_default;
    }
    Screen {
        background: ansi_default;
    }
    #composer {
        dock: bottom;
        height: auto;
        background: ansi_default;
        margin-bottom: 1;          /* 给底部 Footer 留一行 */
    }
    #prompt {
        background: ansi_default;
        padding: 0 1;              /* 覆盖默认 padding: 0 2,否则左右各空 2 格,透出黑底 */
        margin-bottom: 0;
        border-top: tall grey;     /* 上边框:灰色 */
        border-bottom: tall grey;  /* 下边框:灰色 */
        border-left: none;         /* 去掉左边竖线 */
        border-right: none;        /* 去掉右边竖线 */
    }
    #prompt:focus {
        background: ansi_default;
        background-tint: ansi_default;  /* 关掉默认的 $foreground 5% 着色,否则聚焦时又变成实心色块 */
        border-top: tall grey;     /* 聚焦时同样只留上下两条灰线 */
        border-bottom: tall grey;
        border-left: none;
        border-right: none;
    }
    ChatLog {
        background: ansi_default;
        border: none;
        padding: 1 1;
        overflow-x: hidden;
        overflow-y: auto;
        scrollbar-background: ansi_default;
        scrollbar-color: grey;
        scrollbar-size-vertical: 1;
        scrollbar-corner-color: ansi_default;
    }
    ChatLog:focus {
        background: ansi_default;
        background-tint: ansi_default;
    }
    ChatLog Collapsible {
        width: 1fr;
        height: auto;
        background: ansi_default;
        border: none;
        padding: 0;
    }
    ChatLog Collapsible.-collapsed Contents {
        display: none;
    }
    ChatLog CollapsibleTitle {
        width: auto;
        background: ansi_default;
    }
    Footer {
        background: ansi_default;  /* 底部状态栏跟终端底色走,不留实心色块 */
    }
    FooterKey {
        background: ansi_default;
    }
    #footer-meta {
        width: auto;
        height: 1;
        padding: 0 1;
        color: grey;
        background: ansi_default;
        text-wrap: nowrap;
    }
    Hero {
        width: auto;
        height: auto;
        background: ansi_default;
        padding: 0 0 1 0;
        overflow-x: hidden;
        overflow-y: hidden;
    }
    """

    def __init__(self, *args, **kwargs) -> None:
        # 必须开原生 ANSI 色:默认主题会把 ansi_default 转成 Monokai 的 #0c0c0c,看起来仍是黑底。
        kwargs.setdefault("ansi_color", True)
        super().__init__(*args, **kwargs)
        self._committed_in = 0
        self._committed_out = 0
        self._live_in = 0
        self._live_out = 0
        self._got_official = False
        self._current_prompt = ""
        self._waiting = False
        self._wait_timer: Timer | None = None
        self._wait_t0 = 0.0
        self._active_turn: AgentTurn | None = None
        self._thinking_text = ""
        self._answer_text = ""
        self._store = Store()
        self._session_id = self._store.open_or_create()
        self._ticket_seq = 0
        self._busy = False
        self._hold_queue = False
        self._pending_prompt: str | None = None

    # compose() 返回界面上所有部件,从上到下、按 yield 顺序排列。
    # 部件可以带 id(如 id="output"),之后用 query_one("#output") 精准拿到它。
    def compose(self) -> ComposeResult:
        yield ChatLog(id="output")                                # 欢迎横幅在对话流里,往下滚就看不见
        with Vertical(id="composer"):
            yield QueueList(id="queue")
            yield Input(placeholder="Ask the Lcode something, then Enter, bro.", id="prompt")
        yield AgentFooter()                                       # 底部:模型 + token,右边 palette

    # on_mount 在界面第一次渲染完成后调用,是初始化的好地方。
    def on_mount(self) -> None:
        # 把键盘焦点放到输入框上,这样打开就能直接打字
        self.query_one(Input).focus()
        self._refresh_footer_meta()
        self._restore_history()
        self._load_model_limits()

    @work
    async def _load_model_limits(self) -> None:
        """按模型 context_length 的百分比自动 compact,和 Grok 一样。"""
        info = await fetch_model_limits()
        window = int(info.get("context_length") or info.get("input_budget") or 128_000)
        try:
            percent = int(CONFIG.get("autoCompactPercent") or 85)
        except (TypeError, ValueError):
            percent = 85
        self._store.apply_window(window, percent)
        self._refresh_footer_meta()

    @work
    async def _restore_history(self) -> None:
        """把当前 session 里已有的对话挂回画面。"""
        chat = self.query_one(ChatLog)
        for msg in self._store.list_messages(self._session_id):
            if msg.role == "user":
                await chat.mount(UserTurn(msg.content))
            elif msg.role == "assistant":
                turn = AgentTurn()
                await chat.mount(turn)
                turn.show_stream(
                    msg.thinking,
                    msg.content,
                    elapsed=0.0,
                    out_tokens=_est_tokens(msg.thinking),
                )
                turn._thinking_cache = msg.thinking
        self._stick_bottom()

    # 事件处理:方法名遵循 on_<部件类型>_<事件名> 的约定,Textual 会自动绑定。
    # Input.Submitted 表示用户在输入框按了回车。
    def on_input_submitted(self, event: Input.Submitted) -> None:
        prompt = event.value.strip()          # event.value 是输入框当前内容
        if not prompt:                        # 空输入直接忽略
            return
        event.input.value = ""                # 清空输入框,准备下一次输入
        if self._is_generating():
            self._enqueue(prompt)
            return
        self._current_prompt = prompt
        self._begin_turn(prompt)

    def _enqueue(self, text: str) -> None:
        self._ticket_seq += 1
        self.query_one(QueueList).enqueue(self._ticket_seq, text)

    def _kickoff(self, text: str) -> None:
        self._current_prompt = text
        self._begin_turn(text)

    def _send_next_queued(self) -> None:
        if self._hold_queue or self._is_generating():
            return
        text = self.query_one(QueueList).pop_front()
        if not text:
            return
        self._kickoff(text)

    def force_send_queued(self, ticket_id: int) -> None:
        """队列上点发送:打断当前回答,立刻发出这一条。"""
        text = self.query_one(QueueList).take(ticket_id)
        if not text:
            return
        if not self._is_generating():
            self._hold_queue = False
            self._pending_prompt = None
            self._kickoff(text)
            return
        self._pending_prompt = text
        self._hold_queue = True
        self.action_interrupt()

    def on_queue_item_send(self, event: QueueItem.Send) -> None:
        event.stop()
        self.force_send_queued(event.ticket_id)

    def on_queue_item_edited(self, event: QueueItem.Edited) -> None:
        event.stop()

    def _is_generating(self) -> bool:
        return (
            self._busy
            or self._waiting
            or any(
                worker.group == "agent" and worker.is_running for worker in self.workers
            )
        )

    def action_interrupt(self) -> None:
        """打断当前这一轮生成,不自动发队列里的下一条。"""
        if not self._is_generating():
            return
        if self._pending_prompt is None:
            self._hold_queue = True
        self.workers.cancel_group(self, "agent")
        self._waiting = False
        self._stop_turn_timer()

    def action_interrupt_or_quit(self) -> None:
        """生成中 Ctrl+C 打断;空闲时沿用 Textual 的退出提示。"""
        if self._is_generating():
            self.action_interrupt()
            return
        self.action_help_quit()

    @work
    async def _begin_turn(self, prompt: str) -> None:
        """先挂好这一轮的气泡,再开等待动画和模型请求。"""
        self._busy = True
        try:
            chat = self.query_one(ChatLog)
            await chat.mount(UserTurn(prompt))
            turn = AgentTurn()
            await chat.mount(turn)
            self._active_turn = turn
            self._start_turn()
            self._stick_bottom()
            self.run_agent(prompt)
        except Exception:
            self._busy = False
            raise

    # 等待时轮换这两句;点点自己滚,颜色来回亮暗,做出微微发光
    _WAIT_PHRASES = ("客官请稍等", "哎呀！马上就好", "这LLM太会偷懒了，稍等老板", "快马加鞭啊", "冲冲冲")
    _WAIT_GLOW = (
        "#7a6c08",
        "#a8940a",
        "#d4bc0c",
        "#f5d90a",
        "#ffe44d",
        "#fff6b0",
        "#ffe44d",
        "#f5d90a",
        "#d4bc0c",
        "#a8940a",
    )

    def _paint_wait(self, elapsed: float) -> Text:
        """等待行:文字亮暗闪,点点 1~3 循环跳,后面跟秒数。"""
        phrase = self._WAIT_PHRASES[int(elapsed // 2) % len(self._WAIT_PHRASES)]
        dots = "." * (1 + int(elapsed * 4) % 3)
        glow = self._WAIT_GLOW[int(elapsed * 10) % len(self._WAIT_GLOW)]
        wait = Text()
        wait.append("Lcode: ", style="bold magenta")
        wait.append(phrase, style=f"bold {glow}")
        wait.append(f"{dots:<3}", style=f"bold {glow}")
        wait.append(f"  {elapsed:.1f}s", style="dim")
        return wait

    def _in_tokens(self) -> int:
        return self._committed_in + self._live_in

    def _out_tokens(self) -> int:
        return self._committed_out + self._live_out

    def _start_turn(self) -> None:
        """本轮开始:立刻把输入 token 估上,等待动画和标题定时器一起跑。"""
        self._stop_turn_timer()
        self._waiting = True
        self._got_official = False
        self._thinking_text = ""
        self._answer_text = ""
        self._wait_t0 = time.monotonic()
        self._live_in = _est_tokens(self._current_prompt)
        self._live_out = 0
        # run_agent 里会按整段历史再估一遍 ↑
        self._refresh_footer_meta()
        self._tick_turn()
        self._wait_timer = self.set_interval(0.08, self._tick_turn)

    def _stop_turn_timer(self) -> None:
        if self._wait_timer is not None:
            self._wait_timer.stop()
            self._wait_timer = None

    def _commit_live_usage(self) -> None:
        self._committed_in += self._live_in
        self._committed_out += self._live_out
        self._live_in = 0
        self._live_out = 0
        self._refresh_footer_meta()

    def _tick_turn(self) -> None:
        if self._active_turn is None:
            return
        elapsed = time.monotonic() - self._wait_t0
        if self._waiting:
            self._active_turn.show_wait(self._paint_wait(elapsed))
        else:
            self._active_turn.pulse_title(elapsed, _est_tokens(self._thinking_text))
        self._stick_bottom()

    def _stick_bottom(self) -> None:
        self.query_one(ChatLog).scroll_end(animate=False)

    def _fmt_tok(self, n: int) -> str:
        n = max(0, int(n))
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}m".replace(".0m", "m")
        if n >= 10_000:
            return f"{n // 1000}k"
        if n >= 1000:
            return f"{n / 1000:.1f}k".replace(".0k", "k")
        return str(n)

    def _refresh_footer_meta(self) -> None:
        model = str(CONFIG.get("model") or "")
        inp = self._in_tokens()
        out = self._out_tokens()
        parts = []
        if model:
            parts.append(model)
        parts.append(f"↑ {inp}")
        parts.append(f"↓ {out}")
        parts.append(f"tot {inp + out}")
        try:
            used = self._store.context_tokens(self._session_id)
        except Exception:
            used = 0
        window = int(getattr(self._store, "model_window", 0) or 0)
        if window:
            parts.append(f"{self._fmt_tok(used)}/{self._fmt_tok(window)}")
        self.query_one(AgentFooter).meta = "  ·  ".join(parts)

    def _set_live_out(self, thinking: str, answer: str) -> None:
        est = _est_tokens(thinking) + _est_tokens(answer)
        if self._got_official:
            self._live_out = max(self._live_out, est)
        else:
            self._live_out = est
        self._refresh_footer_meta()

    def _apply_usage(self, usage: object) -> None:
        if not isinstance(usage, dict):
            return

        def _num(*keys: str) -> int:
            for key in keys:
                value = usage.get(key)
                if value is None:
                    continue
                try:
                    return int(value)
                except (TypeError, ValueError):
                    continue
            return 0

        inp = _num("prompt_tokens", "input_tokens", "input")
        out = _num("completion_tokens", "output_tokens", "output")
        if inp == 0 and out == 0:
            return
        self._got_official = True
        if inp:
            self._live_in = inp
        if out:
            self._live_out = max(out, self._live_out)
        self._refresh_footer_meta()

    # @work 把方法放到后台跑,调模型这种慢请求不会冻住整个界面。
    @work(group="agent", exclusive=True)
    async def run_agent(self, prompt: str) -> None:
        turn = self._active_turn
        thinking = ""
        answer = ""
        err = ""
        interrupted = False
        self._store.add_message(self._session_id, "user", prompt)
        self._store.set_title_if_empty(self._session_id, prompt)
        messages = await prepare_context(self._store, self._session_id)
        self._live_in = sum(_est_tokens(m["content"]) for m in messages)
        self._refresh_footer_meta()

        try:
            async for kind, payload in ask_stream(messages):
                try:
                    if get_current_worker().is_cancelled:
                        interrupted = True
                        break
                except Exception:
                    pass
                if kind == "usage":
                    self._apply_usage(payload)
                    continue
                if self._waiting:
                    self._waiting = False
                if kind == "thinking":
                    thinking += str(payload)
                else:
                    answer += str(payload)
                self._thinking_text = thinking
                self._answer_text = answer
                self._set_live_out(thinking, answer)
                if turn is not None:
                    elapsed = time.monotonic() - self._wait_t0
                    turn.show_stream(
                        thinking,
                        answer,
                        elapsed=elapsed,
                        out_tokens=_est_tokens(thinking),
                    )
                    self._stick_bottom()
                # 把时间片还给 UI,否则缓冲区里积了一堆 delta 会一次刷完,看起来像卡住
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            interrupted = True
        except Exception as exc:
            err = str(exc)
        finally:
            self._waiting = False
            self._busy = False
            self._stop_turn_timer()
            shown_out = self._live_out
            self._commit_live_usage()

        if turn is None:
            if interrupted:
                self._resume_after_interrupt()
            elif not self._hold_queue:
                self.call_after_refresh(self._send_next_queued)
            return
        if interrupted:
            turn.show_interrupted(thinking, answer)
            if answer.strip():
                self._store.add_message(
                    self._session_id,
                    "assistant",
                    answer.strip(),
                    thinking=thinking,
                )
            self._stick_bottom()
            self._resume_after_interrupt()
            return
        if err:
            turn.show_error(err)
        elif not thinking and not answer:
            turn.show_empty()
        else:
            self._store.add_message(
                self._session_id,
                "assistant",
                answer.strip(),
                thinking=thinking,
            )
            elapsed = time.monotonic() - self._wait_t0
            turn.show_stream(
                thinking,
                answer,
                elapsed=elapsed,
                out_tokens=_est_tokens(thinking),
            )
            turn._thinking_cache = thinking
            # 折叠时不要把思考正文画出来,否则会和下面的回复叠在一起
            if thinking and not turn.query_one("#thinking", Collapsible).collapsed:
                turn._flush_thinking()
        self._stick_bottom()
        self._hold_queue = False
        self.call_after_refresh(self._send_next_queued)

    def _resume_after_interrupt(self) -> None:
        """打断后:若是队列发送按钮触发的,只发那一条;Esc 则队列原样停住。"""
        pending = self._pending_prompt
        self._pending_prompt = None
        if pending:
            self._hold_queue = False
            self.call_after_refresh(self._kickoff, pending)
            return
        self._hold_queue = True


if __name__ == "__main__":
    # .run() 会启动事件循环、渲染界面,并一直运行到用户按 Ctrl+Q 退出
    AgentApp().run()
