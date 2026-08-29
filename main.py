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
from pathlib import Path

from rich.box import ROUNDED
from rich.console import RenderableType
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, Input, RichLog

# config.json 的路径:与 main.py 同目录
CONFIG_PATH = Path(__file__).parent / "config.json"


def load_config() -> dict:
    """读取 config.json;文件缺失或格式错误时返回空 dict,程序不会崩溃。"""
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


CONFIG = load_config()


# ---------- 欢迎横幅 ----------

# "LCODE" 块状大字母:每个字母 6 列宽、5 行高
_LETTERS: dict[str, list[str]] = {
    "L": ["█     ", "█     ", "█     ", "█     ", "██████"],
    "C": [" █████", "█     ", "█     ", "█     ", " █████"],
    "O": [" ████ ", "█    █", "█    █", "█    █", " ████ "],
    "D": ["█████ ", "█    █", "█    █", "█    █", "█████ "],
    "E": ["██████", "█     ", "█████ ", "█     ", "██████"],
}

# 字母配色:L 黄色,CODE 灰色
_YELLOW = "#f5d90a"
_GREY = "#7a7f8a"


def _lcode_word() -> Text:
    """把 L、C、O、D、E 五个块状字母拼成一个整体:L 黄色,CODE 灰色。"""
    lines: list[Text | str] = []
    for y in range(5):
        if y:
            lines.append("\n")
        row = Text()
        for i, letter in enumerate("LCODE"):
            if i:
                row.append(" ")  # 字母之间的空隙
            row.append(_LETTERS[letter][y], style=_YELLOW if letter == "L" else _GREY)
        lines.append(row)
    return Text.assemble(*lines)


def _lcode_box() -> RenderableType:
    """把 LCODE 大字母装进一个圆角边框,框顶标着 lcode,下方一行版本号。"""
    box = Panel(
        _lcode_word(),
        title="lcode",
        title_align="left",
        border_style="#f5d90a",
        box=ROUNDED,
        padding=(0, 2),
    )
    version = Text(f"v{CONFIG.get('version', '0.0.0')}", style="dim", justify="center")
    grid = Table.grid()
    grid.add_row(box)
    grid.add_row(version)
    return grid


def _welcome_banner() -> RenderableType:
    """整个欢迎横幅:lcode 圆角框包住大字母,框下居中一行版本号。"""
    return _lcode_box()


class AgentApp(App):
    """一个聊天风格的终端 agent 外壳。"""

    # 窗口标题,显示在 Header 里
    TITLE = CONFIG.get("name", "Agent TUI")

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
    Input {
        dock: bottom;              /* 输入框钉在窗口底部 */
        background: ansi_default;
        padding: 0 1;              /* 覆盖默认 padding: 0 2,否则左右各空 2 格,透出黑底 */
        margin-bottom: 1;          /* 给底部 Footer 留一行,否则会盖住输入框下边框 */
        border-top: tall grey;     /* 上边框:灰色 */
        border-bottom: tall grey;  /* 下边框:灰色 */
        border-left: none;         /* 去掉左边竖线 */
        border-right: none;        /* 去掉右边竖线 */
    }
    Input:focus {
        background: ansi_default;
        background-tint: ansi_default;  /* 关掉默认的 $foreground 5% 着色,否则聚焦时又变成实心色块 */
        border-top: tall grey;     /* 聚焦时同样只留上下两条灰线 */
        border-bottom: tall grey;
        border-left: none;
        border-right: none;
    }
    RichLog {
        background: ansi_default;
        border: none;
        padding: 1 1;              /* 原先 padding: 2 会在内容四周留出空区,空区被画成黑框 */
        overflow-y: auto;          /* 覆盖默认 overflow-y: scroll,避免右侧永远占着滚动条槽 */
        scrollbar-background: ansi_default;
        scrollbar-color: grey;
        scrollbar-size-vertical: 1;
        scrollbar-corner-color: ansi_default;
    }
    RichLog:focus {
        background: ansi_default;
        background-tint: ansi_default;
    }
    Footer {
        background: ansi_default;  /* 底部状态栏跟终端底色走,不留实心色块 */
    }
    FooterKey {
        background: ansi_default;
    }
    """

    def __init__(self, *args, **kwargs) -> None:
        # 必须开原生 ANSI 色:默认主题会把 ansi_default 转成 Monokai 的 #0c0c0c,看起来仍是黑底。
        kwargs.setdefault("ansi_color", True)
        super().__init__(*args, **kwargs)

    # compose() 返回界面上所有部件,从上到下、按 yield 顺序排列。
    # 部件可以带 id(如 id="output"),之后用 query_one("#output") 精准拿到它。
    def compose(self) -> ComposeResult:
        # yield Header()                                            # 顶部标题栏
        yield RichLog(markup=True, wrap=False, highlight=True, id="output")  # 中间日志区(自动滚动)
        yield Input(placeholder="Ask the Lcode something, then Enter, bro.", id="prompt")  # 底部输入框
        yield Footer()                                            # 底部状态栏(显示快捷键)

    # on_mount 在界面第一次渲染完成后调用,是初始化的好地方。
    def on_mount(self) -> None:
        # 把键盘焦点放到输入框上,这样打开就能直接打字
        self.query_one(Input).focus()
        log = self.query_one(RichLog)
        # 欢迎画面:LCODE 大字母 + 终端 logo 组成的横幅
        log.write(_welcome_banner())
        # 副标题 + 快捷键提示,给横幅收个尾
        tagline = Text(justify="center")
        tagline.append("终端 AI 编程助手", style="bold cyan")
        tagline.append("  ·  ", style="dim")
        tagline.append("在下面输入问题,回车即可开始对话", style="dim")
        log.write(tagline)
        ready = Text(justify="center")
        ready.append("准备就绪", style="bold green")
        ready.append("  ⚡  ", style="yellow")
        ready.append("Ctrl+Q 退出", style="dim")
        log.write(ready)

    # 事件处理:方法名遵循 on_<部件类型>_<事件名> 的约定,Textual 会自动绑定。
    # Input.Submitted 表示用户在输入框按了回车。
    def on_input_submitted(self, event: Input.Submitted) -> None:
        prompt = event.value.strip()          # event.value 是输入框当前内容
        if not prompt:                        # 空输入直接忽略
            return
        event.input.value = ""                # 清空输入框,准备下一次输入
        self.query_one(RichLog).write(f"[bold cyan]您:[/] {prompt}")  # 回显用户的话
        self.run_agent(prompt)                # 交给后台 worker 处理,不阻塞 UI

    # @work 是 agent TUI 里最重要的装饰器:它把方法放到后台 worker 线程/协程里运行。
    # 如果没有它,方法里的 asyncio.sleep 或同步网络请求会直接冻住整个界面。
    # 真实 agent 的所有重活(调 LLM、读写文件、执行命令)都应该放在 @work 里。
    @work
    async def run_agent(self, prompt: str) -> None:
        log = self.query_one(RichLog)
        chunks: list[str] = []
        start: int | None = None   # 流式行的起始行号(第一次写入前记下)

        # 逐块消费 agent 的输出流,每收到一块就刷新 RichLog 的最后一行。
        # RichLog 没有"原地更新最后一行"的接口,所以用一个小技巧:
        # 第一次写入前记下行数,之后每次删掉上次的部分行,再写完整文本。
        async for chunk in self.fake_agent(prompt):
            chunks.append(chunk)
            text = "".join(chunks)
            if start is None:
                start = len(log.lines)          # 只删"这次流式"新增的那一行
            else:
                del log.lines[start:]           # 删掉上一次写的部分行
            # escape() 转义 [ ] 等字符,避免真实模型输出被当成富文本标记解析
            log.write(f"[bold magenta]Lcode:[/] {escape(text)}")

    # 异步生成器:yield 一个个词,模拟模型逐字吐 token 的效果。
    # 换成真实模型时,把这个方法体替换成流式 API 调用即可,签名(异步生成器)保持不变。
    async def fake_agent(self, prompt: str):
        reply = f"You said: {prompt}. This is 发哦肌肤扫副本哈sofa哦发哦分 红发哈佛安徽覅偶尔哈佛唔怕封号 发货发哈批发价埃尔皮肤和爱好 where the real agent runs."
        for word in reply.split(" "):
            yield word + " "
            await asyncio.sleep(0.04)   # 每个词之间停 40ms,模拟网络/模型延迟


if __name__ == "__main__":
    # .run() 会启动事件循环、渲染界面,并一直运行到用户按 Ctrl+Q 退出
    AgentApp().run()
