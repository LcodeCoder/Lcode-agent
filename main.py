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
from xmlrpc.client import FastParser

from textual import work
from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, Input, RichLog


class AgentApp(App):
    """一个聊天风格的终端 agent 外壳。"""

    # 窗口标题,显示在 Header 里
    TITLE = "Agent TUI"

    # 内联样式表。Textual 用 CSS 描述布局和外观。
    # $primary 是主题色(默认主题里是紫色),可以换成 $success / $error / 十六进制色值等。
    CSS = """
    Input {
        dock: bottom;          /* 输入框钉在窗口底部 */
        border: tall $primary; /* 双线边框,主题色 */
        margin-bottom: 1;
    }
    RichLog {
        border: none; /* 圆角边框,主题色 */
        padding: 2;
    }
    """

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
        # [bold green]...[/] 是 Rich 标记语法,给文本加颜色/加粗
        self.query_one(RichLog).write(
            "[bold yellow]准备就绪，冲冲冲！[/]"
        )

    # 事件处理:方法名遵循 on_<部件类型>_<事件名> 的约定,Textual 会自动绑定。
    # Input.Submitted 表示用户在输入框按了回车。
    def on_input_submitted(self, event: Input.Submitted) -> None:
        prompt = event.value.strip()          # event.value 是输入框当前内容
        if not prompt:                        # 空输入直接忽略
            return
        event.input.value = ""                # 清空输入框,准备下一次输入
        self.query_one(RichLog).write(f"[bold cyan]You:[/] {prompt}")  # 回显用户的话
        self.run_agent(prompt)                # 交给后台 worker 处理,不阻塞 UI

    # @work 是 agent TUI 里最重要的装饰器:它把方法放到后台 worker 线程/协程里运行。
    # 如果没有它,方法里的 asyncio.sleep 或同步网络请求会直接冻住整个界面。
    # 真实 agent 的所有重活(调 LLM、读写文件、执行命令)都应该放在 @work 里。
    @work
    async def run_agent(self, prompt: str) -> None:
        log = self.query_one(RichLog)
        chunks: list[str] = []

        # 逐块消费 agent 的输出流。把 fake_agent 换成真实的流式 LLM 客户端
        # (比如 AsyncAnthropic 的 messages.stream),token 就能沿着同一个循环
        # 流进来,界面依然流畅。
        async for chunk in self.fake_agent(prompt):
            chunks.append(chunk)

        # RichLog.write 每次调用都是新的一行,所以这里先攒齐再一次性写出,
        # 避免每个词都单独占一行。
        log.write(f"[bold magenta]Agent:[/] {''.join(chunks)}")

    # 异步生成器:yield 一个个词,模拟模型逐字吐 token 的效果。
    # 换成真实模型时,把这个方法体替换成流式 API 调用即可,签名(异步生成器)保持不变。
    async def fake_agent(self, prompt: str):
        reply = f"You said: {prompt}. This is where the real agent runs."
        for word in reply.split(" "):
            yield word + " "
            await asyncio.sleep(0.04)   # 每个词之间停 40ms,模拟网络/模型延迟


if __name__ == "__main__":
    # .run() 会启动事件循环、渲染界面,并一直运行到用户按 Ctrl+Q 退出
    AgentApp().run()
