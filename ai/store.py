"""SQLite 会话存储:多轮上下文的真相来源。

库文件默认在 ~/.lcode/lcode.db,不进仓库。
发给模型的只有 user/assistant 的 content,thinking 只给界面看。
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

DB_PATH = Path.home() / ".lcode" / "lcode.db"

# 模型窗口未知时的回退;真正阈值 = 窗口 * auto_compact 百分比
DEFAULT_MODEL_WINDOW = 128_000
DEFAULT_COMPACT_PERCENT = 85
SUMMARY_BUDGET = 8_000


def current_project_path() -> str:
    """当前工作目录,用来按项目拆开上下文。"""
    return str(Path.cwd().resolve())


def _est_tokens(text: str) -> int:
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


@dataclass(frozen=True)
class Message:
    id: int
    session_id: str
    role: str
    content: str
    thinking: str
    created_at: int
    project_path: str = ""


class Store:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or DB_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, timeout=5)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init()
        # 当前会话的内存副本:启动从库载入,之后只追加,请求走这份
        self._session_id: str | None = None
        self._messages: list[Message] = []
        self._summary = ""
        self._summarized_until = 0
        self._project_path = ""
        self.model_window = DEFAULT_MODEL_WINDOW
        self.compact_percent = DEFAULT_COMPACT_PERCENT
        self.compact_at = DEFAULT_MODEL_WINDOW * DEFAULT_COMPACT_PERCENT // 100
        self.context_limit = self.compact_at

    def set_context_limit(self, tokens: int) -> None:
        self.apply_window(tokens, self.compact_percent)

    def apply_window(self, context_length: int, percent: int = DEFAULT_COMPACT_PERCENT) -> None:
        """和 Grok 一样:按模型窗口的百分比自动 compact,磁盘全文仍留着。"""
        self.model_window = max(1024, int(context_length))
        self.compact_percent = min(95, max(50, int(percent)))
        self.compact_at = max(1024, self.model_window * self.compact_percent // 100)
        self.context_limit = self.compact_at

    def summary_budget(self) -> int:
        cap = max(32, self.compact_at // 8)
        return max(32, min(SUMMARY_BUDGET, cap))

    def _init(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS session (
              id         TEXT PRIMARY KEY,
              created_at INTEGER NOT NULL,
              updated_at INTEGER NOT NULL,
              title      TEXT NOT NULL DEFAULT '',
              summary    TEXT NOT NULL DEFAULT '',
              summarized_until INTEGER NOT NULL DEFAULT 0,
              project_path TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS message (
              id         INTEGER PRIMARY KEY AUTOINCREMENT,
              session_id TEXT NOT NULL,
              role       TEXT NOT NULL,
              content    TEXT NOT NULL,
              thinking   TEXT NOT NULL DEFAULT '',
              created_at INTEGER NOT NULL,
              project_path TEXT NOT NULL DEFAULT '',
              FOREIGN KEY (session_id) REFERENCES session(id)
            );
            CREATE INDEX IF NOT EXISTS idx_message_session
              ON message(session_id, id);
            """
        )
        cols = {
            str(row[1])
            for row in self._conn.execute("PRAGMA table_info(session)").fetchall()
        }
        if "summary" not in cols:
            self._conn.execute(
                "ALTER TABLE session ADD COLUMN summary TEXT NOT NULL DEFAULT ''"
            )
        if "summarized_until" not in cols:
            self._conn.execute(
                "ALTER TABLE session ADD COLUMN summarized_until INTEGER NOT NULL DEFAULT 0"
            )
        if "project_path" not in cols:
            self._conn.execute(
                "ALTER TABLE session ADD COLUMN project_path TEXT NOT NULL DEFAULT ''"
            )
        msg_cols = {
            str(row[1])
            for row in self._conn.execute("PRAGMA table_info(message)").fetchall()
        }
        if "project_path" not in msg_cols:
            self._conn.execute(
                "ALTER TABLE message ADD COLUMN project_path TEXT NOT NULL DEFAULT ''"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_project ON session(project_path, updated_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_message_project ON message(project_path, id)"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def create_session(self, project_path: str | None = None) -> str:
        sid = uuid.uuid4().hex
        now = int(time.time())
        path = project_path or current_project_path()
        self._conn.execute(
            """
            INSERT INTO session (id, created_at, updated_at, title, project_path)
            VALUES (?, ?, ?, '', ?)
            """,
            (sid, now, now, path),
        )
        self._conn.commit()
        self._project_path = path
        self._attach(sid, [])
        return sid

    def latest_session(self) -> str | None:
        row = self._conn.execute(
            "SELECT id FROM session ORDER BY updated_at DESC, created_at DESC LIMIT 1"
        ).fetchone()
        return str(row["id"]) if row else None

    def latest_for_project(self, project_path: str) -> str | None:
        row = self._conn.execute(
            """
            SELECT id FROM session
            WHERE project_path=?
            ORDER BY updated_at DESC, created_at DESC
            LIMIT 1
            """,
            (project_path,),
        ).fetchone()
        return str(row["id"]) if row else None

    def open_or_create(self, project_path: str | None = None) -> str:
        path = project_path or current_project_path()
        sid = self.latest_for_project(path)
        if not sid:
            # 旧库没有项目路径时,把最近一次空路径会话认领到当前项目
            row = self._conn.execute(
                """
                SELECT id FROM session
                WHERE project_path='' OR project_path IS NULL
                ORDER BY updated_at DESC, created_at DESC
                LIMIT 1
                """
            ).fetchone()
            if row:
                sid = str(row["id"])
                self._conn.execute(
                    "UPDATE session SET project_path=? WHERE id=?",
                    (path, sid),
                )
                self._conn.execute(
                    """
                    UPDATE message SET project_path=?
                    WHERE session_id=? AND (project_path='' OR project_path IS NULL)
                    """,
                    (path, sid),
                )
                self._conn.commit()
        if sid:
            self._project_path = path
            self._attach(sid, self._fetch_messages(sid))
            return sid
        return self.create_session(path)

    def list_sessions_for_project(self, project_path: str | None = None) -> list[dict]:
        path = project_path or self._project_path or current_project_path()
        rows = self._conn.execute(
            """
            SELECT s.id, s.title, s.updated_at,
                   (SELECT COUNT(*) FROM message m WHERE m.session_id=s.id) AS n
            FROM session s
            WHERE s.project_path=?
            ORDER BY s.updated_at DESC, s.created_at DESC
            """,
            (path,),
        ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "title": str(r["title"] or ""),
                "updated_at": int(r["updated_at"] or 0),
                "n": int(r["n"] or 0),
            }
            for r in rows
        ]

    def switch_session(self, session_id: str) -> str:
        row = self._conn.execute(
            "SELECT id FROM session WHERE id=?", (session_id,)
        ).fetchone()
        if not row:
            raise ValueError("窗口不存在")
        self._attach(session_id, self._fetch_messages(session_id))
        return session_id

    def _attach(self, session_id: str, messages: list[Message]) -> None:
        self._session_id = session_id
        self._messages = list(messages)
        self._summary = ""
        self._summarized_until = 0
        row = self._conn.execute(
            "SELECT summary, summarized_until, project_path FROM session WHERE id=?",
            (session_id,),
        ).fetchone()
        if row:
            self._summary = str(row["summary"] or "")
            self._summarized_until = int(row["summarized_until"] or 0)
            path = str(row["project_path"] or "")
            if path:
                self._project_path = path

    def touch(self, session_id: str) -> None:
        self._conn.execute(
            "UPDATE session SET updated_at=? WHERE id=?",
            (int(time.time()), session_id),
        )
        self._conn.commit()

    def set_title_if_empty(self, session_id: str, text: str) -> None:
        title = " ".join(text.strip().split())[:40]
        if not title:
            return
        self._conn.execute(
            "UPDATE session SET title=? WHERE id=? AND title=''",
            (title, session_id),
        )
        self._conn.commit()

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        thinking: str = "",
    ) -> int:
        now = int(time.time())
        path = self._project_path or current_project_path()
        cur = self._conn.execute(
            """
            INSERT INTO message (session_id, role, content, thinking, created_at, project_path)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, role, content, thinking, now, path),
        )
        self._conn.execute(
            "UPDATE session SET updated_at=? WHERE id=?",
            (now, session_id),
        )
        self._conn.commit()
        mid = int(cur.lastrowid)
        msg = Message(
            id=mid,
            session_id=session_id,
            role=role,
            content=content,
            thinking=thinking,
            created_at=now,
            project_path=path,
        )
        if session_id == self._session_id:
            self._messages.append(msg)
        return mid

    def _fetch_messages(self, session_id: str) -> list[Message]:
        rows = self._conn.execute(
            """
            SELECT id, session_id, role, content, thinking, created_at, project_path
            FROM message
            WHERE session_id=?
            ORDER BY id
            """,
            (session_id,),
        ).fetchall()
        return [
            Message(
                id=int(r["id"]),
                session_id=str(r["session_id"]),
                role=str(r["role"]),
                content=str(r["content"]),
                thinking=str(r["thinking"]),
                created_at=int(r["created_at"]),
                project_path=str(r["project_path"] or ""),
            )
            for r in rows
        ]

    def list_messages(self, session_id: str) -> list[Message]:
        if session_id == self._session_id:
            return list(self._messages)
        return self._fetch_messages(session_id)

    def live_messages(self, session_id: str) -> list[Message]:
        """还没折进摘要、按当前项目路径注入的原文。"""
        until = self._summarized_until if session_id == self._session_id else self._until_of(session_id)
        path = self._project_path
        rows = self.list_messages(session_id)
        if path:
            rows = [
                m
                for m in rows
                if m.project_path == path or not m.project_path
            ]
        return [
            m
            for m in rows
            if m.id > until
            and m.role in ("user", "assistant")
            and m.content.strip()
        ]

    def _until_of(self, session_id: str) -> int:
        if session_id == self._session_id:
            return self._summarized_until
        row = self._conn.execute(
            "SELECT summarized_until FROM session WHERE id=?",
            (session_id,),
        ).fetchone()
        return int(row["summarized_until"] or 0) if row else 0

    def _summary_of(self, session_id: str) -> str:
        if session_id == self._session_id:
            return self._summary
        row = self._conn.execute(
            "SELECT summary FROM session WHERE id=?",
            (session_id,),
        ).fetchone()
        return str(row["summary"] or "") if row else ""

    def summary_messages(self, session_id: str) -> list[dict[str, str]]:
        text = self._summary_of(session_id).strip()
        if not text:
            return []
        return [
            {"role": "user", "content": "【此前对话摘要】\n" + text},
            {"role": "assistant", "content": "已记住摘要，会在此基础上继续。"},
        ]

    def context_for_model(self, session_id: str) -> list[dict[str, str]]:
        """给接口用:摘要 + 未折进摘要的原文。磁盘全文仍在,这里只组请求。"""
        msgs = self.summary_messages(session_id)
        for row in self.live_messages(session_id):
            msgs.append({"role": row.role, "content": row.content.strip()})
        return msgs

    def context_tokens(self, session_id: str) -> int:
        return tokens_of(self.context_for_model(session_id))

    def needs_compress(self, session_id: str) -> bool:
        return self.context_tokens(session_id) > self.context_limit

    def split_overflow(
        self, session_id: str, *, force: bool = False
    ) -> tuple[list[Message], list[Message]]:
        """超窗时:前面折进摘要,尾巴尽量留到 compact 阈值。force 时至少压掉尾部以外的旧文。"""
        live = self.live_messages(session_id)
        if not live:
            return [], []
        if force and len(live) > 2:
            return live[:-2], live[-2:]
        tail_budget = self.context_limit - self.summary_budget()
        if tail_budget < 32:
            tail_budget = max(32, self.context_limit // 2)
        tail: list[Message] = []
        used = 0
        for msg in reversed(live):
            cost = _est_tokens(msg.content)
            if tail and used + cost > tail_budget:
                break
            tail.append(msg)
            used += cost
        tail.reverse()
        if not tail:
            tail = live[-1:]
        keep = {m.id for m in tail}
        prefix = [m for m in live if m.id not in keep]
        return prefix, tail

    def apply_summary(self, session_id: str, summary: str, until_id: int) -> None:
        now = int(time.time())
        self._conn.execute(
            """
            UPDATE session
            SET summary=?, summarized_until=?, updated_at=?
            WHERE id=?
            """,
            (summary, until_id, now, session_id),
        )
        self._conn.commit()
        if session_id == self._session_id:
            self._summary = summary
            self._summarized_until = until_id


def tokens_of(msgs: list[dict[str, str]]) -> int:
    return sum(_est_tokens(m.get("content") or "") for m in msgs)
