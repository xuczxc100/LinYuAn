"""LYA 在 Telegram 上：只回應名單內的人，只在私訊裡。

設定（環境變數）：
  LYA_TELEGRAM_TOKEN   bot 的 token
  LYA_TELEGRAM_USERS   可以說話的 Telegram 使用者 id，用逗號分隔
"""

import contextlib
import io
import json
import os
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request

from . import __main__ as terminal
from .language import ClaudeCLI, LanguageError
from .life import Asleep, Lya, home

LONGEST = 4000       # Telegram allows 4096 characters in one message
QUIET = 30 * 60      # think back after this long without a message
HELP = """直接跟我說話就好。

/why 我剛才為什麼那樣回
/state 我現在的情緒
/memories 我記得你什麼
/relation 我和你的關係
/teach 安慰　剛才怎樣回應比較好
/teach 難過 0.6　剛才某種情緒該有多強
/train 用教過的例子訓練
/undo 退回上一版權重
/forget 3　忘記第 3 次對話（/why 看得到編號）
/forget 全部　忘記和你有關的一切"""


class Refused(RuntimeError):
    """Telegram will not accept this, however often it is tried."""


class Api:
    def __init__(self, token):
        self._base = f"https://api.telegram.org/bot{token}/"

    def call(self, method, wait=20, **params):
        request = urllib.request.Request(self._base + method, json.dumps(params).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=wait) as answer:
                return json.load(answer)["result"]
        except urllib.error.HTTPError as error:
            try:
                detail = json.load(error)
            except ValueError:
                detail = {}
            if error.code == 429:
                time.sleep(min(60, detail.get("parameters", {}).get("retry_after", 5)))
            if error.code in (400, 401, 403, 404):
                raise Refused(f"{method}: {error.code} {detail.get('description', '')}") from None
            raise OSError(f"{method}: {error.code}") from None


@contextlib.contextmanager
def typing(api, chat):
    """Show that she is writing for as long as it takes."""
    done = threading.Event()

    def show():
        while True:
            with contextlib.suppress(OSError, Refused):
                api.call("sendChatAction", chat_id=chat, action="typing")
            if done.wait(4):
                return
    thread = threading.Thread(target=show, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()


def printed(show, *args):
    """What the terminal would print."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        show(*args)
    return out.getvalue().strip()


def command(lya, person, text):
    name, *words = text.split()
    name = name.split("@")[0]
    if name == "/why":
        number = int(words[0]) if words and words[0].isdecimal() else None
        return printed(terminal.show_why, lya, number, person)
    if name == "/state":
        return printed(terminal.show_state, lya)
    if name == "/memories":
        return printed(terminal.show_memories, lya, person)
    if name == "/relation":
        return printed(terminal.show_people, lya, person)
    if name == "/teach":
        number = int(words.pop(0)) if words and words[0].isdecimal() else None
        return printed(terminal.teach, lya, person, number, words)
    if name == "/train":
        return printed(terminal.show_training, lya.train())
    if name == "/undo":
        return "已退回上一版權重。" if lya.untrain() else "目前沒有訓練過的權重。"
    if name == "/forget":
        sure = words[-1:] == ["確定"]
        words = words[:-1] if sure else words
        everything = words == ["全部"]
        if not words or not (everything or all(w.isdecimal() for w in words)):
            return "要忘記哪一次？例如 /forget 3，或 /forget 全部"
        chosen = terminal.chosen(lya, person, [int(w) for w in words if w.isdecimal()], everything)
        if not chosen:
            return "沒有可刪除的對話。"
        if not sure:
            return (printed(terminal.show_forgetting, lya, person, chosen)
                    + f"\n\n確定的話，輸入：/forget {' '.join(words)} 確定")
        return printed(terminal.forget, lya, chosen)
    return HELP


def answer(lya, person, text):
    try:
        if text.startswith("/"):
            return command(lya, person, text)
        return lya.hear(person, text)["reply"]
    except ValueError as error:
        return str(error)
    except (LanguageError, sqlite3.Error, OSError) as error:
        print(f"failed: {type(error).__name__}", file=sys.stderr, flush=True)
        return "（我這邊剛剛沒接上，這句不算數，等一下再跟我說一次。）"


def send(api, chat, text):
    for start in range(0, len(text), LONGEST):
        for attempt in range(4):
            try:
                api.call("sendMessage", chat_id=chat, text=text[start:start + LONGEST])
                break
            except OSError:
                time.sleep(2 ** attempt)


class Post:
    """Receives messages one at a time and remembers which were dealt with."""

    def __init__(self, api, lya, users, folder):
        self.api, self.lya, self.users = api, lya, users
        self.mark = folder / "telegram.next"
        self.next = int(self.mark.read_text()) if self.mark.exists() else 0
        self.last = {}  # person -> when they last wrote, until thought back over

    def round(self, wait=50):
        updates = self.api.call("getUpdates", wait=wait + 15, offset=self.next, timeout=wait,
                                allowed_updates=["message"])
        for update in updates:
            # Marked before answering: a message that breaks her must not break her forever.
            self.next = update["update_id"] + 1
            self.mark.write_text(str(self.next))
            self.receive(update.get("message") or {})
        self.think_back()

    def receive(self, message):
        chat, who = message.get("chat", {}), message.get("from", {}).get("id")
        if chat.get("type") != "private" or who not in self.users:
            return
        person = str(who)
        if "text" not in message:
            return send(self.api, chat["id"], "我現在只看得懂文字。")
        with typing(self.api, chat["id"]):
            reply = answer(self.lya, person, message["text"])
        self.last[person] = time.monotonic()
        send(self.api, chat["id"], reply)

    def think_back(self):
        for person, when in list(self.last.items()):
            if time.monotonic() - when > QUIET:
                del self.last[person]
                with contextlib.suppress(LanguageError, sqlite3.Error, OSError):
                    self.lya.reflect(person)


def main():
    token = os.environ.get("LYA_TELEGRAM_TOKEN", "")
    users = {int(x) for x in os.environ.get("LYA_TELEGRAM_USERS", "").split(",") if x.strip().isdecimal()}
    if not token or not users:
        sys.exit("需要設定 LYA_TELEGRAM_TOKEN 和 LYA_TELEGRAM_USERS")
    api = Api(token)
    try:
        with Lya(model=ClaudeCLI()) as lya:
            post = Post(api, lya, users, home())
            print("awake", flush=True)
            while True:
                try:
                    post.round()
                except OSError as error:  # network trouble, or Telegram itself
                    print(f"waiting: {type(error).__name__}", file=sys.stderr, flush=True)
                    time.sleep(5)
    except (Asleep, Refused) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
