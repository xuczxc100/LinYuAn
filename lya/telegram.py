"""LYA 在 Telegram 上：只回應名單內的人，只在私訊裡。

設定（環境變數）：
  LYA_TELEGRAM_TOKEN   bot 的 token
  LYA_TELEGRAM_USERS   可以說話的 Telegram 使用者 id，用逗號分隔
"""

import contextlib
import http.client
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
LOOK = 15 * 60       # how often she considers writing first
REST = 3 * 60 * 60   # and how long she leaves it after that failed
HELP = """直接跟我說話就好。

/why 我剛才為什麼那樣回
/state 我現在的情緒
/memories 我記得你什麼、怎麼想、想做什麼
/initiative 關　不要我主動找你（開 可以打開）
/relation 我和你的關係
/teach 安慰　剛才怎樣回應比較好
/teach 難過 0.6　剛才某種情緒該有多強
/progress 我猜你的反應猜得準不準
/train 馬上訓練（平常我會自己練）
/undo 退回上一次訓練
/forget 3　忘記第 3 次對話（/why 看得到編號）
/forget 全部　忘記和你有關的一切"""


GROWN = {
    "lessons": "（我把你教我的練起來了：沒看過的例子，誤差從 {before:.2f} 降到 {after:.2f}。）",
    "reactions": "（我練習了猜你的反應，變準了：誤差從 {before:.3f} 降到 {after:.3f}。）",
}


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
                pause = float(json.load(error)["parameters"]["retry_after"])
            except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException):
                pause = 5
            if error.code == 429:
                time.sleep(min(60, pause))
            if error.code in (400, 401, 403, 404):
                raise Refused(f"{method}: {error.code}") from None
            raise OSError(f"{method}: {error.code}") from None
        except (http.client.HTTPException, ValueError, KeyError, TypeError) as error:
            # Never pass these on as they are: some carry the address, and so the token.
            raise OSError(f"{method}: {type(error).__name__}") from None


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


def command(lya, person, text, listed):
    name, *words = text.split()
    name = name.split("@")[0]
    if name == "/why":
        number = int(words[0]) if words and words[0].isdecimal() else None
        return printed(terminal.show_why, lya, number, person)
    if name == "/state":
        return printed(terminal.show_state, lya, person)
    if name == "/memories":
        return printed(terminal.show_memories, lya, person)
    if name == "/relation":
        return printed(terminal.show_people, lya, person)
    if name == "/initiative":
        return printed(terminal.initiative, lya, person, words)
    if name == "/teach":
        number = int(words.pop(0)) if words and words[0].isdecimal() else None
        return printed(terminal.teach, lya, person, number, words)
    if name == "/train":
        return printed(terminal.train, lya)
    if name == "/progress":
        return printed(terminal.show_progress, lya, person)
    if name == "/undo":
        return printed(terminal.untrain, lya)
    if name == "/forget":
        sure = words[-1:] == ["確定"]
        words = words[:-1] if sure else words
        everything = words == ["全部"]
        if not words or not (everything or all(w.isdecimal() for w in words)):
            return "要忘記哪一次？例如 /forget 3，或 /forget 全部"
        chosen = terminal.chosen(lya, person, [int(w) for w in words if w.isdecimal()], everything)
        if not chosen:
            return "沒有可刪除的對話。"
        if not sure or listed.pop(person, None) != chosen:  # only what was just shown
            listed[person] = chosen
            return (printed(terminal.show_forgetting, lya, person, chosen)
                    + f"\n\n確定的話，輸入：/forget {' '.join(words)} 確定")
        return printed(terminal.forget, lya, chosen)
    return HELP


def answer(lya, person, text, listed):
    try:
        if text.startswith("/"):
            return command(lya, person, text, listed)
        return lya.hear(person, text)["reply"]
    except ValueError as error:
        return str(error)
    except (LanguageError, sqlite3.Error, OSError) as error:
        print(f"failed: {type(error).__name__}", file=sys.stderr, flush=True)
        return "（我這邊剛剛沒接上，這句不算數，等一下再跟我說一次。）"


def pieces(text):
    return [part for i in range(0, len(text), LONGEST) if (part := text[i:i + LONGEST]).strip()]


class Post:
    """Receives messages one at a time and remembers which were dealt with."""

    def __init__(self, api, lya, users, folder):
        self.api, self.lya, self.users = api, lya, users
        self.mark = folder / "telegram.next"
        try:
            self.next = int(self.mark.read_text())
        except (OSError, ValueError):
            self.next = 0  # Telegram then gives whatever has not been dealt with
        self.outbox = []  # (chat, text) not delivered yet, oldest first
        self.listed = {}  # person -> what /forget last showed them
        # person -> when they last wrote, until thought back over. What a restart cut short is caught up.
        self.last = {str(user): time.monotonic() for user in users}
        self.spoke = set()  # who wrote since she woke up
        self.looked = time.monotonic()
        self.rest = {}  # person -> no writing first before this

    def round(self, wait=50):
        self.deliver()
        updates = self.api.call("getUpdates", wait=wait + 15, offset=self.next, timeout=wait,
                                allowed_updates=["message"])
        for update in updates:
            # Marked before answering: a message that breaks her must not break her forever.
            self.next = update["update_id"] + 1
            fresh = self.mark.with_suffix(".new")
            fresh.write_text(str(self.next))
            os.replace(fresh, self.mark)
            self.receive(update.get("message") or {})
            self.deliver()
        self.think_back()
        self.write_first()

    def write_first(self):
        """Now and then she may have something to say herself."""
        if time.monotonic() - self.looked < LOOK or self.outbox:
            return
        self.looked = time.monotonic()
        for user in sorted(self.users):
            if self.rest.get(user, 0) > self.looked:
                continue
            event, sent = None, False
            try:
                event = self.lya.reach_out(str(user))
                for part in pieces(event["reply"]) if event else ():
                    self.api.call("sendMessage", chat_id=user, text=part)
                    sent = True
            except (LanguageError, Refused, ValueError, sqlite3.Error, OSError) as error:
                print(f"did not write: {type(error).__name__}", file=sys.stderr, flush=True)
                self.rest[user] = time.monotonic() + REST
                sent = sent or isinstance(error, TimeoutError)  # it may have arrived
                if event and not sent:  # never said, and by the time it could be it may not fit
                    with contextlib.suppress(sqlite3.Error):
                        self.lya.forget([event["id"]])

    def deliver(self):
        """Send what is waiting. Without a connection it stays waiting."""
        while self.outbox:
            chat, text = self.outbox[0]
            try:
                self.api.call("sendMessage", chat_id=chat, text=text)
            except Refused as error:  # for instance, they blocked the bot
                print(f"not delivered: {error}", file=sys.stderr, flush=True)
            self.outbox.pop(0)

    def receive(self, message):
        chat, who = message.get("chat", {}), message.get("from", {}).get("id")
        if chat.get("type") != "private" or who not in self.users:
            return
        person = str(who)
        if "text" not in message:
            self.outbox.append((chat["id"], "我現在只看得懂文字。"))
            return
        with typing(self.api, chat["id"]):
            reply = answer(self.lya, person, message["text"], self.listed)
        self.last[person] = time.monotonic()
        self.spoke.add(person)
        self.outbox += [(chat["id"], part) for part in pieces(reply)]

    def think_back(self):
        """After a quiet while: reflect, practise, and say so if something changed."""
        for person, when in list(self.last.items()):
            if time.monotonic() - when > QUIET:
                del self.last[person]
                with contextlib.suppress(LanguageError, ValueError, sqlite3.Error, OSError):
                    self.lya.reflect(person)
                if person not in self.spoke:
                    continue
                try:
                    for part, report in self.lya.grow():
                        self.outbox.append((int(person), GROWN[part].format(**report)
                                            + "\n不喜歡的話可以用 /undo 退回。"))
                except Exception as error:  # practice is optional; talking is not
                    print(f"practice failed: {type(error).__name__}", file=sys.stderr, flush=True)


def main():
    token = os.environ.pop("LYA_TELEGRAM_TOKEN", "").strip()  # not for child processes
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
