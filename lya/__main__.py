"""LYA 的終端機入口。

  python -m lya                     開始對話
  python -m lya state               她現在的情緒、心境、需求與個性
  python -m lya people              她和每個人的關係
  python -m lya memories            她記得你什麼
  python -m lya why [編號]          某句回覆背後的原因（預設最近一句）
  python -m lya watch               學來的新核心會怎麼感受和選擇（只是旁觀，不影響她）
  python -m lya reflect             回想最近的對話
  python -m lya teach 編號 安慰      告訴她那次怎樣回應比較好
  python -m lya teach 編號 難過 0.6  告訴她那次某種情緒該有多強
  python -m lya train               用教過的例子和你的反應訓練，沒看過的例子也變好才換上
  python -m lya train --undo        退回上一次訓練
  python -m lya progress            她猜你的反應猜得準不準
  python -m lya initiative 開|關     她可不可以在 Telegram 主動找你
  python -m lya forget 編號...      永久刪除某幾次對話和它造成的影響
  python -m lya forget --person     永久刪除和你有關的一切
"""

import argparse
import copy
import getpass
import sqlite3
import sys

from .foresight import collect, miss, outcome
from .heart import named as stirred, watch
from .language import PHASE, ClaudeCLI, LanguageError
from .learning import LEAST
from .life import Asleep, Lya, named
from .mind import SAYS_YES

FEELING = {"joy": "開心", "sadness": "難過", "anger": "生氣", "fear": "害怕", "surprise": "驚訝",
           "disgust": "反感", "curiosity": "好奇", "affection": "喜愛", "disappointment": "失望",
           "guilt": "愧疚", "loneliness": "寂寞", "anticipation": "期待",
           "longing": "想念", "jealousy": "吃醋", "gratitude": "感激", "pride": "自豪"}
NEED = {"connection": "連結", "competence": "勝任", "respect": "被尊重", "novelty": "新鮮"}
BOND = {"familiarity": "熟悉", "trust": "信任", "intimacy": "親密", "respect": "尊重", "affection": "喜愛",
        "perceived_safety": "安全感", "reciprocity": "互惠", "conflict": "衝突",
        "predictability": "可預測", "understanding": "了解", "confidence": "判斷把握"}
TRAIT = {"openness": "開放", "conscientiousness": "盡責", "extraversion": "外向", "agreeableness": "親和",
         "neuroticism": "情緒起伏", "curiosity": "好奇心", "independence": "獨立", "empathy": "同理",
         "persistence": "堅持", "sensitivity": "敏感", "assertiveness": "堅定", "adaptability": "適應",
         "risk_tolerance": "冒險"}
ACTION = {"answer": "直接回應", "clarify": "先問清楚", "explore": "好奇追問", "share_feeling": "說出感受",
          "comfort": "安慰", "celebrate": "一起高興", "apologize": "道歉", "make_peace": "和解",
          "set_boundary": "劃清界線", "respect_boundary": "尊重界線", "disagree": "不同意", "bring_up": "提起自己想聊的事"}
STIRRED = {"warmth": "溫暖", "confusion": "困惑", "unease": "不安"}
ABOUT = {"them": "她對你的看法", "us": "她對你們的看法", "self": "她對自己的理解", "view": "她的喜好和立場",
          "want": "她想做的事"}
LOVE = {"accept": "答應交往", "not_yet": "還沒準備好交往", "taken": "已經有對象，婉拒",
        "confess": "告白", "end": "分手"}
WAY = {"answer": "回應", "play": "玩鬧", "comfort": "安慰", "ask": "追問", "refuse": "拒絕", "space": "給空間"}
KIND = {"said": "你說過", "guess": "推測"}


def bar(x, width=20):
    return "█" * round(x * width) + "·" * (width - round(x * width))


def present(lya):
    """Her mind as of now. A copy, because looking must not change her."""
    mind = copy.deepcopy(lya.mind)
    if mind.time is not None:
        mind.pass_time(lya.clock())
    return mind


def show_state(lya, person=None):
    mind = present(lya)
    if mind.time is None:
        return print("她還沒有任何經歷。")
    now = mind.emotions()
    if person is not None:  # whom else she misses or is jealous over is not for them to guess at
        now.update({e: mind.emotions(person)[e] for e in ("longing", "jealousy")})
    now = {e: x for e, x in now.items() if x > .03}
    print("情緒")
    for e, x in sorted(now.items(), key=lambda p: -p[1]):
        print(f"  {bar(x)} {x:.2f} {FEELING[e]}")
    if not now:
        print("  平靜")
    print(f"心境 {mind.mood:+.2f}（-1 低落，+1 愉快）")
    grown = sorted(((x, e) for e, x in mind.temper.items() if x >= .01), reverse=True)[:4]
    if grown:
        print("經歷讓她更容易" + "　".join(f"{FEELING[e]} +{x:.0%}" for x, e in grown))
    print("需求 " + "　".join(f"{NEED[n]} {x:.2f}" for n, x in mind.needs.items()))
    print("個性 " + "　".join(f"{TRAIT[t]} {x:.3f}" for t, x in mind.traits.items()))


def love(romance):
    """Where she stands with someone, in a few words."""
    if romance.minor:
        return "只當朋友（未滿 18 歲）"
    if romance.stage == "together":
        stage = "交往中"
    elif romance.asked:
        stage = "她告白了，等你回答"
    elif romance.stage == "apart":
        stage = "分開了"
    else:
        stage = "心動" if romance.heart >= SAYS_YES else "有點在意" if romance.heart >= .1 else "沒有特別的感覺"
    return f"{stage}（心動 {romance.heart:.2f}）"


def show_people(lya, only=None):
    known = present(lya).relations
    if not known or only is not None and only not in known:
        print("還沒有聊過。")
    for person, r in known.items():
        if only not in (None, person):
            continue
        print(f"{person}（{r.messages} 則）")
        print("  " + "　".join(f"{BOND[k]} {v:.2f}" for k, v in r.values.items()))
        print(f"  戀愛 {love(r.romance)}")


def show_memories(lya, person):
    found = [m for m in lya.mind.memories.values() if m.person == person]
    for m in found:
        old = "（已過時）" if m.replaced_by else ""
        kind = ABOUT[m.about] if m.kind == "reflection" else KIND[m.kind]
        if m.kind == "reflection" and m.about != "want":
            old += f"（依據 {len(m.sources)} 次、不合 {len(m.doubts)} 次）"
        print(f"[{m.event}] {kind}・把握 {m.confidence:.1f}　{m.text}{old}")
    if not found:
        print("還沒有關於你的記憶。")
    relation = lya.mind.relations.get(person)
    for event, words, _ in relation.boundaries if relation else ():
        print(f"[{event}] 你設的界線　{words}")


def show_why(lya, number, person):
    if number is None:
        mine = [e["id"] for e in lya.events(person) if e["kind"] == "message"]
        number = mine[-1] if mine else None
    found = lya.why(number) if number else None
    if not found or found["event"]["person"] != person:
        return print("找不到這次對話。")
    event, reading = found["event"], found["event"]["reading"]
    print(f"[{event['id']}] {event['person']}：{event['text']}\nLYA：{event['reply']}\n")
    print(f"她的理解（把握 {reading['certainty']:.2f}）：{reading['why']}")
    if found["changed"]["guessed"]:
        for name, (feeling, goal, mistake) in (("她原本猜", found["changed"]["guessed"]),
                                               ("實際上", outcome(reading))):
            print(f"{name}：你的心情 {feeling:+.2f}　順心程度 {goal:+.2f}　她出錯 {mistake:.0%}")
    plain, felt = found["changed"]["plain"], found["changed"]["felt"]
    learnt = {e: felt.get(e, 0) - plain.get(e, 0) for e in {*plain, *felt}}
    if any(abs(x) > .02 for x in learnt.values()):
        print("其中訓練帶來的：" + "　".join(f"{FEELING[e]} {x:+.2f}" for e, x in learnt.items() if abs(x) > .02))
    print("這句話引起：" + ("　".join(f"{FEELING[e]} +{x:.2f}" for e, x in found["changed"]["felt"].items()) or "沒有明顯情緒"))
    print("關係變化：" + "　".join(f"{BOND[k]} {v:+.3f}" for k, v in found["changed"]["relation"].items()))
    if abs(found["changed"]["heart"]) > .001:
        print(f"心動變化：{found['changed']['heart']:+.3f}")
    if found["changed"]["traits"]:
        print("個性變化：" + "　".join(f"{TRAIT[k]} {v:+.4f}" for k, v in found["changed"]["traits"].items()))
    print("當時情緒的來源：")
    owner = {e["id"]: e["person"] for e in lya.events()}
    for e, causes in found["causes"].items():
        parts = [f"[{i}] {x:.2f}" if owner[i] == person else f"別的事 {x:.2f}" for i, x in causes]
        print(f"  {FEELING[e]} {found['before'][e]:.2f}→{found['now'][e]:.2f}　" + "　".join(parts))
    print("想起：" + ("；".join(m.text for m in found["memories"]) or "沒有"))
    decision = event["decision"]
    scores = sorted(decision["scores"].items(), key=lambda p: -p[1])
    print("考慮過：" + "　".join(f"{ACTION[a]} {s:.2f}" for a, s in scores))
    print(f"決定：{ACTION[decision['action']]}，流露程度 {decision['expression']:.2f}")
    if decision.get("romance"):
        print(f"戀愛上的決定：{LOVE[decision['romance']]}")


def show_watch(lya, person):
    """What the learnt core would make of the same life, next to what she really did."""
    mine = {e["id"]: e for e in lya.events(person) if e["kind"] == "message"}
    seen = [s for s in watch(lya.events()) if s["event"] in mine]
    if not seen:
        return print("還沒有可以旁觀的對話。")
    for s in seen[-20:]:
        (phase, sure), = sorted(s["means"].items(), key=lambda p: -p[1])[:1]
        print(f"[{s['event']}] {mine[s['event']]['text'][:40]}")
        print(f"  覺得你{PHASE[phase]}（{sure:.0%}）　"
              + ("　".join(f"{FEELING.get(e) or STIRRED[e]} {x:.2f}" for e, x in stirred(s["felt"], s["outlook"]).items()) or "沒什麼起伏")
              + f"　會{WAY[s['would']]}，當時{WAY[s['did']]}")
    same = sum(s["would"] == s["did"] for s in seen)
    print(f"共 {len(seen)} 句，{same} 句選擇相同。「會」是核心不受其他規則限制時的選擇；真的主導時，只能從合適的做法裡挑。"
          "這只是旁觀，不影響她現在怎麼回應。")


def strength(word):
    try:
        return float(word)
    except ValueError:
        raise ValueError("情緒強度要是 0 到 1 的數字") from None


def teach(lya, person, number, words):
    """`安慰`, or `難過 0.6`."""
    actions = {name: a for a, name in ACTION.items()}
    feelings = {name: e for e, name in FEELING.items()}
    if number is None:
        mine = [e["id"] for e in lya.events(person) if e["kind"] == "message"]
        number = mine[-1] if mine else 0
    if len(words) == 1 and words[0] in actions:
        lya.teach(person, number, action=actions[words[0]])
    elif len(words) == 2 and words[0] in feelings:
        lya.teach(person, number, feeling=feelings[words[0]], strength=strength(words[1]))
    else:
        raise ValueError("回應方式：" + "、".join(actions) + "；或情緒加強度：" + "、".join(feelings)
                         + "，例如「難過 0.6」")
    count = len({e["about"] for e in lya.events() if e["kind"] == "lesson"})
    print(f"記下了。目前教過 {count} 次對話，{LEAST} 次以上可以執行 train。")


def show_foresight(report):
    if "needed" in report:
        return print(f"她看過 {report['exchanges']} 次你的反應，要 {report['needed']} 次才夠訓練。")
    if report.get("nothing_new"):
        return print("上次訓練後還沒有新的反應可以比較。")
    print(f"從 {report['exchanges']} 次反應學習，用之後的 {report['fresh']} 次檢查：")
    print(f"  猜測誤差 {report['before']:.3f} → {report['after']:.3f}，"
          f"{report['better']} 次變準，{report['worse']} 次變差")
    print("她變得更會猜你的反應，已換上。" if report["passed"] else "證據還不夠說明真的變準，維持原樣。")


def show_progress(lya, person):
    last = {part: version for part, version in lya.mind.versions.items() if version}
    print("教學訓練：" + ("使用中" if "lessons" in last else "還沒有"))
    print("反應預測訓練：" + ("使用中" if "reactions" in last else "還沒有"))
    mine = {e["id"] for e in lya.events(person, kind="message")}
    misses = [miss(p["guess"], p["want"]) for p in collect(lya.events()) if p["ids"][1] in mine]
    if not misses:
        return print("還沒有可以對答案的猜測。")
    for name, some in (("最早", misses[:30]), ("最近", misses[-30:])):
        print(f"{name} {len(some)} 次猜你的反應，平均差 {sum(some) / len(some):.2f}（0 是全中，1 是全錯）")


def train(lya):
    show_training(lya.train("lessons"))
    print()
    show_foresight(lya.train("reactions"))


def untrain(lya):
    part = lya.untrain()
    if not part:
        return print("目前沒有訓練過的權重。")
    what = "教學" if part == "lessons" else "反應預測"
    print(f"已退回{what}的上一版。這部分不會再自動訓練，直到你下次執行 train 而且通過。")


def show_training(report):
    if "needed" in report:
        return print(f"目前教過 {report['lessons']} 次對話，要 {report['needed']} 次才夠訓練。")
    if report.get("nothing_new"):
        return print("上次訓練後沒有新教的內容，維持原樣。")
    print(f"用 {report['lessons']} 次教過的對話訓練，每一次都由沒看過它的權重來評分：")
    if "fresh" in report:
        print(f"  其中 {report['fresh']} 次是新教的，用來和現用權重比較")
    print(f"  平均誤差 {report['before']:.3f} → {report['after']:.3f}，"
          f"{report['better']} 次變好，{report['worse']} 次變差")
    if report["passed"]:
        print(f"已換上新權重。最近 {report['reminders']} 句沒教過的對話裡，"
              f"有 {report['changed_choices']} 句她會改用不同的回應方式，"
              f"{report['changed_feelings']} 句的情緒會明顯不同。")
    else:
        print("證據還不夠說明真的變好，維持原來的權重。至少要有 7 次變好且沒有變差才算數。")


def initiative(lya, person, words):
    """`開` or `關`; without a word, how it is now."""
    if words in (["開"], ["關"]):
        lya.let_reach(person, words == ["開"])
    elif words:
        raise ValueError("要填「開」或「關」")
    relation = lya.mind.relations.get(person)
    print("主動找你：" + ("開" if relation is None or relation.may_reach else "關"))


def chosen(lya, person, numbers, everything=False):
    """Which of this person's own events are meant."""
    mine = [e["id"] for e in lya.events(person)]
    return mine if everything else sorted(set(numbers) & set(mine))


def show_forgetting(lya, person, numbers):
    """Everything that would be lost, before it is."""
    mine = {e["id"]: e for e in lya.events(person)}
    for i in numbers[:20]:
        what = mine[i].get("text") or {"lesson": "（你教她的）", "initiative": "（她主動找你）",
                                       "setting": "（要不要她主動找你）"}.get(mine[i]["kind"], "（她的反思）")
        print(f"[{i}] {what}")
    if len(numbers) > 20:
        print(f"……還有 {len(numbers) - 20} 筆")
    gone, changed, lost = lya.plan_forgetting(numbers)
    print(f"共 {len(numbers)} 筆，刪除後無法復原。")
    if changed:
        print(f"她看過這些內容後說的 {len(changed)} 句回覆也會移除。")
    if any(mine[i]["kind"] == "setting" and not mine[i]["may_reach"] for i in numbers):
        print("「不要主動找我」的設定也會刪除，需要的話請重新設定。")
    if any(e["id"] in gone and e["kind"] == "training" for e in lya.events()):
        print("現用的權重學過這些內容，也會一併退掉，之後可以重新訓練。")
    for text in lost:
        print(f"  一併忘記：{text}")


def forget(lya, numbers):
    gone, scrubbed = lya.forget(numbers)
    print(f"已刪除 {len(gone)} 筆，清掉 {len(scrubbed)} 則對話裡受它們影響的回覆或記憶。")
    print("你後來自己又說過的話不會刪；要刪的話請另外指定編號。")


def chat(lya, person):
    print(f"你是 {person}。/why 看原因，/state 看狀態，/teach 教她，/quit 離開。\n")
    while True:
        try:
            text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text == "/quit":
            break
        if text == "/why":
            show_why(lya, None, person)
        elif text == "/state":
            show_state(lya, person)
        elif text.split()[:1] == ["/teach"]:
            try:
                teach(lya, person, None, text.split()[1:])
            except (ValueError, sqlite3.Error, OSError) as error:
                print(error)
        elif text:
            try:
                print(f"LYA：{lya.hear(person, text)['reply']}\n")
            except KeyboardInterrupt:
                print("（取消，這句不算數）\n")
            except (LanguageError, ValueError, sqlite3.Error, OSError) as error:
                print(f"（沒有成功，這句不算數：{error}）\n")
    try:
        lya.reflect(person)
    except (LanguageError, sqlite3.Error, OSError):
        pass  # she will think back next time


def main():
    parser = argparse.ArgumentParser(prog="lya", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="chat",
                        choices=["chat", "say", "state", "people", "memories", "why", "reflect", "teach", "train", "progress",
                                 "initiative", "watch", "forget"])
    parser.add_argument("rest", nargs="*")
    parser.add_argument("--as", dest="person", default=getpass.getuser(), help="說話的人")
    parser.add_argument("--model", help="語言模型（預設 LYA_MODEL 或 opus）")
    parser.add_argument("--person", dest="everything", action="store_true", help="forget：刪除這個人的一切")
    parser.add_argument("--undo", action="store_true", help="train：退回上一版權重")
    parser.add_argument("--yes", action="store_true", help="forget：不再詢問")
    args = parser.parse_args()
    if args.command in ("why", "forget") and not all(x.isdecimal() for x in args.rest):
        parser.error("編號要是數字")
    if args.everything and args.rest:
        parser.error("--person 會刪除全部，不能同時指定編號")
    writing = args.command in ("chat", "say", "reflect", "teach", "train", "forget", "initiative")
    try:
        args.person = named(args.person)
        with Lya(model=ClaudeCLI(args.model), writing=writing) as lya:
            run(lya, args)
    except (Asleep, LanguageError, ValueError, EOFError, sqlite3.Error, OSError) as error:
        sys.exit(f"沒有成功：{error}")


def run(lya, args):
    if args.command == "chat":
        chat(lya, args.person)
    elif args.command == "say":
        text = " ".join(args.rest) or sys.stdin.read()
        print(lya.hear(args.person, text)["reply"])
    elif args.command == "state":
        show_state(lya, args.person)
    elif args.command == "people":
        show_people(lya)
    elif args.command == "memories":
        show_memories(lya, args.person)
    elif args.command == "why":
        show_why(lya, int(args.rest[0]) if args.rest else None, args.person)
    elif args.command == "watch":
        show_watch(lya, args.person)
    elif args.command == "reflect":
        thoughts = lya.reflect(args.person, least=1)
        print("\n".join(t["text"] for t in thoughts or [] if t["text"]) or "沒有新的想法。")
    elif args.command == "teach":
        number = int(args.rest[0]) if args.rest and args.rest[0].isdecimal() else None
        teach(lya, args.person, number, args.rest[number is not None:])
    elif args.command == "train":
        if args.undo:
            untrain(lya)
        else:
            train(lya)
    elif args.command == "progress":
        show_progress(lya, args.person)
    elif args.command == "initiative":
        initiative(lya, args.person, args.rest)
    elif args.command == "forget":
        numbers = chosen(lya, args.person, [int(x) for x in args.rest], args.everything)
        if not numbers:
            return print("沒有可刪除的對話。")
        show_forgetting(lya, args.person, numbers)
        if not args.yes and input("確定刪除？輸入 y：").strip() != "y":
            return print("沒有刪除。")
        forget(lya, numbers)


if __name__ == "__main__":
    main()
