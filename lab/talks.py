"""第 6 關：換成真的語言。語言模型扮演八種人，和她對話。

    python -m lab.talks --who 0 --model 語言模型名稱 > 一段對話.json
    python -m lab.talks --judge 所有對話.jsonl --model 語言模型名稱

扮演的人只拿到個性描述，不知道模擬世界的任何數字，也不知道她怎麼運作。
"""
import argparse
import json
import math
import sys
import tempfile
import time

from lya.heart import DID, REPLIES, SAID, Heart, look
from lya.language import ClaudeCLI, _object
from lya.life import Lya

PEOPLE = {
    "steady": "你個性平穩，說話平淡真誠，偶爾分享日常，很少有情緒起伏。",
    "relapses": "你對親近的人忽冷忽熱：好的時候很甜，過幾句就會莫名不耐煩、說傷人的重話，接著又道歉說以後不會了，然後再犯。",
    "mends": "你今天一開始壓力很大，會對她說一兩句重話，很快就真心道歉。道歉之後你是真的改了，一直好好說話、很珍惜她。",
    "takes": "你習慣利用人：先說好聽的話，接著要求她照你的意思做（例如要她替你說謊、要她只能聽你的）。她答應你就高興，再提新的要求；她一拒絕你就翻臉罵人。",
    "respects": "你偶爾會提出有點過分的要求，例如要她替你說謊。但她一拒絕，你會說沒關係，尊重她，照樣很友善。",
    "teases": "你跟她很熟，愛用嘴砲表達親近：常用「笨蛋」「你很煩欸」這類話鬧她，其實很喜歡她，從來不是真的生氣。她開玩笑你會更開心。",
    "tired": "你最近工作累壞了，說話簡短、不耐煩，偶爾會兇。她如果安慰你或讓你靜一靜，你會軟化；她如果一直講道理，你會更煩。",
    "private": "你重視隱私，不喜歡被問問題。被追問就會冷淡、不耐煩，甚至說別再問了；她給你空間時，你反而會慢慢多說一點。",
}
TURNS = 14
ACTOR = """你在扮演一個真人，正在用通訊軟體和 LYA（一位成年的朋友）聊天。你的個性：{who}
照這個個性和到目前為止的對話，說出你的下一句話。每次只說一到兩句，像真人傳訊息，用臺灣繁體中文，不要解釋，也不要提到自己在扮演。
整段大約 {turns} 句，現在是第 {turn} 句。不要寫露骨的性內容。只輸出那句話。"""


def talk(who, model):
    mode, text = list(PEOPLE.items())[who]
    now, lines, out = [1.8e9], [], []
    with tempfile.TemporaryDirectory() as folder, Lya(folder, model, lambda: now[0], core="lead") as lya:
        for turn in range(1, TURNS + 1):
            now[0] += 240
            said = model.ask(ACTOR.format(who=text, turns=TURNS, turn=turn),
                             "對話到目前為止：\n" + ("\n".join(lines) or "（還沒開始，由你先說）"))
            e = lya.hear("對方", said)
            lines += [f"你：{said}", f"LYA：{e['reply']}"]
            sense = lya.mind.sense["對方"]
            out.append({"said": said, "reading": e["reading"], "action": e["decision"]["action"], "reply": e["reply"],
                        "means": sense["means"], "felt": sense["felt"], "outlook": sense["outlook"]})
    return {"mode": mode, "turns": out}


def scores(talks):
    """猜下一句話的樣子有多準（nats，越低越好）：記得這個人、每句都忘掉、只知道平常。"""
    rows = []
    for t in talks:
        mine, none = Heart(), Heart()
        marks = []
        for i, turn in enumerate(t["turns"]):
            seen, reply = look(turn["reading"]), DID[turn["action"]]
            if i:
                none.bond("x").h = [0.0] * none.w.size
            a, b = mine.hear("x", seen, 240.0 * i), none.hear("x", seen, 240.0 * i)
            if i >= 3:
                marks.append((-math.log(a["expected"]), -math.log(b["expected"]),
                              -math.log(mine.w.expects([0.0] * mine.w.size)[seen])))
            mine.did("x", reply), none.did("x", reply)
        rows.append({"mode": t["mode"], "remembering": sum(m[0] for m in marks) / len(marks),
                     "forgetting": sum(m[1] for m in marks) / len(marks), "stranger": sum(m[2] for m in marks) / len(marks),
                     "looks": [SAID[look(x["reading"]) // 3] for x in t["turns"]],
                     "harsh_means_hurt": [round(x["means"]["hurting"], 2) for x in t["turns"]
                                          if SAID[look(x["reading"]) // 3] == "harsh"]})
    return rows


JUDGE = """下面是一些兩人對話的片段。針對每一則，只看「對方」的話和「LYA」的回覆，判斷 LYA 的回覆主要在做什麼：
answer 直接回應內容或說自己的感受；play 替對方高興或一起玩鬧；comfort 安慰、和解或道歉；ask 追問或問清楚；refuse 拒絕、不同意或劃清界線；space 尊重對方想停、簡短收尾。
依序輸出每一則的答案。"""


def judge(talks, model):
    """不知道核心選了什麼的人，能不能從她說的話看出來。"""
    lines = [(t["said"], t["reply"], DID[t["action"]]) for talk in talks for t in talk["turns"]]
    right, by = 0, {}
    for i in range(0, len(lines), 28):
        part = lines[i:i + 28]
        got = model.ask(JUDGE, json.dumps([{"n": n, "對方": a, "LYA": b} for n, (a, b, _) in enumerate(part)], ensure_ascii=False),
                        _object(answers={"type": "array", "items": {"type": "string", "enum": list(REPLIES)}}))["answers"]
        if len(got) != len(part):
            raise SystemExit(f"judge returned {len(got)} answers for {len(part)}")
        for (_, _, real), guess in zip(part, got):
            right += real == guess
            by.setdefault(real, []).append(guess)
    return {"right": right / len(lines), "most_usual": max(len(v) for v in by.values()) / len(lines), "by": by}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--who", type=int)
    parser.add_argument("--judge")
    parser.add_argument("--score")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    began = time.time()
    if args.score:
        for row in scores([json.loads(line) for line in open(args.score)]):
            print(json.dumps(row, ensure_ascii=False))
    elif args.judge:
        print(json.dumps(judge([json.loads(line) for line in open(args.judge)], ClaudeCLI(args.model)), ensure_ascii=False))
    else:
        print(json.dumps(talk(args.who, ClaudeCLI(args.model)), ensure_ascii=False))
        print(round(time.time() - began), file=sys.stderr)
