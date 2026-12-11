#!/usr/bin/env python3
"""Write the daily prompt files for the Stratos game.

Run once a day by .github/workflows/daily.yml. For today and the next two
days (UTC) it asks the OpenAI API for seven prompts with ranked answers and
saves them as daily/YYYY-MM-DD.json. Days that already have a file are left
alone, so every player gets the same seven prompts for a given date, and
players in time zones ahead of UTC always find their date ready.

Environment:
  OPENAI_API_KEY   required
  OPENAI_MODEL     optional; if unset the script picks a small model that the
                   key has access to

  python scripts/generate.py --selftest   checks the validator without the API
"""

import datetime
import hashlib
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "daily"
API = "https://api.openai.com/v1"
DAYS_AHEAD = 2
ATTEMPTS = 3
PREFERRED_MODELS = ["gpt-6-luna", "gpt-5.6-luna", "gpt-5.4-mini", "gpt-4.1-mini", "gpt-4o-mini"]

PROMPT_OK = re.compile(r"^[A-Za-z0-9 ',.?!-]{4,60}$")
NAME_OK = re.compile(r"^[A-Za-z0-9 '-]{1,28}$")
ANSWER_COUNTS = {"easy": (65, 80), "medium": (55, 70), "hard": (45, 60)}


def grade_for_share(share):
    for floor, grade in ((20, "common"), (10, "familiar"), (5, "unusual"), (2, "rare")):
        if share >= floor:
            return grade
    return "stellar"

INSTRUCTIONS = """You write the daily round for a word game.

The player sees a short category prompt (for example "A fruit" or "Something
you take camping") and types one answer. Common answers score little; rare
but valid answers score a lot.

Write exactly 7 prompts in this order: 3 easy, 2 medium, 2 hard.
- easy: a broad everyday category that anyone could answer ten ways.
- medium: narrower, needs a moment of thought.
- hard: specific enough that most people only know three or four answers.

Rules for prompts:
- Family friendly, no brands, no living people, no politics or religion.
- Each prompt is at most 45 characters and uses only letters, digits,
  spaces, apostrophes, commas and hyphens.
- Cover seven different subjects.
- Do not reuse or lightly reword any prompt in the AVOID list.

In the same reply, include the complete accepted-answer dictionary for all seven
prompts. Give 65 to 80 distinct valid answers for each easy prompt, 55 to 70
for each medium prompt, and 45 to 60 for each hard prompt. Difficulty reflects
how readily players can think of answers, not how many valid answers exist.
Choose subjects wide enough to meet the counts without borderline examples.
Include obvious answers and at least ten genuinely uncommon answers below 2
percent per prompt. Use aliases for regional spellings and equivalent names
only. Include familiar regional terms and abbreviations when unambiguous.
Don't use aliases to group distinct examples or inflate counts with plurals.
For each dictionary entry give:
- "names": the main spelling first, then other spellings or synonyms that
  should count as the same answer. Lower case, letters, digits, spaces,
  hyphens and apostrophes only, at most 28 characters each.
- "share": estimated percentage of first answers, from 0.1 to 45, with at
  most one decimal place. All shares for a prompt must total at most 100.
- "grade": "common" (20 or higher), "familiar" (10 to under 20),
  "unusual" (5 to under 10), "rare" (2 to under 5), or "stellar" (under 2).
  Use the grade that matches the exact share in this entry.

Reply with JSON only, in exactly this shape:
{"prompts":[{"text":"...","difficulty":"easy","answers":[{"names":["..."],"share":12.5,"grade":"familiar"}]}]}
"""


def http(method, path, body=None):
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        sys.exit("OPENAI_API_KEY is not set. The scheduled workflow reads the STRATOS repository secret.")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=240 if method == "POST" else 30) as resp:
        return json.loads(resp.read().decode())


def pick_model():
    chosen = os.environ.get("OPENAI_MODEL", "").strip()
    if chosen:
        return chosen
    ids = {m.get("id", "") for m in http("GET", "/models").get("data", [])}
    for name in PREFERRED_MODELS:
        if name in ids:
            return name
    small = sorted(i for i in ids if i.startswith("gpt-") and ("mini" in i or "luna" in i))
    if small:
        return small[-1]
    sys.exit("Could not choose a model automatically. Set the OPENAI_MODEL repository variable.")


def ask(model, text):
    """Try the Chat Completions endpoint, then the Responses endpoint."""
    try:
        out = http("POST", "/chat/completions",
                   {"model": model, "messages": [{"role": "user", "content": text}]})
        return out["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as err:
        if err.code not in (400, 404):
            raise
    out = http("POST", "/responses", {"model": model, "input": text})
    if isinstance(out.get("output_text"), str) and out["output_text"]:
        return out["output_text"]
    parts = []
    for item in out.get("output", []):
        for piece in item.get("content", []) or []:
            if isinstance(piece.get("text"), str):
                parts.append(piece["text"])
    return "".join(parts)


def extract_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start:end + 1])


def normalized(value):
    folded = unicodedata.normalize("NFD", value.lower())
    words = "".join(c if c.isalnum() else " " for c in folded if not unicodedata.combining(c)).split()
    while len(words) > 1 and words[0] in {"a", "an", "the", "some", "my"}:
        words.pop(0)
    return " ".join(words)


def validate_edition(obj, date):
    if obj.get("date") != date or any(obj.get(field, 1) != 1 for field in
                                     ("schemaVersion", "scoreVersion", "aliasVersion")):
        raise ValueError("unexpected edition date or version")
    prompts = obj.get("prompts")
    if not isinstance(prompts, list) or len(prompts) != 7:
        raise ValueError("expected seven prompts")
    titles = set()
    base = 1_000_000 + (datetime.date.fromisoformat(date) - datetime.date(2026, 1, 1)).days * 10
    for index, prompt in enumerate(prompts):
        if prompt.get("id", base + index) != base + index:
            raise ValueError("invalid prompt ID")
        title = prompt["text"]
        key = normalized(title)
        if not key or key in titles or len(title.encode()) > 160:
            raise ValueError("invalid or duplicate category")
        titles.add(key)
        answers = prompt["answers"]
        if not 3 <= len(answers) <= 80:
            raise ValueError("invalid answer count")
        names = {}
        for index, answer in enumerate(answers):
            if not 0 < answer["share"] <= 100 or not 1 <= len(answer["names"]) <= 12:
                raise ValueError("invalid answer ranks or aliases")
            if "grade" in answer and answer["grade"] != grade_for_share(answer["share"]):
                raise ValueError("answer grade does not match its share")
            for name in answer["names"]:
                alias = normalized(name)
                if not alias or len(name) > 28 or names.setdefault(alias, index) != index:
                    raise ValueError("ambiguous answer alias")


def encode_edition(path, obj):
    base = 1_000_000 + (datetime.date.fromisoformat(path.stem) - datetime.date(2026, 1, 1)).days * 10
    obj = {**obj, "prompts": [{**p, "id": base + i} for i, p in enumerate(obj["prompts"])]}
    raw = (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode()
    validate_edition(json.loads(raw), path.stem)
    pending = path.with_suffix(".pending")
    pending.write_bytes(raw)
    pending.replace(path)


def update_index():
    editions = []
    for path in sorted(OUT.glob("20??-??-??.json")):
        datetime.date.fromisoformat(path.stem)
        blob = path.read_bytes()
        if len(blob) > 256 * 1024:
            raise ValueError("edition is too large: " + path.stem)
        edition = json.loads(blob)
        try:
            validate_edition(edition, path.stem)
        except ValueError:
            if "schemaVersion" in edition:
                raise
            print(f"{path.stem}: excluded an invalid legacy edition from the index", file=sys.stderr)
            continue
        editions.append({"date": path.stem, "revision": hashlib.sha256(blob).hexdigest()})
    staged = OUT / "index.pending"
    staged.write_text(json.dumps({"schemaVersion": 1, "editions": editions}, separators=(",", ":")) + "\n")
    staged.replace(OUT / "index.json")


def validate(obj):
    """Return a cleaned list of seven prompts or raise ValueError."""
    prompts = obj.get("prompts") if isinstance(obj, dict) else None
    if not isinstance(prompts, list) or len(prompts) != 7:
        raise ValueError("expected exactly 7 prompts")
    cleaned, seen_text = [], set()
    for p in prompts:
        text = " ".join(str(p.get("text", "")).split())
        if not PROMPT_OK.match(text):
            raise ValueError("bad prompt text: %r" % text)
        if text.lower() in seen_text:
            raise ValueError("duplicate prompt: %r" % text)
        seen_text.add(text.lower())
        difficulty = str(p.get("difficulty", "")).lower()
        if difficulty not in ("easy", "medium", "hard"):
            raise ValueError("bad difficulty for %r" % text)
        answers, canonicals = [], set()
        for a in p.get("answers", []) or []:
            try:
                share = float(a.get("share"))
            except (TypeError, ValueError):
                continue
            if not 0.1 <= share <= 45:
                continue
            share = round(share, 1)
            grade = grade_for_share(share)
            if a.get("grade") != grade:
                raise ValueError("missing or inconsistent answer grade for %r" % text)
            raw_names = a.get("names")
            if not isinstance(raw_names, list) or not raw_names or not all(isinstance(n, str) for n in raw_names):
                continue
            names = [" ".join(n.lower().split()) for n in raw_names]
            key = normalized(names[0])
            if not key or not NAME_OK.fullmatch(names[0]):
                continue
            if key in canonicals:
                raise ValueError("duplicate canonical answer for %r" % text)
            canonicals.add(key)
            answers.append({"names": names, "share": share, "grade": grade})
        used = canonicals.copy()
        for answer in answers:
            main, *aliases = answer["names"]
            names = [main]
            for alias in aliases:
                key = normalized(alias)
                if NAME_OK.fullmatch(alias) and key and key not in used:
                    used.add(key)
                    names.append(alias)
                    if len(names) == 12:
                        break
            answer["names"] = names
        minimum, maximum = ANSWER_COUNTS[difficulty]
        if not minimum <= len(answers) <= maximum:
            raise ValueError("expected %d–%d usable answers for %r" % (minimum, maximum, text))
        if sum(a["grade"] == "stellar" for a in answers) < 10:
            raise ValueError("fewer than ten stellar answers for %r" % text)
        if sum(round(a["share"] * 10) for a in answers) > 1000:
            raise ValueError("answer shares exceed 100 percent for %r" % text)
        answers.sort(key=lambda a: -a["share"])
        cleaned.append({"text": text, "difficulty": difficulty, "answers": answers})
    counts = {d: sum(1 for c in cleaned if c["difficulty"] == d) for d in ("easy", "medium", "hard")}
    if counts != {"easy": 3, "medium": 2, "hard": 2}:
        raise ValueError("difficulty mix is off: %s" % counts)
    order = {"easy": 0, "medium": 1, "hard": 2}
    cleaned.sort(key=lambda c: order[c["difficulty"]])
    return cleaned


def recent_prompts(limit=40):
    texts = []
    for path in sorted(OUT.glob("20*.json"))[-limit:]:
        try:
            texts += [p["text"] for p in json.loads(path.read_text())["prompts"]]
        except (ValueError, KeyError, OSError):
            continue
    return texts


def generate(date, model):
    avoid = recent_prompts()
    request = INSTRUCTIONS + "\nDate: " + date + "\nAVOID:\n" + ("\n".join("- " + t for t in avoid) or "- (none yet)")
    last = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            prompts = validate(extract_json(ask(model, request)))
            lowered = {normalized(t) for t in avoid}
            if any(normalized(p["text"]) in lowered for p in prompts):
                raise ValueError("repeated a recent prompt")
            edition = {"date": date, "model": model, "schemaVersion": 1, "scoreVersion": 1,
                       "aliasVersion": 1, "prompts": prompts}
            validate_edition(edition, date)
            return edition
        except (ValueError, KeyError, IndexError, TypeError) as err:
            last = err
            print("  attempt %d rejected: %s" % (attempt, err))
    raise ValueError("Gave up on %s after %d attempts: %s" % (date, ATTEMPTS, last))


def selftest():
    sample = {"prompts": [
        {"text": "Prompt number %d" % i, "difficulty": d,
         "answers": [{"names": ["answer %d" % k, "alt %d" % k],
                      "share": 30 if k == 0 else 1,
                      "grade": "common" if k == 0 else "stellar"}
                     for k in range(ANSWER_COUNTS[d][0])]}
        for i, d in enumerate(["hard", "easy", "easy", "medium", "easy", "hard", "medium"])
    ]}
    good = validate(extract_json("noise " + json.dumps(sample) + " noise"))
    assert [p["difficulty"] for p in good] == ["easy"] * 3 + ["medium"] * 2 + ["hard"] * 2
    assert good[0]["answers"][0]["share"] == 30.0
    assert [len(p["answers"]) for p in good] == [65] * 3 + [55] * 2 + [45] * 2
    assert good[-1]["answers"][-1]["grade"] == "stellar"
    incorrect = dict(sample["prompts"][0], answers=[
        dict(sample["prompts"][0]["answers"][0], grade="rare"),
        *sample["prompts"][0]["answers"][1:],
    ])
    for broken in (
        {"prompts": sample["prompts"][:6]},
        {"prompts": [dict(sample["prompts"][0], text="Bad <b>text</b>")] + sample["prompts"][1:]},
        {"prompts": [dict(sample["prompts"][0], answers=[])] + sample["prompts"][1:]},
        {"prompts": [incorrect] + sample["prompts"][1:]},
        {"prompts": [dict(p, difficulty="easy") for p in sample["prompts"]]},
    ):
        try:
            validate(broken)
        except ValueError:
            continue
        raise AssertionError("validator accepted a broken sample")
    print("selftest passed")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    OUT.mkdir(exist_ok=True)
    if "--index-only" in sys.argv:
        return update_index()
    today = datetime.datetime.now(datetime.timezone.utc).date()
    model = None
    for offset in range(DAYS_AHEAD + 1):
        date = (today + datetime.timedelta(days=offset)).isoformat()
        path = OUT / (date + ".json")
        if path.exists():
            print(date, "already written")
            continue
        try:
            model = model or pick_model()
            print(date, "generating with", model)
            edition = generate(date, model)
        except (ValueError, OSError, SystemExit) as failure:
            queue = json.loads((ROOT / "editorial-fallback.json").read_text())
            previous = {normalized(t) for t in recent_prompts()}
            prompts = next((flight for flight in queue if all(normalized(p["text"]) not in previous for p in flight)), None)
            if prompts is None:
                if offset == 0:
                    raise SystemExit(f"No usable edition or unused fallback for {date}: {type(failure).__name__}")
                print(f"{date}: future edition still missing ({type(failure).__name__})", file=sys.stderr)
                continue
            edition = {"date": date, "schemaVersion": 1, "scoreVersion": 1, "aliasVersion": 1,
                       "source": "editorial-fallback", "prompts": prompts}
        encode_edition(path, edition)
        print(date, "saved")
        update_index()
    update_index()


if __name__ == "__main__":
    main()
