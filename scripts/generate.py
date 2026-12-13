#!/usr/bin/env python3
"""Write the daily prompt files for the Stratos game.

Run once a day by .github/workflows/daily.yml. For today and the next two
days (UTC) it asks the OpenAI API for batches of prompts and their ranked
answers, then saves the complete edition as daily/YYYY-MM-DD.json. Days that already have a file are left
alone, so every player gets the same seven prompts for a given date, and
players in time zones ahead of UTC always find their date ready.

Environment:
  GEMINI_API_KEY   preferred; enables the Gemini API
  GEMINI_MODEL     optional; defaults to Gemini 3.5 Flash-Lite
  OPENAI_API_KEY   used when GEMINI_API_KEY is unset
  OPENAI_MODEL     optional; if unset the script picks a small model that the
                   key has access to

  python scripts/generate.py --selftest   checks the validator without the API
  python scripts/generate.py --date YYYY-MM-DD   generates one unpublished date
"""

import argparse
import datetime
import email.utils
import hashlib
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "daily"
API = "https://api.openai.com/v1"
GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DAYS_AHEAD = 2
ATTEMPTS = 3
THROTTLE_DELAYS = (5, 15, 30)
MAX_RETRY_AFTER = 300
MAX_GENERATION_TOKENS = 7000
QUOTA_CODES = {
    "api_key_spend_limit_exceeded",
    "credit_balance_exhausted",
    "insufficient_quota",
    "organization_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "project_spend_limit_exceeded",
}
PREFERRED_MODELS = ["gpt-6-luna", "gpt-5.6-luna", "gpt-5.4-mini", "gpt-4.1-mini", "gpt-4o-mini"]

PROMPT_OK = re.compile(r"^[A-Za-z0-9 ',.?!-]{4,60}$")
NAME_OK = re.compile(r"^[A-Za-z0-9 '-]{1,28}$")
# (difficulty, questions per batch, minimum and maximum answers per question)
BATCHES = (
    ("easy", 3, 65, 80),
    ("medium", 2, 55, 70),
    ("hard", 2, 45, 60),
)
DIFFICULTY_GUIDANCE = {
    "easy": "Use broad everyday categories most people can answer several ways.",
    "medium": "Use narrower categories that take a moment to think about.",
    "hard": "Use specialist categories that still have many verifiable answers.",
}


def grade_for_share(share):
    for floor, grade in ((20, "common"), (10, "familiar"), (5, "unusual"), (2, "rare")):
        if share >= floor:
            return grade
    return "stellar"

INSTRUCTIONS = """Write {count} {difficulty} category questions for the Stratos word game.
{guidance}

For each question, generate its full ranked list of accepted answers in the
same response. Every question must have {minimum} to {maximum} distinct valid
answers. Choose categories with enough real answers to reach the minimum.
Don't pad lists with plurals, synonyms treated as separate answers, or
borderline examples. Include obvious answers and at least ten genuinely
uncommon ones with estimated shares below 2 percent.

Use different subjects. Don't reuse or lightly reword any question in AVOID.
Keep questions family friendly and avoid brands, living people, politics and
religion. Limit question text to 45 characters using only letters, digits,
spaces, apostrophes, commas and hyphens.

For each answer, provide:
- "names": the canonical spelling first, followed by unambiguous alternative
  spellings, synonyms or abbreviations. Use lower case, letters, digits,
  spaces, hyphens and apostrophes, up to 28 characters per name.
- "share": estimated percentage of first answers, from 0.1 to 45, with at
  most one decimal place. All shares for a question must total at most 100.

Return compact JSON only in this shape. Omit aliases unless they are common:
{{"prompts":[{{"text":"...","answers":[{{"names":["..."],"share":12.5}}]}}]}}
"""

def rate_limit_error_code(error):
    """Return only a known service code, keeping provider response bodies out of logs."""
    try:
        detail = json.loads(error.read(65536))["error"]
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(detail, dict):
        return None
    code = detail.get("code")
    if isinstance(code, str) and code in QUOTA_CODES | {"rate_limit_exceeded", "slow_down"}:
        return code
    if detail.get("type") == "insufficient_quota":
        return "insufficient_quota"
    return None


def retry_after_seconds(headers):
    value = headers.get("Retry-After", "").strip()
    if not value:
        return 0
    if value.isascii() and value.isdecimal():
        return int(value) if len(value) <= 10 else MAX_RETRY_AFTER + 1
    try:
        until = email.utils.parsedate_to_datetime(value)
        if until.tzinfo is None:
            until = until.replace(tzinfo=datetime.timezone.utc)
        return max(0, (until - datetime.datetime.now(datetime.timezone.utc)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 0


def http(method, path, body=None):
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        sys.exit("OPENAI_API_KEY is not set. The scheduled workflow reads the STRATOS repository secret.")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    return request_json(req, "OpenAI", timeout=240 if method == "POST" else 30)


def request_json(req, provider, timeout):
    for backoff in (*THROTTLE_DELAYS, None):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            with error:
                code = rate_limit_error_code(error)
                wait = retry_after_seconds(error.headers)
            if code in QUOTA_CODES:
                raise OSError(f"{provider} API HTTP 429 ({code}). Check the configured project's API credits or limits.") from None
            if backoff is None or wait > MAX_RETRY_AFTER:
                label = code or "unclassified_rate_limit"
                retry = f" Retry-After is {wait:.0f}s." if wait else ""
                raise OSError(f"{provider} API HTTP 429 ({label}).{retry} No more requests were sent.") from None
            delay = max(backoff, wait)
            print(f"{provider} API returned HTTP 429. Retrying in {delay:.1f}s.", flush=True)
            time.sleep(delay)


def generation_provider():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return "OpenAI", pick_model(), ask

    model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    if not re.fullmatch(r"gemini-[a-z0-9][a-z0-9.-]*", model):
        raise ValueError("GEMINI_MODEL must be a Gemini model ID")

    def request_answers(model, text):
        return ask_gemini(key, model, text)

    return "Gemini", model, request_answers


def ask_gemini(key, model, text):
    body = {
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "maxOutputTokens": MAX_GENERATION_TOKENS,
        },
    }
    req = urllib.request.Request(f"{GEMINI_API}/models/{model}:generateContent",
                                 data=json.dumps(body).encode(), method="POST")
    req.add_header("x-goog-api-key", key)
    req.add_header("Content-Type", "application/json")
    out = request_json(req, "Gemini", timeout=240)
    candidates = out.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini returned no candidates")
    candidate = candidates[0]
    if candidate.get("finishReason") != "STOP":
        reason = candidate.get("finishReason")
        if reason == "MAX_TOKENS":
            raise ValueError("Gemini truncated the JSON at the output token limit")
        raise ValueError("Gemini did not complete the JSON response")
    return "".join(part["text"] for part in candidate.get("content", {}).get("parts", [])
                   if isinstance(part.get("text"), str) and not part.get("thought"))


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
                   {"model": model, "messages": [{"role": "user", "content": text}],
                    "response_format": {"type": "json_object"},
                    "max_completion_tokens": MAX_GENERATION_TOKENS})
        choice = out["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("OpenAI truncated the JSON at the output token limit")
        return choice["message"]["content"] or ""
    except urllib.error.HTTPError as err:
        if err.code not in (400, 404):
            raise
    out = http("POST", "/responses",
               {"model": model, "input": text, "max_output_tokens": MAX_GENERATION_TOKENS,
                "text": {"format": {"type": "json_object"}}})
    if out.get("status") == "incomplete":
        raise ValueError("OpenAI returned an incomplete JSON response")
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


def validate_batch(obj, difficulty, count, minimum, maximum, avoid):
    """Return complete questions for one difficulty, or reject the batch."""
    prompts = obj.get("prompts") if isinstance(obj, dict) else None
    if not isinstance(prompts, list) or len(prompts) != count:
        raise ValueError("expected exactly %d %s questions" % (count, difficulty))
    cleaned = []
    seen_text = {normalized(text) for text in avoid}
    for p in prompts:
        if not isinstance(p, dict) or not isinstance(p.get("text"), str):
            raise ValueError("missing question text")
        text = " ".join(p["text"].split())
        if len(text) > 45 or not PROMPT_OK.fullmatch(text):
            raise ValueError("bad prompt text: %r" % text)
        title = normalized(text)
        if not title or title in seen_text:
            raise ValueError("duplicate or recent prompt: %r" % text)
        seen_text.add(title)
        raw_answers = p.get("answers")
        if not isinstance(raw_answers, list):
            raise ValueError("missing accepted answers for %r" % text)
        answers, canonicals = [], set()
        for a in raw_answers:
            if not isinstance(a, dict):
                continue
            try:
                share = float(a.get("share"))
            except (TypeError, ValueError):
                continue
            if not 0.1 <= share <= 45:
                continue
            share = round(share, 1)
            grade = grade_for_share(share)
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
        if not minimum <= len(answers) <= maximum:
            raise ValueError("expected %d–%d usable answers for %r" % (minimum, maximum, text))
        shares = [round(answer["share"] * 10) for answer in answers]
        if sum(shares) > 1000:
            # Reserve one tenth for each answer, then scale the remaining shares.
            budget = 1000 - len(shares)
            weight = sum(shares) - len(shares)
            for answer, share in zip(answers, shares):
                answer["share"] = (1 + (share - 1) * budget // weight) / 10
                answer["grade"] = grade_for_share(answer["share"])
        if sum(a["grade"] == "stellar" for a in answers) < 10:
            raise ValueError("fewer than ten stellar answers for %r" % text)
        answers.sort(key=lambda a: -a["share"])
        cleaned.append({"text": text, "difficulty": difficulty, "answers": answers})
    return cleaned


def recent_prompts(limit=40):
    texts = []
    for path in sorted(OUT.glob("20??-??-??.json"))[-limit:]:
        try:
            texts += [p["text"] for p in json.loads(path.read_text())["prompts"]]
        except (ValueError, KeyError, OSError):
            continue
    return texts


def generate(date, model, request_answers=ask, batch_limit=3):
    avoid = recent_prompts()
    prompts = []
    batches = ((difficulty, min(batch_limit, count - start), minimum, maximum)
               for difficulty, count, minimum, maximum in BATCHES
               for start in range(0, count, batch_limit))
    for difficulty, count, minimum, maximum in batches:
        request = INSTRUCTIONS.format(
            count=count, difficulty=difficulty, minimum=minimum, maximum=maximum,
            guidance=DIFFICULTY_GUIDANCE[difficulty],
        )
        avoid_list = "\n".join("- " + text for text in avoid) or "- (none yet)"
        request += "\nDate: " + date + "\nAVOID:\n" + avoid_list
        feedback = ""
        for attempt in range(1, ATTEMPTS + 1):
            try:
                batch = validate_batch(extract_json(request_answers(model, request + feedback)),
                                       difficulty, count, minimum, maximum, avoid)
            except (ValueError, KeyError, IndexError, TypeError) as err:
                print("  %s attempt %d rejected: %s" % (difficulty, attempt, err))
                feedback = "\nCorrect this validation error in the new response: " + str(err)
                if "usable answers" in str(err):
                    feedback += "\nChoose a different category with a wider set of valid answers."
                if attempt == ATTEMPTS:
                    raise ValueError("Could not generate a complete %s batch for %s" % (difficulty, date)) from err
            else:
                prompts.extend(batch)
                avoid.extend(prompt["text"] for prompt in batch)
                break
    edition = {"date": date, "model": model, "schemaVersion": 1, "scoreVersion": 1,
               "aliasVersion": 1, "prompts": prompts}
    validate_edition(edition, date)
    return edition


def selftest():
    def sample(difficulty, count, minimum):
        return {"prompts": [
            {"text": "%s prompt %d" % (difficulty, i),
             "answers": [{"names": ["answer %d" % k, "alt %d" % k],
                          "share": 30 if k == 0 else 1}
                         for k in range(minimum)]}
            for i in range(count)
        ]}

    calls = []

    def request(_, text):
        for difficulty, count, minimum, _ in BATCHES:
            if not text.startswith("Write %d %s " % (count, difficulty)):
                continue
            calls.append(difficulty)
            if difficulty != "easy":
                assert "- easy prompt 0" in text
            result = sample(difficulty, count, minimum)
            if difficulty == "medium" and calls.count(difficulty) == 1:
                result["prompts"][0]["answers"] = []
            elif difficulty == "medium":
                assert "Correct this validation error" in text
            return "noise " + json.dumps(result) + " noise"
        raise AssertionError("unexpected generation request")

    edition = generate("2026-01-01", "fixture", request_answers=request)
    assert calls == ["easy", "medium", "medium", "hard"]
    prompts = edition["prompts"]
    assert [p["difficulty"] for p in prompts] == ["easy"] * 3 + ["medium"] * 2 + ["hard"] * 2
    assert [len(p["answers"]) for p in prompts] == [65] * 3 + [55] * 2 + [45] * 2
    assert prompts[0]["answers"][0] == {"names": ["answer 0", "alt 0"], "share": 30.0, "grade": "common"}
    assert prompts[-1]["answers"][-1]["grade"] == "stellar"

    easy = sample("easy", 3, 65)["prompts"]
    for broken in (easy[:2], [dict(easy[0], text="Bad <b>text</b>")] + easy[1:],
                   [dict(easy[0], text="easy prompt 1!")] + easy[1:],
                   [dict(easy[0], answers=None)] + easy[1:]):
        try:
            validate_batch({"prompts": broken}, "easy", 3, 65, 80, [])
        except ValueError:
            continue
        raise AssertionError("validator accepted a broken sample")
    def incomplete_request(_, text):
        if text.startswith("Write 3 easy "):
            return json.dumps(sample("easy", 3, 65))
        return json.dumps({"prompts": []})

    try:
        generate("2026-01-01", "fixture", request_answers=incomplete_request)
    except ValueError as err:
        assert "complete medium batch" in str(err)
    else:
        raise AssertionError("generator returned an incomplete edition")
    print("selftest passed")


def main():
    parser = argparse.ArgumentParser(description="Generate shared Stratos Daily editions.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true", help="run local generation checks")
    mode.add_argument("--index-only", action="store_true", help="rebuild the archive index")
    mode.add_argument("--date", metavar="YYYY-MM-DD",
                      help="generate one unpublished edition without an editorial fallback")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    OUT.mkdir(exist_ok=True)
    if args.index_only:
        return update_index()
    if args.date:
        try:
            day = datetime.date.fromisoformat(args.date)
        except ValueError:
            parser.error("--date must use YYYY-MM-DD")
        if day.isoformat() != args.date or day.year < 2026:
            parser.error("--date must use YYYY-MM-DD for 2026 or later")
        path = OUT / (args.date + ".json")
        if path.exists():
            parser.error("an edition already exists for " + args.date)
        provider, model, request_answers = generation_provider()
        print(args.date, "generating with", provider, model, flush=True)
        edition = generate(args.date, model, request_answers=request_answers,
                           batch_limit=1 if provider == "Gemini" else 3)
        encode_edition(path, edition)
        update_index()
        print(args.date, "saved. Accepted answers per question:",
              [len(prompt["answers"]) for prompt in edition["prompts"]])
        return
    today = datetime.datetime.now(datetime.timezone.utc).date()
    service = None
    for offset in range(DAYS_AHEAD + 1):
        date = (today + datetime.timedelta(days=offset)).isoformat()
        path = OUT / (date + ".json")
        if path.exists():
            print(date, "already written")
            continue
        try:
            if service is None:
                service = generation_provider()
            provider, model, request_answers = service
            print(date, "generating with", provider, model, flush=True)
            edition = generate(date, model, request_answers=request_answers,
                               batch_limit=1 if provider == "Gemini" else 3)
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
