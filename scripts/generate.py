#!/usr/bin/env python3
"""Write the daily prompt files for the Stratos game.

Run once a day by .github/workflows/daily.yml. For today and the next two
days (UTC) it asks Gemini or OpenAI for each question and its ranked
answers, proofreads the answer lists, then saves the complete edition as
daily/YYYY-MM-DD.json. Days that already have a file are left alone, so
every player gets the same seven prompts for a given date, and players in
time zones ahead of UTC always find their date ready.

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
import random
import pathlib
import re
import sys
import tempfile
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
ATTEMPTS = 4
EXTRA_CANDIDATES = 0  # spare questions per request; flash-lite writes far shorter answer lists when asked for more than one
THROTTLE_DELAYS = (5, 15, 30)
MAX_RETRY_AFTER = 300
MAX_GENERATION_TOKENS = 16000
TRANSIENT_STATUS = {500, 502, 503, 504}
STELLAR_MINIMUM = 8
REVIEW_MINIMUM = 15  # never publish a proofread list shorter than this
REPEAT_WINDOW_DAYS = 31  # no question, or one very like it, within this many days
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
    ("easy", 3, 35, 80),
    ("medium", 2, 30, 70),
    ("hard", 2, 25, 60),
)
DIFFICULTY_GUIDANCE = {
    "easy": "Use a broad everyday category most people can answer several ways.",
    "medium": "Use a narrower category that takes a moment to think about.",
    "hard": ("Use a category that takes real knowledge to answer well, the kind a keen "
             "quiz player knows (for example a Shakespeare play, a classical composer, a "
             "breed of cattle), not technical or academic jargon."),
}
SUBJECT_AREAS = (
    "animals", "birds", "sea life", "insects", "plants and trees", "flowers",
    "fruit", "vegetables", "baked goods", "drinks", "dishes from around the world",
    "kitchen equipment", "household objects", "furniture", "tools", "clothing",
    "footwear", "jewellery and accessories", "sports", "games and toys",
    "musical instruments", "music and dance styles", "vehicles", "transport",
    "buildings and structures", "places and landforms", "weather and sky",
    "the human body", "jobs", "school and office supplies", "hobbies and crafts",
    "materials", "science", "space", "geography", "history", "myths and legends",
    "art", "fabrics", "colours and patterns", "holidays and celebrations",
)
# Whole-word spelling pairs added as aliases so either spelling is accepted.
SPELLING_PAIRS = (
    ("defense", "defence"), ("color", "colour"), ("center", "centre"),
    ("theater", "theatre"), ("gray", "grey"), ("donut", "doughnut"),
    ("mustache", "moustache"), ("pajamas", "pyjamas"), ("plow", "plough"),
    ("jewelry", "jewellery"), ("catalog", "catalogue"), ("aluminum", "aluminium"),
    ("harbor", "harbour"), ("flavor", "flavour"), ("armor", "armour"),
    ("neighbor", "neighbour"), ("odor", "odour"), ("liter", "litre"),
    ("meter", "metre"), ("fiber", "fibre"), ("cozy", "cosy"),
    ("yogurt", "yoghurt"), ("omelet", "omelette"), ("racquet", "racket"),
    ("pediatrician", "paediatrician"), ("hematite", "haematite"),
    ("sulfur", "sulphur"), ("program", "programme"), ("ax", "axe"),
    ("whiskey", "whisky"), ("tire", "tyre"),
)


def grade_for_share(share):
    for floor, grade in ((20, "common"), (10, "familiar"), (5, "unusual"), (2, "rare")):
        if share >= floor:
            return grade
    return "stellar"

INSTRUCTIONS = """Write {count} {difficulty} category question(s) for the Stratos word game.
{guidance}
Take the subject from one of these areas, a different area for each question:
{areas}.

Players see the question and type one answer, a word or short phrase.
Write every question as plain, natural English starting "Name a" or "Name an"
followed by a singular noun, the way a quiz host would say it out loud
("Name a breakfast food", "Name an Olympic sport"), or "Name something ..."
when that reads better ("Name something in a first aid kit"). It must be a concrete
category with obvious membership, such as animals, foods, objects, places or
named things, where any adult instantly knows what counts as an answer.

Do not write:
- technical, academic or textbook categories (properties, genera, components,
  bones of a specific skeleton, classification terms)
- a sub-type of something that is already a type ("a type of orchid flower",
  "a type of silk fabric"); ask about the wider category instead
- clumsy grammar ("Name a kitchen equipment", "Name a necklace type")
- abstract categories (concepts, qualities, feelings), lists that depend on
  opinion, and categories whose answers are long descriptions

Give each question's ranked list of accepted answers in the same response:
{minimum} to {maximum} distinct answers that clearly belong to the category.
Choose a category with enough real answers to reach the minimum. Stop at the
real answers instead of padding: no near duplicates, no plurals or synonyms
listed as separate answers, no items that only loosely fit. Spell every
answer correctly. Include the obvious answers and at least ten genuinely
uncommon but valid ones with estimated shares below 2 percent.

Never reuse or lightly reword any question in AVOID, including ones that use
a different noun or adjective for the same idea ("mythical creature" and
"legendary creature" are the same question), and never ask a narrower or
wider version of one ("wild animal" and "type of wild animal", "fruit" and
"tropical fruit"). Keep every question family
friendly and avoid brands, living people, politics and religion. Limit the
question text to 45 characters using only letters, digits, spaces,
apostrophes, commas and hyphens.

For each answer, provide:
- "names": the canonical spelling first, then every other way a player is
  likely to type the same answer: British and American spellings, common
  abbreviations, the short form people actually say (for example "sicilian"
  for "sicilian defense", "tbsp" for "tablespoon", "t rex" for
  "tyrannosaurus rex"), and well-known synonyms. Only add a name if it means
  this answer and no other answer in the list. Use lower case letters,
  digits, spaces, hyphens and apostrophes, up to 28 characters per name.
- "share": estimated percentage of players who would give this answer first,
  from 0.1 to 45, with at most one decimal place. All shares for the question
  must total at most 100.

Return compact JSON only in this shape:
{{"prompts":[{{"text":"...","answers":[{{"names":["..."],"share":12.5}}]}}]}}
"""

REVIEW_INSTRUCTIONS = """You are checking a question and its accepted answers for the Stratos word game.
Question: {text}

First judge the question. Set "sensible" to false if any of these is true:
- it is not natural English a quiz host would say out loud
- an ordinary adult would not instantly know what counts as an answer
- it is a technical, academic or textbook category, or a sub-type of a
  type ("a type of orchid flower")
- most of the answers would only be known to specialists
Give a short "reason" either way.

Then, below is the draft answer list as JSON. Return a corrected list:
- Remove answers that do not clearly belong to the category, that are
  misspelled duplicates of another answer, or that are vague or invented.
- Correct any misspelled answer instead of removing it when it is valid.
- For each answer, add the other names a player is likely to type for the
  same thing: British and American spellings, common abbreviations, the
  short form people say, and well-known synonyms. Never give two answers
  the same name.
- Keep each answer's share unless it is clearly wrong. Keep shares between
  0.1 and 45 with a total of at most 100.
- Do not add new answers beyond fixing the list.

Use lower case letters, digits, spaces, hyphens and apostrophes, up to 28
characters per name. Return compact JSON only in this shape:
{{"sensible":true,"reason":"...","answers":[{{"names":["..."],"share":12.5}}]}}

Draft:
{draft}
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
            if error.code in TRANSIENT_STATUS and backoff is not None:
                error.close()
                print(f"{provider} API returned HTTP {error.code}. Retrying in {backoff}s.", flush=True)
                time.sleep(backoff)
                continue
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
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if backoff is None:
                raise OSError(f"{provider} API could not be reached: {type(error).__name__}") from None
            print(f"{provider} API connection failed ({type(error).__name__}). Retrying in {backoff}s.", flush=True)
            time.sleep(backoff)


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
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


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


def spelling_variants(name):
    """Return the other regional spellings of a name, by whole word."""
    words = name.split(" ")
    variants = []
    for first, second in SPELLING_PAIRS:
        for a, b in ((first, second), (second, first)):
            if a in words:
                variants.append(" ".join(b if w == a else w for w in words))
    return variants


def clean_answers(raw_answers, minimum, maximum, text):
    """Turn model answers into a ranked, unambiguous accepted-answer list.

    Unusable entries are dropped instead of failing the whole question, so a
    single bad line from the model does not cost a retry.
    """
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
        if share != share or share <= 0:
            continue
        share = round(min(max(share, 0.1), 45.0), 1)
        raw_names = a.get("names")
        if isinstance(raw_names, str):
            raw_names = [raw_names]
        if not isinstance(raw_names, list):
            continue
        names = [" ".join(n.lower().split()) for n in raw_names if isinstance(n, str)]
        names = [n for n in names if n]
        if not names:
            continue
        key = normalized(names[0])
        if not key or not NAME_OK.fullmatch(names[0]) or key in canonicals:
            continue
        canonicals.add(key)
        answers.append({"names": names, "share": share})
    # Highest shares first; the model's order breaks ties.
    answers.sort(key=lambda a: -a["share"])
    answers = answers[:maximum]
    canonicals = {normalized(a["names"][0]) for a in answers}
    used = set(canonicals)
    for answer in answers:
        main, *aliases = answer["names"]
        names = [main]
        for alias in aliases + [v for n in answer["names"] for v in spelling_variants(n)]:
            key = normalized(alias)
            if len(names) == 12:
                break
            if NAME_OK.fullmatch(alias) and key and key not in used:
                used.add(key)
                names.append(alias)
        answer["names"] = names
    if len(answers) < minimum:
        raise ValueError("expected %d–%d usable answers for %r, got %d" % (minimum, maximum, text, len(answers)))
    shares = [round(answer["share"] * 10) for answer in answers]
    if sum(shares) > 1000:
        # Reserve one tenth for each answer, then scale the remaining shares.
        budget = 1000 - len(shares)
        weight = sum(shares) - len(shares)
        for answer, share in zip(answers, shares):
            answer["share"] = (1 + (share - 1) * budget // weight) / 10
    for answer in answers:
        answer["grade"] = grade_for_share(answer["share"])
    if sum(a["grade"] == "stellar" for a in answers) < STELLAR_MINIMUM:
        raise ValueError("fewer than %d answers under 2 percent for %r" % (STELLAR_MINIMUM, text))
    return answers


GENERIC_WORDS = {"name", "a", "an", "the", "type", "types", "kind", "sort", "of", "some",
                 "that", "you", "can", "in", "on", "for", "and", "or", "with", "to", "common",
                 "famous", "popular", "thing", "things", "something", "piece", "item",
                 "variety", "style", "well", "known", "named", "different", "everyday", "way",
                 "used", "use", "people", "usually", "often", "found"}
# Words that ask the same question, folded together before comparing.
SAME_MEANING = {
    "mythical": "myth", "mythological": "myth", "legendary": "myth", "fabled": "myth",
    "mythic": "myth", "myth": "myth", "folklore": "myth",
    "creature": "creature", "beast": "creature", "monster": "creature",
    "bug": "insect", "colour": "color", "flavour": "flavor", "jewellery": "jewelry",
    "footwear": "shoe", "dish": "food", "meal": "food", "cuisine": "food",
    "film": "movie", "cloth": "fabric", "textile": "fabric",
}
# Words that make a question technical rather than a category people talk about.
JARGON_WORDS = {"property", "properties", "genus", "genera", "equipment", "concept", "concepts",
                "terminology", "quality", "qualities", "phenomenon", "phenomena", "principle",
                "classification", "taxonomy", "subspecies"}


def key_words(text):
    """Content words of a question, singular and with synonyms folded, for spotting repeats."""
    words = set()
    for word in normalized(text).split():
        if word in GENERIC_WORDS:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 4 and word.endswith(("ches", "shes", "xes", "sses")):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.add(SAME_MEANING.get(word, word))
    return words


def too_similar(text, other):
    """True when two questions ask the same thing: at least half of their key words
    (after folding synonyms) are shared, so "fruit" and "tropical fruit" or
    "mythical creature" and "legendary creature" match, while "bird of prey"
    and "garden bird" don't."""
    if normalized(text) == normalized(other):
        return True
    a, b = key_words(text), key_words(other)
    if not a or not b:
        return False
    return len(a & b) * 2 >= len(a | b)


def tidy_question(text):
    """Put a question into the "Name a/an ..." form with the right article."""
    text = " ".join(text.split()).rstrip("?.! ")
    lowered = text.lower()
    for prefix in ("a type of ", "a kind of ", "type of ", "kind of "):
        if lowered.startswith(prefix):
            text = "Name a type of " + text[len(prefix):]
            break
    else:
        for prefix in ("a ", "an ", "something "):
            if lowered.startswith(prefix):
                text = "Name " + text[0].lower() + text[1:]
                break
    words = text.split()
    if len(words) >= 3 and words[0].lower() == "name" and words[1].lower() in ("a", "an"):
        following = words[2].lower()
        vowel = following[0] in "aeiou" and not following.startswith(("eu", "uni", "use", "usu", "one", "ewe"))
        words[1] = words[1].lower()
        if not following.startswith("h"):
            words[1] = "an" if vowel else "a"
        words[0] = "Name"
        text = " ".join(words)
    return text


def check_prompt(p, difficulty, minimum, maximum, recent, same_day=()):
    """Return one cleaned question, or raise ValueError saying why it can't be used.

    `recent` holds the questions published within REPEAT_WINDOW_DAYS; anything
    too similar to one of them is rejected. Questions in the same edition must
    not share any key word.
    """
    if not isinstance(p, dict) or not isinstance(p.get("text"), str):
        raise ValueError("missing question text")
    text = tidy_question(p["text"])
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    if len(text) > 45 or not PROMPT_OK.fullmatch(text):
        raise ValueError("bad prompt text: %r" % text)
    if not re.match(r"Name (an?|something) \S", text):
        raise ValueError("question must start with 'Name a', 'Name an' or 'Name something': %r" % text)
    if set(normalized(text).split()) & JARGON_WORDS:
        raise ValueError("unclear question: %r is technical jargon, not an everyday category" % text)
    title = normalized(text)
    if not title:
        raise ValueError("bad prompt text: %r" % text)
    repeat = next((t for t in recent if too_similar(text, t)), None)
    if repeat:
        raise ValueError("duplicate or recent prompt: %r repeats %r from the last month" % (text, repeat))
    overlap = next((t for t in same_day if key_words(t) & key_words(text)), None)
    if overlap:
        raise ValueError("duplicate or recent prompt: %r is too close to %r" % (text, overlap))
    answers = clean_answers(p.get("answers"), minimum, maximum, text)
    return {"text": text, "difficulty": difficulty, "answers": answers}


def validate_batch(obj, difficulty, count, minimum, maximum, avoid, rejected=None, same_day=None):
    """Return the first `count` usable questions from the reply.

    The model is asked for spare candidates, so a repeated question or a thin
    category is skipped instead of failing the slot. Texts of rejected
    candidates are appended to `rejected` so the next attempt can avoid them.
    """
    prompts = obj.get("prompts") if isinstance(obj, dict) else None
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("expected a list of %s questions" % difficulty)
    cleaned, errors = [], []
    recent = list(avoid)
    today = list(same_day or [])
    for p in prompts:
        if len(cleaned) == count:
            break
        try:
            question = check_prompt(p, difficulty, minimum, maximum, recent, today)
        except ValueError as err:
            errors.append(str(err))
            if rejected is not None and isinstance(p, dict) and isinstance(p.get("text"), str):
                rejected.append(" ".join(p["text"].split()))
            continue
        recent.append(question["text"])
        today.append(question["text"])
        cleaned.append(question)
    if len(cleaned) < count:
        detail = "; ".join(errors[:3]) or "too few questions"
        raise ValueError("only %d of %d %s questions usable: %s" % (len(cleaned), count, difficulty, detail))
    return cleaned


def review_floor(minimum):
    """Smallest proofread list worth publishing.

    The reviewer removes answers that don't belong, so a reviewed list a little
    under the generation minimum is still the better list to publish. A review
    that cuts the list below this floor shows the category itself is too thin.
    """
    return max(REVIEW_MINIMUM, -(-minimum * 4 // 5))


class ThinReview(ValueError):
    """The proofreader left too few real answers: replace the question."""


class UnclearQuestion(ThinReview):
    """The proofreader judged the question itself confusing or too technical."""


def review_answers(model, request_answers, prompt, minimum, maximum):
    """Ask the model to proofread one answer list.

    Keeps the draft if the review is unusable (broken reply, failed request).
    Raises ThinReview if the review is usable but leaves fewer answers than
    review_floor(minimum).
    """
    draft = json.dumps({"answers": [{"names": a["names"], "share": a["share"]} for a in prompt["answers"]]},
                       separators=(",", ":"))
    try:
        reply = extract_json(request_answers(model, REVIEW_INSTRUCTIONS.format(text=prompt["text"], draft=draft)))
    except (ValueError, KeyError, IndexError, TypeError, OSError) as err:
        print("  review kept the draft for %r: %s" % (prompt["text"], err))
        return prompt
    if isinstance(reply, dict) and reply.get("sensible") is False:
        reason = " ".join(str(reply.get("reason") or "no reason given").split())[:160]
        raise UnclearQuestion("proofreader says %r doesn't make sense: %s" % (prompt["text"], reason))
    try:
        answers = clean_answers(reply.get("answers") if isinstance(reply, dict) else None,
                                review_floor(minimum), maximum, prompt["text"])
    except ValueError as err:
        if "usable answers" in str(err):
            raise ThinReview("proofreading left too few answers for %r: %s" % (prompt["text"], err))
        print("  review kept the draft for %r: %s" % (prompt["text"], err))
        return prompt
    except (KeyError, IndexError, TypeError, OSError) as err:
        print("  review kept the draft for %r: %s" % (prompt["text"], err))
        return prompt
    removed = len(prompt["answers"]) - len(answers)
    print("  reviewed %r: %d answers (%+d), %d aliases" % (
        prompt["text"], len(answers), -removed, sum(len(a["names"]) - 1 for a in answers)))
    return {**prompt, "answers": answers}


def recent_prompts(date, days=REPEAT_WINDOW_DAYS):
    """Questions from every other edition within `days` either side of `date`."""
    day = datetime.date.fromisoformat(date)
    texts = []
    for path in sorted(OUT.glob("20??-??-??.json")):
        try:
            other = datetime.date.fromisoformat(path.stem)
            if other == day or abs((other - day).days) > days:
                continue
            texts += [p["text"] for p in json.loads(path.read_text())["prompts"]]
        except (ValueError, KeyError, OSError):
            continue
    return texts


def fallback_prompts(exclude):
    """Reviewed editorial prompts that were not used recently, with grades filled in."""
    try:
        queue = json.loads((ROOT / "editorial-fallback.json").read_text())
    except (OSError, ValueError):
        return []
    blocked = list(exclude)
    out = []
    for flight in queue:
        for prompt in flight:
            if any(too_similar(prompt["text"], t) for t in blocked):
                continue
            blocked.append(prompt["text"])
            answers = [{**a, "grade": grade_for_share(a["share"])} for a in prompt["answers"]]
            out.append({**prompt, "answers": answers})
    return out


def generate(date, model, request_answers=ask, batch_limit=1, review=True, allow_fallback=True):
    """Build one edition. Questions that cannot be generated are filled from the
    editorial fallback when allowed; the edition fails only if a slot stays empty."""
    avoid = recent_prompts(date)
    prompts = []
    filled = 0
    spare = None
    batches = ((difficulty, min(batch_limit, count - start), minimum, maximum)
               for difficulty, count, minimum, maximum in BATCHES
               for start in range(0, count, batch_limit))
    for slot, (difficulty, count, minimum, maximum) in enumerate(batches):
        feedback = ""
        batch = None
        rejected = []
        for attempt in range(1, ATTEMPTS + 1):
            # A different spread of subject areas on every attempt stops the model
            # making the same pick (and the same repeat) each time.
            rng = random.Random("%s/%d/%d" % (date, slot, attempt))
            request = INSTRUCTIONS.format(
                count=count + EXTRA_CANDIDATES, difficulty=difficulty, minimum=minimum,
                maximum=maximum, guidance=DIFFICULTY_GUIDANCE[difficulty],
                areas=", ".join(rng.sample(SUBJECT_AREAS, count + EXTRA_CANDIDATES + 1)),
            )
            blocked = avoid + [t for t in rejected if t not in avoid]
            request += "\nDate: " + date + "\nAVOID:\n" + ("\n".join("- " + t for t in blocked) or "- (none yet)")
            try:
                batch = validate_batch(extract_json(request_answers(model, request + feedback)),
                                       difficulty, count, minimum, maximum, avoid, rejected,
                                       [q["text"] for q in prompts])
            except (ValueError, KeyError, IndexError, TypeError, OSError) as err:
                print("  %s attempt %d rejected: %s" % (difficulty, attempt, err))
                if isinstance(err, OSError) and not isinstance(err, urllib.error.HTTPError):
                    break  # quota or connection failure: more attempts will not help
                feedback = "\nCorrect this validation error in the new response: " + str(err)
                if "usable answers" in str(err) or "under 2 percent" in str(err):
                    feedback += "\nChoose broader categories with more valid answers."
                if "duplicate or recent" in str(err):
                    feedback += "\nEvery question must be new: check each one against AVOID."
            else:
                if not review:
                    break
                reviewed, thin, unclear = [], [], []
                for question in batch:
                    try:
                        reviewed.append(review_answers(model, request_answers, question, minimum, maximum))
                    except UnclearQuestion as err:
                        print("  %s attempt %d: %s" % (difficulty, attempt, err))
                        unclear.append(str(err))
                        rejected.append(question["text"])
                    except ThinReview as err:
                        print("  %s attempt %d: %s" % (difficulty, attempt, err))
                        thin.append(question["text"])
                        reviewed.append(question)
                if not unclear and (not thin or attempt == ATTEMPTS):
                    batch = reviewed  # on the last attempt a thin draft beats an empty slot
                    break
                rejected.extend(t for t in thin if t not in rejected)
                feedback = ""
                if thin:
                    feedback += ("\nThe proofreader found too few real answers for: " + "; ".join(thin)
                                 + ". Choose a broader category with many more valid answers.")
                if unclear:
                    feedback += ("\n" + " ".join(unclear) + ". Ask a plain everyday category instead.")
                batch = None
        if batch is None:
            if not allow_fallback:
                raise ValueError("Could not generate a complete %s batch for %s" % (difficulty, date))
            if spare is None:
                spare = fallback_prompts(avoid)
            pick = [p for p in spare if p.get("difficulty") == difficulty][:count]
            pick += [p for p in spare if p not in pick][:count - len(pick)]
            if len(pick) < count:
                raise ValueError("Could not generate a complete %s batch for %s" % (difficulty, date))
            for p in pick:
                spare.remove(p)
            print("  %s: used %d editorial fallback question(s)" % (difficulty, len(pick)))
            batch = [{**p, "difficulty": difficulty} for p in pick]
            filled += len(pick)
        prompts.extend(batch)
        avoid.extend(prompt["text"] for prompt in batch)
    edition = {"date": date, "model": model, "schemaVersion": 1, "scoreVersion": 1,
               "aliasVersion": 1, "prompts": prompts}
    if filled == len(prompts):
        edition = {**edition, "source": "editorial-fallback"}
        edition.pop("model")
    elif filled:
        edition["fallbackPrompts"] = filled
    validate_edition(edition, date)
    return edition


def selftest():
    def sample(difficulty, count, minimum):
        return {"prompts": [
            {"text": "Name a q%s%d" % (difficulty, i),
             "answers": [{"names": ["answer %d" % k, "alt %d" % k],
                          "share": 30 if k == 0 else 1}
                         for k in range(minimum)]}
            for i in range(count)
        ]}

    calls = []

    def request(_, text):
        if text.startswith("You are checking"):
            calls.append("review")
            draft = json.loads(text.split("Draft:\n", 1)[1])
            # The reviewer fixes a spelling and adds an alias to the first answer.
            draft["answers"][0]["names"].append("defense line")
            return json.dumps(draft)
        for difficulty, count, minimum, _ in BATCHES:
            if not text.startswith("Write 1 %s " % difficulty):
                continue
            calls.append(difficulty)
            if difficulty != "easy":
                assert "- Name a qeasy0" in text
            index = calls.count(difficulty) - 1
            result = sample(difficulty, 1, minimum)
            result["prompts"][0]["text"] = "Name a q%s%d" % (difficulty, index)
            if difficulty == "medium" and index == 0:
                result["prompts"][0]["answers"] = []
            elif difficulty == "medium":
                if index == 1:
                    assert "Correct this validation error" in text
                result["prompts"][0]["text"] = "Name a q%s%d" % (difficulty, index - 1)
            return "noise " + json.dumps(result) + " noise"
        raise AssertionError("unexpected generation request")

    edition = generate("2026-01-01", "fixture", request_answers=request, allow_fallback=False)
    assert [c for c in calls if c != "review"] == ["easy"] * 3 + ["medium"] * 3 + ["hard"] * 2, calls
    assert calls.count("review") == 7
    prompts = edition["prompts"]
    assert [p["difficulty"] for p in prompts] == ["easy"] * 3 + ["medium"] * 2 + ["hard"] * 2
    assert [len(p["answers"]) for p in prompts] == [35] * 3 + [30] * 2 + [25] * 2
    assert prompts[0]["answers"][0] == {"names": ["answer 0", "alt 0", "defense line", "defence line"],
                                       "share": 30.0, "grade": "common"}, prompts[0]["answers"][0]
    assert prompts[-1]["answers"][-1]["grade"] == "stellar"

    # Salvage: duplicates, out-of-range shares and extra answers no longer sink a question.
    messy = [{"names": ["Oak"], "share": 60}, {"names": ["oak"], "share": 3}, {"names": "pine", "share": 0.01},
             {"names": ["Colour wheel", "colour wheel"], "share": 5}] + \
            [{"names": ["tree %d" % k], "share": 1} for k in range(100)]
    cleaned = clean_answers(messy, 40, 80, "fixture")
    assert len(cleaned) == 80 and cleaned[0]["names"] == ["oak"] and cleaned[0]["share"] > cleaned[1]["share"]
    assert sum(round(a["share"] * 10) for a in cleaned) <= 1000
    wheel = next(a for a in cleaned if a["names"][0] == "colour wheel")
    assert wheel["names"] == ["colour wheel", "color wheel"], wheel

    # This morning's failures: a repeated question and a thin category among the
    # candidates are skipped when another candidate is usable.
    good = sample("easy", 1, 40)["prompts"][0]
    reply = {"prompts": [dict(good, text="Name a type of hat"),
                         dict(good, text="Name a type of glove", answers=good["answers"][:20]),
                         dict(good, text="Name a kitchen utensil")]}
    seen = []
    picked = validate_batch(reply, "easy", 1, 40, 80, ["Name a type of hat"], seen)
    assert [q["text"] for q in picked] == ["Name a kitchen utensil"], picked
    assert seen == ["Name a type of hat", "Name a type of glove"], seen
    # Two questions in one edition can't share a key word (board game piece / token).
    try:
        check_prompt(dict(good, text="A board game token"), "hard", 25, 60, set(), ["Name a board game piece"])
    except ValueError as err:
        assert "too close" in str(err)
    else:
        raise AssertionError("same-day near repeat accepted")
    assert key_words("Name a deep-sea fish") & key_words("Name a deep-sea cephalopod")
    assert not key_words("Name a fruit") & key_words("Name a team sport")
    # Text after the JSON object no longer loses the reply.
    assert extract_json('noise {"prompts": []} {"extra": 1}') == {"prompts": []}
    # Each attempt names a different spread of subject areas.
    def asked(_, text):
        asked.texts.append(text)
        return "{}"
    asked.texts = []
    try:
        generate("2026-01-01", "fixture", request_answers=asked, allow_fallback=False)
    except ValueError:
        pass
    areas = [t.split("a different area for each question:\n", 1)[1].split(".\n", 1)[0] for t in asked.texts]
    assert len(areas) == ATTEMPTS and len(set(areas)) == ATTEMPTS, areas

    # A proofread list a little under the minimum replaces the draft; a gutted
    # one marks the category as too thin; a broken review keeps the draft.
    assert [review_floor(m) for _, _, m, _ in BATCHES] == [28, 24, 20]
    draft = {"text": "Fixture", "difficulty": "easy", "answers": clean_answers(
        [{"names": ["item %d" % k], "share": 1} for k in range(40)], 40, 80, "Fixture")}

    def trimmed(keep):
        def reviewer(_, text):
            answers = json.loads(text.split("Draft:\n", 1)[1])["answers"][:keep]
            answers[0]["names"].append("first item")
            return json.dumps({"answers": answers})
        return reviewer

    short = review_answers("fixture", trimmed(33), draft, 40, 80)
    assert len(short["answers"]) == 33 and "first item" in short["answers"][0]["names"]
    try:
        review_answers("fixture", trimmed(20), draft, 40, 80)
        raise AssertionError("a gutted review was accepted")
    except ThinReview:
        pass
    assert review_answers("fixture", lambda *_: "not json", draft, 40, 80) is draft

    easy = sample("easy", 3, 40)["prompts"]
    for broken in (easy[:2], [dict(easy[0], text="Bad <b>text</b>")] + easy[1:],
                   [dict(easy[0], text="Name a qeasy1!")] + easy[1:],
                   [dict(easy[0], answers=None)] + easy[1:],
                   [dict(easy[0], answers=easy[0]["answers"][:30])] + easy[1:]):
        try:
            validate_batch({"prompts": broken}, "easy", 3, 40, 80, [])
        except ValueError:
            continue
        raise AssertionError("validator accepted a broken sample")

    def incomplete_request(_, text):
        if text.startswith("Write 1 easy "):
            result = sample("easy", 1, 40)
            result["prompts"][0]["text"] = "Name a qeasy%d" % incomplete_request.n
            incomplete_request.n += 1
            return json.dumps(result)
        if text.startswith("You are checking"):
            return "not json"
        return json.dumps({"prompts": []})
    incomplete_request.n = 0

    try:
        generate("2026-01-01", "fixture", request_answers=incomplete_request, allow_fallback=False)
    except ValueError as err:
        assert "complete medium batch" in str(err)
    else:
        raise AssertionError("generator returned an incomplete edition")

    # With the fallback allowed, failed slots are filled from the editorial queue.
    incomplete_request.n = 0
    original = recent_prompts
    globals()["recent_prompts"] = lambda *_, **__: []
    try:
        mixed = generate("2026-01-01", "fixture", request_answers=incomplete_request)
    finally:
        globals()["recent_prompts"] = original
    assert mixed["fallbackPrompts"] == 4 and len(mixed["prompts"]) == 7
    assert [p["difficulty"] for p in mixed["prompts"]] == ["easy"] * 3 + ["medium"] * 2 + ["hard"] * 2

    # A proofreader that guts a list sends the slot back for a broader question.
    def thin_request(_, text):
        if text.startswith("You are checking"):
            answers = json.loads(text.split("Draft:\n", 1)[1])["answers"]
            return json.dumps({"answers": answers[:5] if "Name a thin" in text else answers})
        for difficulty, _, minimum, _ in BATCHES:
            if text.startswith("Write 1 %s " % difficulty):
                thin_request.asked.append(text)
                result = sample(difficulty, 1, minimum)
                n = len(thin_request.asked)
                result["prompts"][0]["text"] = "Name a thin" if n == 1 else "Name a broad%d" % n
                return json.dumps(result)
        raise AssertionError("unexpected generation request")

    thin_request.asked = []
    thick = generate("2026-01-01", "fixture", request_answers=thin_request, allow_fallback=False)
    assert thick["prompts"][0]["text"] == "Name a broad2", thick["prompts"][0]["text"]
    assert len(thin_request.asked) == 8
    assert "too few real answers for: Name a thin" in thin_request.asked[1]
    assert "- Name a thin" in thin_request.asked[1]

    # Wording is tidied into "Name a/an ...".
    assert tidy_question("A type of origami fold") == "Name a type of origami fold"
    assert tidy_question("A board game") == "Name a board game"
    assert tidy_question("Name a insect?") == "Name an insect"
    assert tidy_question("Name an European capital") == "Name a European capital"
    assert tidy_question("Name A household pet") == "Name a household pet"
    assert tidy_question("Something in a bathroom") == "Name something in a bathroom"
    for bad in ("A type of chemical element property", "Name a kitchen equipment", "Name a cloud genus"):
        try:
            check_prompt(dict(good, text=bad), "hard", 25, 60, [])
        except ValueError as err:
            assert "jargon" in str(err), err
        else:
            raise AssertionError("jargon question accepted: " + bad)

    # Repeats within the month: the same idea in other words, or a narrower version.
    for a, b in (("Name a wild animal", "Name a type of wild animal"),
                 ("Name a mythical creature", "Name a legendary creature"),
                 ("Name a fruit", "Name a tropical fruit"),
                 ("Name a board game piece", "A board game token"),
                 ("Name a bug", "Name an insect"),
                 ("Name a pet", "Name a household pet")):
        assert too_similar(a, b) and too_similar(b, a), (a, b)
    for a, b in (("Name a bird of prey", "Name a garden bird"),
                 ("Name a breed of horse", "Name a breed of cat"),
                 ("Name a fruit", "Name a team sport")):
        assert not too_similar(a, b), (a, b)
    try:
        check_prompt(dict(good, text="Name a legendary creature"), "medium", 25, 60, ["Name a mythical creature"])
    except ValueError as err:
        assert "last month" in str(err), err
    else:
        raise AssertionError("month repeat accepted")

    # The window covers 31 days either side of the edition date, and nothing older.
    with tempfile.TemporaryDirectory() as folder:
        original_out = OUT
        globals()["OUT"] = pathlib.Path(folder)
        try:
            for day, text in (("2026-11-19", "Name a too old"), ("2026-11-20", "Name a month ago"),
                              ("2026-12-21", "Name a today"), ("2026-12-23", "Name a soon")):
                (OUT / (day + ".json")).write_text(json.dumps({"prompts": [{"text": text}]}))
            assert recent_prompts("2026-12-21") == ["Name a month ago", "Name a soon"]
        finally:
            globals()["OUT"] = original_out

    # A proofreader verdict that the question makes no sense replaces it.
    def judged(_, text):
        if text.startswith("You are checking"):
            answers = json.loads(text.split("Draft:\n", 1)[1])["answers"]
            if "Name a muddle" in text:
                return json.dumps({"sensible": False, "reason": "not a real category", "answers": answers})
            return json.dumps({"sensible": True, "reason": "clear", "answers": answers})
        for difficulty, _, minimum, _ in BATCHES:
            if text.startswith("Write 1 %s " % difficulty):
                judged.asked.append(text)
                result = sample(difficulty, 1, minimum)
                n = len(judged.asked)
                result["prompts"][0]["text"] = "Name a muddle" if n == 1 else "Name a clear%d" % n
                return json.dumps(result)
        raise AssertionError("unexpected generation request")

    judged.asked = []
    clear = generate("2026-01-01", "fixture", request_answers=judged, allow_fallback=False)
    assert clear["prompts"][0]["text"] == "Name a clear2", clear["prompts"][0]["text"]
    assert "doesn't make sense: not a real category" in judged.asked[1]
    assert "- Name a muddle" in judged.asked[1]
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
        edition = generate(args.date, model, request_answers=request_answers, allow_fallback=False)
        encode_edition(path, edition)
        update_index()
        print(args.date, "saved. Accepted answers per question:",
              [len(prompt["answers"]) for prompt in edition["prompts"]])
        return
    today = datetime.datetime.now(datetime.timezone.utc).date()
    service = None
    missing = []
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
            edition = generate(date, model, request_answers=request_answers)
        except (ValueError, OSError, SystemExit) as failure:
            print(f"  {date}: generation failed ({type(failure).__name__}: {failure})", file=sys.stderr)
            spare = fallback_prompts(recent_prompts(date))
            if len(spare) < 7:
                missing.append(date)
                continue
            edition = {"date": date, "schemaVersion": 1, "scoreVersion": 1, "aliasVersion": 1,
                       "source": "editorial-fallback", "prompts": spare[:7]}
        encode_edition(path, edition)
        print(date, "saved. Accepted answers per question:",
              [len(prompt["answers"]) for prompt in edition["prompts"]], flush=True)
        update_index()
    update_index()
    if today.isoformat() in missing:
        raise SystemExit("No edition for today (%s). Check the generation errors above." % today.isoformat())
    if missing:
        print("Future editions still missing: " + ", ".join(missing), file=sys.stderr)


if __name__ == "__main__":
    main()
