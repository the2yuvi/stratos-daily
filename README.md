# stratos-daily

The daily prompt feed for the Stratos iOS game.

Once a day a scheduled job asks an AI model for seven questions (three easy,
two medium, two hard), one question per request. Each question comes with
its ranked list of accepted answers, and each answer has aliases, an
estimated popularity share and a rarity grade calculated from that share.

How a question is built:

1. **Generate.** The model writes a concrete, everyday category in plain
   quiz-host English ("Name a breakfast food", "Name something in a first
   aid kit") and its answers, with the spellings, abbreviations and short
   forms players are likely to type listed as aliases. The wording is tidied
   into "Name a/an/something ..." with the right article, and questions with
   technical words (property, genus, equipment, concept, ...) are rejected.
2. **Clean.** The script drops unusable lines (bad names, duplicates,
   impossible shares) instead of rejecting the whole question. It keeps the
   highest-ranked answers, scales shares to total 100 percent or less, and adds
   British/American spelling variants (defense/defence, color/colour, ...).
   A question needs 35–80 answers (easy), 30–70 (medium) or 25–60 (hard),
   with at least eight rare answers under 2 percent.
   **No repeats for a month:** a question is rejected if it matches, or
   mostly shares its key words with, any question published within 31 days
   either side of its date. Synonyms count as the same word, so "mythical
   creature" repeats "legendary creature", "bug" repeats "insect" and
   "tropical fruit" repeats "fruit". Two questions in one day can't share
   any key word (no "garden bird" next to "bird of prey").
3. **Review.** A second request first judges whether the question makes
   sense (natural English, obvious membership, not specialist jargon); if
   not, the question is rejected and the slot retried with the reason. It
   then proofreads the list: it removes answers that don't fit, corrects
   misspellings and adds missing aliases. If the review
   reply is unusable, the cleaned draft is kept. If the review leaves fewer
   than 80 percent of the minimum (28 easy, 24 medium, 20 hard), the category
   is too thin: the question is rejected and the slot retried. On the last
   retry the draft is kept rather than leaving the slot empty.

Rejected questions are retried up to four times. Each retry sends the error
back, adds the rejected question to the avoid list and suggests a different
mix of subject areas, so the model doesn't keep making the same pick. If a slot still fails, an unused question from
`editorial-fallback.json` fills it, so one bad reply doesn't lose the whole
day. The edition is saved as `daily/YYYY-MM-DD.json` and listed in
`daily/index.json`. The app downloads the file for the player's date, so
everyone gets the same seven prompts. If a file is missing the app uses its
built-in prompts.

The job writes today and the next two days and never rewrites a day that
already has a file. If one day fails it still tries the others. The run is
marked failed only when today has no edition.

## One-time setup

Settings > Secrets and variables > Actions > New repository secret. Add one:

- `GEMINI_API_KEY`: a Gemini API key (used first when set), or
- `STRATOS`: an OpenAI API key.

Optional variables: `GEMINI_MODEL` (default `gemini-3.5-flash-lite`) or
`OPENAI_MODEL` (default: a small model your key can use).

Then go to Actions > "Daily prompts" > Run workflow to create the first files.
To fill one missing past or future date, enter it in the `edition_date` box.

## Files

- `scripts/generate.py`: asks for the prompts, cleans, reviews and validates
  them, writes the files. `python scripts/generate.py --selftest` runs the
  checks without an API key.
- `.github/workflows/daily.yml`: the schedule (00:05 UTC every day).
- `editorial-fallback.json`: hand-reviewed sets of seven questions used when
  generation fails. A spare question too like one from the last 31 days is
  skipped; add new sets when the queue runs low.
- `daily/`: one JSON file per date, plus `index.json`.

The answer percentages are the model's estimates, not real player data.
