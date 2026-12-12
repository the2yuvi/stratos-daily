# stratos-daily

The daily prompt feed for the Stratos iOS game.

Once a day a scheduled job asks the OpenAI API for seven questions in three
batches (three easy, two medium, two hard). Every question and its accepted
answers are generated in the same response. The job retries incomplete batches
and publishes only complete editions. Each answer includes aliases, an estimated
popularity share, and a rarity grade calculated from that share.
The job checks 65–80 answers for each easy prompt, 55–70 for medium, and 45–60
for hard, then saves the edition as
`daily/YYYY-MM-DD.json`. The app downloads the file for the player's date, so
everyone gets the same seven prompts. If a file is missing the app uses its
built-in prompts.

The job writes today and the next two days, and never rewrites a day that
already has a file.

## One-time setup

1. Settings > Secrets and variables > Actions > New repository secret.
   Name: `STRATOS`. Value: your OpenAI API key.
2. Actions tab > "Daily prompts" > Run workflow, to create the first files.

Optional: under the Variables tab add `OPENAI_MODEL` to choose the model.
Without it the job picks a small model your key can use.

## Files

- `scripts/generate.py`: asks for the prompts, validates them, writes the files.
- `.github/workflows/daily.yml`: the schedule (00:05 UTC every day).
- `daily/`: one JSON file per date.

The answer percentages are the model's estimates, not real player data.
