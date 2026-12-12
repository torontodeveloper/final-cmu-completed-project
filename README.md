# CMU Job Match Agent

This project ranks current job postings against the candidate CV, then hands
the best matches to the linked job application agent. The application agent
fills each form and pauses for human review; it does not submit automatically.

## Pipeline

1. Read the available date partitions from the Open-Apply Jobs dataset
   metadata and select the newest daily snapshot.
2. Query up to 10000 recent postings (`--limit`) from that snapshot with DuckDB.
3. Keep a wide set of AI/ML, data, research, software, infrastructure,
   senior/staff/principal engineering, and forward-deployed roles; filter
   unrelated titles (hourly roles, non-software engineering disciplines, paid
   studies, fractional gigs). The CV ranking then picks the best skill matches.
4. Extract text from the candidate CV PDF and rank job descriptions with the
   configured sentence-transformer model.
5. Send roles over the match threshold to the standalone job application
   agent, which applies its own duplicate/history checks and waits for review.

## Setup

Use Python 3.12 or newer. Install this project's dependencies and the linked
standalone agent in the same environment:

```bash
pip install -r requirements.txt
pip install -e ../job-application-agent
playwright install chromium
```

The standalone package needs its profile, LLM credentials, and browser setup
configured as described in its README. `go-fish.sh` loads that agent's `.env`
before launching Python when the file is present. Keep credentials and profile
data in the standalone agent, not in this project.

The default CV is `KevinKakolla_SeniorML_EngineerCV.pdf`. Set
`CANDIDATE_CV=/path/to/cv.pdf` to use another PDF. Set `JOB_MATCH_MODEL` to
override the default `Qwen/Qwen3-Embedding-4B` model (loaded in float16, about
8 GB; the 8B model needs more memory than a 24 GB laptop has).

## Run

```bash
./go-fish.sh
```

Preview the ranking without opening the application agent:

```bash
./go-fish.sh --dry-run
```

Options include `--limit`, `--top-matches`, `--min-score`, and `--country`.
Each run fills its slots from Greenhouse, Lever, and Ashby jobs first,
since the agent completes those reliably; company pages that embed Greenhouse
(`?gh_jid=`) are sent to the Greenhouse page directly. `--per-company` (default 2) caps roles per company in one run, and roles
you've already applied to are dropped before picking matches. `--top-matches` (default 25) is how many roles a run hands to the agent, and so
the most applications one run can submit. Only roles at or above
`--min-score` are passed.
Use `--exclude-url URL` one or more times to omit stale or already-handled jobs
for a single run. `--max-submits 1` caps successful submissions at one while
letting the agent move past forms it cannot complete.
The country filter matches country names in the dataset's locations field,
plus a short list of major cities (e.g. Seattle, Toronto, Bengaluru, London)
for city-only locations. For the US it also accepts "City, ST" and
"City, State" labels such as "El Segundo, CA". US is the default. Specify a
different country to change it, or use `--all-countries` for a worldwide search.
For example:

```bash
./go-fish.sh --country Germany
./go-fish.sh --all-countries --dry-run --limit 500 --top-matches 5 --min-score 0.32
```

To never apply to a company (for example, one that won't sponsor your visa),
add its name to `skip_companies.txt`, one per line. It's matched against the
job's source name and the apply URL's domain, so `walmart` also covers
`walmart.wd504.myworkdayjobs.com`.

The default minimum similarity score is a starting point, not a calibrated
probability of job fit. Review the ranked titles and URLs before changing it.

`./go-fish.sh` runs hands-off by default (`--auto-submit --skip-captcha`):

- The agent submits each application after its required-field and
  independent review checks pass, without pausing for you.
- It never stops for a CAPTCHA. It skips those jobs and appends their URLs to
  `captcha_manual.txt` in the agent's data directory so you can apply to them
  by hand in one sitting. It does not bypass CAPTCHA or other
  human-verification challenges.

Flags you pass override those defaults:

```bash
./go-fish.sh --no-auto-submit     # pause so you can review and submit each form
./go-fish.sh --no-skip-captcha    # stop at CAPTCHAs so you can solve them
```

With `--no-skip-captcha`, the agent scrolls the CAPTCHA into view and waits;
press Enter once it's solved, or type `s` to skip the job. Running
`python main.py` directly keeps both behaviors off unless you pass the flags.

## API

`uvicorn main:app --reload` serves a simple health endpoint at `/`. The
matching and application workflow runs through the CLI so importing the API
does not fetch data, load the model, or open a browser.

## Automatic runs

A launchd agent (`~/Library/LaunchAgents/com.kevin.gofish.plist`) runs
`scheduled-run.sh` at login and every 15 minutes while the laptop is awake,
so it fires shortly after the lid opens. The script applies only when the last
scheduled run was at least 6 hours ago (`GOFISH_MIN_HOURS`), waits for the
network, then runs `./go-fish.sh` with its hands-off defaults. Output goes to
`logs/gofish.log`.

```bash
tail -50 logs/gofish.log                                   # last run
rm logs/.last_scheduled_run                                # allow a run at the next check
launchctl bootout gui/$(id -u)/com.kevin.gofish            # turn off
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.kevin.gofish.plist  # turn on
```
