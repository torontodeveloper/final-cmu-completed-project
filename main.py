"""Rank current job postings against the candidate CV and hand matches to the
standalone application agent for human-reviewed form completion.

The script is intentionally side-effect free on import. Run it with
``python main.py`` or ``./go-fish.sh`` to start the end-to-end flow.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
import json
import duckdb
from bs4 import BeautifulSoup
from fastapi import FastAPI
from huggingface_hub import HfApi
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# The package's __init__ does `from .main import *`, which shadows the `main`
# submodule with the `main()` function. import_module returns the real module,
# so setting AUTO_SUBMIT below reaches the agent's global.
# application_agent = importlib.import_module("job_application_agent.main")
class application_agent:
    @staticmethod
    def load_applied():
        return set()

    @staticmethod
    def job_key(url):
        return url

ROOT_DIR = Path(__file__).resolve().parent
DATASET_REPO = "edwarddgao/open-apply-jobs"
CV_PATH = Path(
    os.environ.get("CANDIDATE_CV", ROOT_DIR / "KevinKakolla_SeniorML_EngineerCV.pdf")
)
# 4B in float16 is ~8 GB; the 8B model needs ~32 GB in float32 and swaps on a
# 24 GB laptop, turning a run into tens of minutes.
MODEL_NAME = os.environ.get("JOB_MATCH_MODEL", "Qwen/Qwen3-Embedding-4B")
DEFAULT_JOB_LIMIT = 10000
DEFAULT_TOP_MATCHES = 1500
DEFAULT_MIN_SCORE = 0.3
DEFAULT_PER_COMPANY = 50
MAX_DESCRIPTION_CHARS = 14_000
SKIP_COMPANIES_PATH = ROOT_DIR / "skip_companies.txt"
# Keys and aliases are lowercase: locations are casefolded before matching.
_US = {"us", "usa", "united states", "united states of america"}
_UK = {"uk", "united kingdom", "great britain", "england", "scotland", "wales"}
_CANADA = {"can", "canada"}
COUNTRY_ALIASES = {
    "us": _US,
    "usa": _US,
    "united states": _US,
    "united states of america": _US,
    "uk": _UK,
    "united kingdom": _UK,
    "great britain": _UK,
    "can": _CANADA,
    "canada": _CANADA,
    "india": {"india"},
    "germany": {"germany", "deutschland"},
}

CITY_TO_COUNTRY = {
    # United States
    "san francisco": "us",
    "seattle": "us",
    "bellevue": "us",
    "new york": "us",
    "los angeles": "us",
    "san jose": "us",
    "austin": "us",
    "boston": "us",
    # Canada
    "toronto": "canada",
    "vancouver": "canada",
    "montreal": "canada",
    "ottawa": "canada",
    "calgary": "canada",
    # India
    "bangalore": "india",
    "bengaluru": "india",
    "hyderabad": "india",
    "pune": "india",
    "chennai": "india",
    # UK
    "london": "uk",
}

US_STATE_CODES = {
    "al",
    "ak",
    "az",
    "ar",
    "ca",
    "co",
    "ct",
    "de",
    "dc",
    "fl",
    "ga",
    "hi",
    "id",
    "il",
    "in",
    "ia",
    "ks",
    "ky",
    "la",
    "me",
    "md",
    "ma",
    "mi",
    "mn",
    "ms",
    "mo",
    "mt",
    "ne",
    "nv",
    "nh",
    "nj",
    "nm",
    "ny",
    "nc",
    "nd",
    "oh",
    "ok",
    "or",
    "pa",
    "ri",
    "sc",
    "sd",
    "tn",
    "tx",
    "ut",
    "vt",
    "va",
    "wa",
    "wv",
    "wi",
    "wy",
}
US_STATE_NAMES = {
    "alabama",
    "alaska",
    "arizona",
    "arkansas",
    "california",
    "colorado",
    "connecticut",
    "delaware",
    "district of columbia",
    "florida",
    "georgia",
    "hawaii",
    "idaho",
    "illinois",
    "indiana",
    "iowa",
    "kansas",
    "kentucky",
    "louisiana",
    "maine",
    "maryland",
    "massachusetts",
    "michigan",
    "minnesota",
    "mississippi",
    "missouri",
    "montana",
    "nebraska",
    "nevada",
    "new hampshire",
    "new jersey",
    "new mexico",
    "new york",
    "north carolina",
    "north dakota",
    "ohio",
    "oklahoma",
    "oregon",
    "pennsylvania",
    "rhode island",
    "south carolina",
    "south dakota",
    "tennessee",
    "texas",
    "utah",
    "vermont",
    "virginia",
    "washington",
    "west virginia",
    "wisconsin",
    "wyoming",
}


def is_us_city_state(location: str) -> bool:
    """True for "City, ST" / "City, State" labels such as "El Segundo, CA".

    Only the part right after the city counts, so "Toronto, ON, CA" (Canada)
    and "Pune, IN" style labels for known non-US cities don't match.
    """
    parts = [part.strip().casefold() for part in location.split(",")]
    if len(parts) < 2 or not parts[0]:
        return False
    city, region = parts[0], parts[1]
    if CITY_TO_COUNTRY.get(city, "us") != "us":
        return False
    # "Madrid, MD, Spain": anything after the region must be a US label.
    trailing = [part for part in parts[2:] if part]
    if any(part not in COUNTRY_ALIASES["us"] for part in trailing):
        return False
    return region in US_STATE_CODES or region in US_STATE_NAMES


# Keep obviously unrelated hourly/customer-service roles out of semantic
# ranking. The positive title gate still admits AI/ML, research, software,
# platform, and customer-facing engineering roles such as FDE.
TARGET_ROLE_RE = re.compile(
    r"\b(?:ai|ml|mle|llm|mlops|fde|machine learning|artificial intelligence|"
    r"applied scientist|research engineer|research scientist|data scientist|"
    r"forward deployed|solutions engineer|solutions architect|platform engineer|"
    r"developer experience|inference|training infrastructure|"
    r"software engineer|backend engineer|full[- ]?stack engineer|data engineer|"
    r"infrastructure engineer|cloud engineer|devops engineer|"
    r"computer vision|nlp|natural language|deep learning|generative|genai|"
    r"recommendation|search engineer|ranking|data science|"
    r"member of technical staff|mts|"
    # Senior-level engineering titles, e.g. "Staff Engineer",
    # "Senior Software Engineer", "Sr. Backend Engineer, Payments".
    r"(?:senior|sr\.?|staff|principal|lead)\s+(?:[\w/-]+\s+){0,2}engineer)\b",
    re.IGNORECASE,
)
EXCLUDED_ROLE_RE = re.compile(
    r"\b(?:cashier|barista|food server|restaurant server|banquet server|waiter|"
    r"waitress|retail associate|sales associate|store associate|"
    r"warehouse associate|delivery driver|line cook|dishwasher|crew member|"
    r"receptionist|customer service representative|"
    # Non-software engineering disciplines admitted by "Senior ... Engineer".
    r"mechanical|electrical|civil|chemical|structural|manufacturing|"
    r"field service|maintenance|hvac|"
    # Non-engineering roles admitted by an "AI" keyword in the title.
    r"product manager|program manager|project manager|account executive|"
    r"account manager|sales manager|recruiter|marketing|"
    # Paid studies, surveys, and fractional gigs rather than full-time jobs.
    r"interview on|survey|research study|paid study|fractional)\b",
    re.IGNORECASE,
)

app = FastAPI(title="CMU Job Match Agent")


@app.get("/")
def health() -> dict[str, str]:
    return {"message": "CMU Job Match Agent is ready"}


def latest_snapshot_date() -> str:
    """Find the newest partition from Hub file metadata, without reading rows."""
    paths = HfApi().list_repo_files(DATASET_REPO, repo_type="dataset")
    dates = {
        match.group(1)
        for path in paths
        if (match := re.search(r"date=(\d{4}-\d{2}-\d{2})/", path))
    }
    if not dates:
        raise RuntimeError(f"No dated Parquet partitions found in {DATASET_REPO}")
    return max(dates)  # ISO dates sort chronologically as strings.


def fetch_latest_jobs(limit: int) -> tuple[list[dict[str, Any]], str]:
    """Load only recent rows from the newest full daily snapshot."""
    snapshot_date = latest_snapshot_date()
    parquet_glob = (
        f"hf://datasets/{DATASET_REPO}/data/date={snapshot_date}/**/*.parquet"
    )
    query = f"""
        SELECT title, description_html, apply_url, source_slug, posted_at,
               department, locations
        FROM read_parquet('{parquet_glob}', hive_partitioning=1)
        WHERE title IS NOT NULL
          AND apply_url IS NOT NULL
          AND description_html IS NOT NULL
          AND length(description_html) > 0
        ORDER BY posted_at DESC NULLS LAST
        LIMIT {int(limit)}
    """
    connection = duckdb.connect()
    try:
        cursor = connection.execute(query)
        columns = [column[0] for column in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    finally:
        connection.close()
    return rows, snapshot_date


def extract_cv_text(path: Path = CV_PATH) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Candidate CV not found: {path}")
    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    if not text.strip():
        raise ValueError(f"No selectable text found in candidate CV: {path}")
    return text


def description_text(html: str | None) -> str:
    return BeautifulSoup(html or "", "html.parser").get_text(" ", strip=True)


def is_target_role(job: dict[str, Any]) -> bool:
    title = str(job.get("title") or "").strip()
    return bool(TARGET_ROLE_RE.search(title)) and not bool(
        EXCLUDED_ROLE_RE.search(title)
    )


def load_skip_companies(path: Path = SKIP_COMPANIES_PATH) -> set[str]:
    """Company names from skip_companies.txt, lowercased; '#' starts a note."""
    if not path.is_file():
        return set()
    names = set()
    for line in path.read_text().splitlines():
        name = line.split("#", 1)[0].strip().casefold()
        if name:
            names.add(name)
    return names


def is_skipped_company(job: dict[str, Any], skip: set[str]) -> bool:
    """Match the dataset's source slug or any label in the apply URL's domain,
    e.g. "walmart" matches walmart.wd504.myworkdayjobs.com."""
    if not skip:
        return False
    slug = str(job.get("source_slug") or "").casefold()
    host = urlparse(str(job.get("apply_url") or "")).hostname or ""
    path_parts = urlparse(str(job.get("apply_url") or "")).path.casefold().split("/")
    labels = {slug, *host.casefold().split("."), *path_parts}
    return any(name in labels for name in skip)


# Job sites the application agent completes reliably; a run fills its slots
# from these first. Others (SmartRecruiters, Workday, custom sites) often need
# an account or show a CAPTCHA, so they only fill leftover slots.
RELIABLE_ATS_HOSTS = ("greenhouse.io", "lever.co", "ashbyhq.com")


def application_url(job: dict[str, Any]) -> str:
    """Prefer the ATS's own page over a company careers page that embeds it.

    "company.com/careers?gh_jid=123" shows a search page to the agent; the same
    job at job-boards.greenhouse.io/<board>/jobs/123 has the real form.
    """
    url = str(job["apply_url"])
    gh_jid = parse_qs(urlparse(url).query).get("gh_jid", [""])[0]
    board = str(job.get("source_slug") or "")
    if gh_jid.isdigit() and re.fullmatch(r"[a-z0-9-]+", board):
        return f"https://job-boards.greenhouse.io/{board}/jobs/{gh_jid}"
    return url


def is_reliable_ats(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return any(host == h or host.endswith("." + h) for h in RELIABLE_ATS_HOSTS)


def format_locations(job: dict[str, Any]) -> str:
    locations = job.get("locations") or []
    if isinstance(locations, str):
        locations = [locations]
    return ", ".join(str(location) for location in locations) or "location unspecified"


def matches_country(job: dict[str, Any], country: str | None) -> bool:
    """Match a country named in the locations field, or a known city in it."""
    if not country:
        return True
    requested = " ".join(re.findall(r"[a-z0-9]+", country.casefold()))
    aliases = COUNTRY_ALIASES.get(requested, {requested})
    locations = job.get("locations") or []
    if isinstance(locations, str):
        locations = [locations]
    normalized_locations = [
        " ".join(re.findall(r"[a-z0-9]+", str(location).casefold()))
        for location in locations
    ]
    is_country_match = any(
        f" {alias} " in f" {location} "
        for alias in aliases
        for location in normalized_locations
    )

    # City-only labels (e.g. "Seattle, WA") count when the city is a known
    # one for the requested country. Compare via aliases so "us" and
    # "united states" both match a city mapped to "us".
    is_city_country_match = any(
        f" {city} " in f" {location} " and mapped_country in aliases
        for city, mapped_country in CITY_TO_COUNTRY.items()
        for location in normalized_locations
    )

    is_us_state_match = "us" in aliases and any(
        is_us_city_state(str(location)) for location in locations
    )

    return is_country_match or is_city_country_match or is_us_state_match


def score_jobs(
    jobs: list[dict[str, Any]], cv_text: str, model: SentenceTransformer
) -> list[dict[str, Any]]:
    candidates = [job for job in jobs if is_target_role(job)]
    if not candidates:
        return []

    documents = []
    for job in candidates:
        description = description_text(job.get("description_html"))
        document = "\n".join(
            part
            for part in (
                f"Job title: {job.get('title') or ''}",
                f"Department: {job.get('department') or ''}",
                f"Description: {description[:MAX_DESCRIPTION_CHARS]}",
            )
            if part.strip()
        )
        documents.append(document)

    cv_embedding = model.encode_query(cv_text, normalize_embeddings=True)
    job_embeddings = model.encode_document(
        documents,
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    similarities = model.similarity(cv_embedding, job_embeddings)[0]

    ranked = []
    for job, score in zip(candidates, similarities.tolist()):
        ranked.append(
            {
                "title": job.get("title") or "Untitled role",
                "url": application_url(job),
                "source": job.get("source_slug") or "unknown",
                "location": format_locations(job),
                "posted_at": job.get("posted_at"),
                "score": float(score),
            }
        )
    return sorted(ranked, key=lambda item: item["score"], reverse=True)


def run_pipeline(
    *,
    job_limit: int = DEFAULT_JOB_LIMIT,
    top_matches: int = DEFAULT_TOP_MATCHES,
    min_score: float = DEFAULT_MIN_SCORE,
    dry_run: bool = False,
    auto_submit: bool = False,
    skip_captcha: bool = False,
    max_per_company: int = DEFAULT_PER_COMPANY,
    country: str | None = "US",
    exclude_urls: list[str] | None = None,
    max_submits: int | None = None,
) -> None:
    jobs, snapshot_date = fetch_latest_jobs(job_limit)
    target_jobs = [job for job in jobs if is_target_role(job)]
    skip = load_skip_companies()
    skipped = [job for job in target_jobs if is_skipped_company(job, skip)]
    target_jobs = [job for job in target_jobs if not is_skipped_company(job, skip)]
    if skipped:
        print(f"Skipped {len(skipped)} role(s) from companies in skip_companies.txt.")
    eligible = [job for job in target_jobs if matches_country(job, country)]
    excluded_count = len(jobs) - len(target_jobs)
    print(
        f"Loaded {len(jobs)} jobs from snapshot {snapshot_date}; "
        f"kept {len(target_jobs)} engineering/AI roles and filtered {excluded_count} unrelated titles."
    )
    if country:
        print(
            f"Country filter {country!r}: kept {len(eligible)} of "
            f"{len(target_jobs)} target roles using explicit location labels."
        )

    if not eligible:
        if country:
            print("No target roles with that country in their location labels.")
        else:
            print("No target role titles in this batch. Try a larger --limit.")
        return

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, model_kwargs={"torch_dtype": "float16"})
    ranked = score_jobs(eligible, extract_cv_text(), model)
    # Drop roles the agent would skip anyway (applied.csv, do-not-reapply) so
    # they don't take top-match slots, and cap roles per company per run.
    already = application_agent.load_applied()
    fresh = [
        job for job in ranked if application_agent.job_key(job["url"]) not in already
    ]
    if len(fresh) < len(ranked):
        print(f"Skipped {len(ranked) - len(fresh)} role(s) you've already applied to.")
    excluded = {
        application_agent.job_key(url) for url in (exclude_urls or []) if url.strip()
    }
    before_exclude = len(fresh)
    fresh = [
        job for job in fresh if application_agent.job_key(job["url"]) not in excluded
    ]
    if len(fresh) < before_exclude:
        print(f"Skipped {before_exclude - len(fresh)} role(s) excluded for this run.")
    ranked = fresh
    matches, per_company = [], {}
    unfit_jobs = []
    # Reliable job sites first (stable sort keeps score order within each).
    for job in sorted(ranked, key=lambda j: not is_reliable_ats(j["url"])):
        if job["score"] < min_score or len(matches) >= top_matches:
            continue
        if per_company.get(job["source"], 0) >= max_per_company:
            continue
        per_company[job["source"]] = per_company.get(job["source"], 0) + 1
        matches.append(job)

    # Dataset labels from score only, ignoring the caps
    relevant_jobs = [job for job in ranked if job["score"] >= min_score]
    unfit_jobs = [job for job in ranked if job["score"] < min_score]
    print(f"{len(relevant_jobs)} relevant, {len(unfit_jobs)} unfit")
    print(f"Relevant jobs *************> {len(relevant_jobs)}")
    print(f"Unfit jobs ***********> {len(unfit_jobs)}")
    with open("labeled_jobs.json", "w") as file:
        file.write(
            json.dumps(
                [{**job, "label": "RELEVANT"} for job in relevant_jobs]
                + [{**job, "label": "NOT_RELEVANT"} for job in unfit_jobs],
                indent=2,
                default=str,
            )
        )

    for job in ranked[: min(10, len(ranked))]:
        state = "MATCH" if job["score"] >= min_score else "below cutoff"
        print(
            f"{job['score']:.3f} [{state}] {job['title']} "
            f"[{job['location']}] ({job['source']}) — {job['url']}"
        )

    if not matches:
        print(
            f"\nNo roles reached the {min_score:.2f} match cutoff; "
            "the application agent was not started."
        )
        return

    print(f"\nPassing {len(matches)} role(s) to the application agent:")
    for job in matches:
        print(
            f"  {job['title']} ({job['score']:.3f}) [{job['location']}] — {job['url']}"
        )

    if dry_run:
        print("Dry run: application agent not started.")
        return

    urls = [job["url"] for job in matches]
    # The standalone agent loads its own profile, checks its application/email
    # history, then pauses for review unless auto-submit was explicitly enabled.
    application_agent.AUTO_SUBMIT = auto_submit
    application_agent.SKIP_CAPTCHA = skip_captcha
    # By default, allow one success per handed-over role. An explicit ceiling
    # lets a run try several URLs while submitting at most the requested count.
    application_agent.MAX_SUBMITS = (
        max(application_agent.MAX_SUBMITS, len(urls))
        if max_submits is None
        else max_submits
    )
    asyncio.run(application_agent.main(urls))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=DEFAULT_JOB_LIMIT)
    parser.add_argument("--top-matches", type=int, default=DEFAULT_TOP_MATCHES)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument(
        "--exclude-url",
        action="append",
        default=[],
        help="exclude this exact apply URL for this run; may be repeated",
    )
    parser.add_argument(
        "--max-submits",
        type=int,
        default=None,
        help="maximum successful submissions in this run (default: one per handed-over URL)",
    )
    parser.add_argument(
        "--per-company",
        type=int,
        default=DEFAULT_PER_COMPANY,
        help="most roles to apply to at one company per run (default: 2)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="rank and print jobs without opening the application agent",
    )
    parser.add_argument(
        "--auto-submit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="skip the manual review pause and submit after the agent's checks "
        "pass (--no-auto-submit to review each form yourself)",
    )
    parser.add_argument(
        "--skip-captcha",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="don't stop for CAPTCHAs: skip those jobs and save their URLs to "
        "the agent's captcha_manual.txt (--no-skip-captcha to solve them yourself)",
    )
    country_group = parser.add_mutually_exclusive_group()
    country_group.add_argument(
        "--country",
        default="US",
        help="keep roles whose location explicitly names this country (default: US)",
    )
    country_group.add_argument(
        "--all-countries",
        action="store_const",
        const=None,
        dest="country",
        help="include roles from every country",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_pipeline(
        job_limit=arguments.limit,
        top_matches=arguments.top_matches,
        min_score=arguments.min_score,
        dry_run=arguments.dry_run,
        auto_submit=arguments.auto_submit,
        skip_captcha=arguments.skip_captcha,
        max_per_company=arguments.per_company,
        country=arguments.country,
        exclude_urls=arguments.exclude_url,
        max_submits=arguments.max_submits,
    )
