"""
LangChain tools that wrap the Adzuna Jobs API.
The model decides how and when to call these tools.
"""

from __future__ import annotations

import os
import time
import logging
from typing import Optional

import requests
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"

# Country-code mapping for common locations (assumption: default to "us" when
# country cannot be inferred — noted in run_notes).
LOCATION_TO_COUNTRY: dict[str, str] = {
    "us": "us", "usa": "us", "united states": "us",
    "uk": "gb", "united kingdom": "gb", "england": "gb",
    "canada": "ca", "australia": "au",
    "india": "in", "bangalore": "in", "bengaluru": "in",
    "mumbai": "in", "delhi": "in", "hyderabad": "in",
    "germany": "de", "france": "fr", "netherlands": "nl",
    "singapore": "sg", "brazil": "br", "mexico": "mx",
    "new zealand": "nz", "poland": "pl", "russia": "ru",
    "south africa": "za", "austria": "at", "belgium": "be",
    "italy": "it", "spain": "es",
    # US states → us
    "texas": "us", "california": "us", "new york": "us",
    "florida": "us", "illinois": "us", "washington": "us",
    "georgia": "us", "ohio": "us", "north carolina": "us",
    "michigan": "us", "pennsylvania": "us",
}


def _infer_country(location: str) -> str:
    loc_lower = location.lower().strip()
    for key, code in LOCATION_TO_COUNTRY.items():
        if key in loc_lower:
            return code
    return "us"  # default assumption — will be noted in run_notes


def _adzuna_get(country: str, params: dict) -> dict:
    """Make one GET request to Adzuna, with retry on 429 / 5xx."""
    app_id = os.environ.get("ADZUNA_APP_ID", "")
    app_key = os.environ.get("ADZUNA_APP_KEY", "")
    if not app_id or not app_key:
        raise ValueError(
            "ADZUNA_APP_ID and ADZUNA_APP_KEY must be set in the environment."
        )

    url = f"{ADZUNA_BASE}/{country}/search/1"
    params = {**params, "app_id": app_id, "app_key": app_key, "content-type": "application/json"}

    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                wait = 2 ** attempt * 5
                logger.warning("Adzuna rate-limit hit; waiting %ds", wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.Timeout:
            logger.warning("Adzuna timeout on attempt %d", attempt + 1)
            if attempt == 2:
                raise
            time.sleep(2)
        except requests.exceptions.RequestException as exc:
            if attempt == 2:
                raise
            logger.warning("Adzuna error on attempt %d: %s", attempt + 1, exc)
            time.sleep(2)

    raise RuntimeError("Adzuna API unreachable after 3 attempts")


@tool
def search_jobs(
    query: str,
    location: str,
    results_per_page: int = 50,
    max_days_old: int = 30,
    salary_min: Optional[int] = None,
    salary_max: Optional[int] = None,
) -> list[dict]:
    """
    Search the Adzuna jobs API for real, current postings.

    Args:
        query: Job title or keyword string, e.g. "data analyst" or "software engineer".
        location: City, state, or country, e.g. "Bangalore" or "Texas".
        results_per_page: How many postings to fetch (max 50 per call).
        max_days_old: Only include postings posted within this many days.
        salary_min: Optional minimum salary filter.
        salary_max: Optional maximum salary filter.

    Returns:
        List of posting dicts with keys: id, title, company, location,
        salary_min, salary_max, description, created, redirect_url.
    """
    country = _infer_country(location)
    params: dict = {
        "what": query,
        "where": location,
        "results_per_page": min(results_per_page, 50),
        "max_days_old": max_days_old,
        "sort_by": "date",
    }
    if salary_min:
        params["salary_min"] = salary_min
    if salary_max:
        params["salary_max"] = salary_max

    data = _adzuna_get(country, params)
    results = data.get("results", [])

    postings = []
    for r in results:
        loc_obj = r.get("location", {})
        location_str = ", ".join(loc_obj.get("area", [])) if loc_obj else ""
        postings.append(
            {
                "id": r.get("id", ""),
                "title": r.get("title", ""),
                "company": r.get("company", {}).get("display_name", "Unknown"),
                "location": location_str or r.get("location", {}).get("display_name", ""),
                "salary_min": r.get("salary_min"),
                "salary_max": r.get("salary_max"),
                "description": r.get("description", "")[:350],  # truncate for context window
                "created": r.get("created", ""),
                "redirect_url": r.get("redirect_url", ""),
            }
        )
    return postings


@tool
def get_job_count(query: str, location: str, max_days_old: int = 30) -> dict:
    """
    Get the total count of matching jobs on Adzuna without fetching full details.
    Useful for gauging market size before fetching.

    Args:
        query: Job title keyword.
        location: City/state/country.
        max_days_old: Recency filter.

    Returns:
        Dict with 'count' (int) and 'country_used' (str).
    """
    country = _infer_country(location)
    params = {
        "what": query,
        "where": location,
        "results_per_page": 1,
        "max_days_old": max_days_old,
    }
    data = _adzuna_get(country, params)
    return {"count": data.get("count", 0), "country_used": country}
