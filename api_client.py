"""API client for GridWorld RL, with retry/backoff on transient errors."""

import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

GW_URL = "https://www.notexponential.com/aip2pgaming/api/rl/gw.php"
SCORE_URL = "https://www.notexponential.com/aip2pgaming/api/rl/score.php"

HEADERS = {
    "x-api-key": os.getenv("API_KEY"),
    "userid": os.getenv("USER_ID"),
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Content-Type": "application/x-www-form-urlencoded",
}

MAX_RETRIES = 6
BACKOFF_BASE = 2.0  # seconds


def _request(method, url, **kwargs):
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.request(method, url, headers=HEADERS, timeout=30, **kwargs)
            resp.raise_for_status()
            return resp.json()
        except (requests.ConnectionError, requests.Timeout,
                requests.HTTPError, ValueError) as e:
            last_exc = e
            wait = BACKOFF_BASE * (2 ** attempt)
            print(f"  [api retry {attempt+1}/{MAX_RETRIES} after {wait:.1f}s: {type(e).__name__}]")
            time.sleep(wait)
    raise last_exc


def get_gw(params):
    return _request("GET", GW_URL, params=params)


def post_gw(data):
    return _request("POST", GW_URL, data=data)


def get_score(params):
    return _request("GET", SCORE_URL, params=params)
