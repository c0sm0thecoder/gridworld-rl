"""API client for GridWorld RL."""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

# Two separate endpoints for GridWorld RL
GW_URL = "https://www.notexponential.com/aip2pgaming/api/rl/gw.php"
SCORE_URL = "https://www.notexponential.com/aip2pgaming/api/rl/score.php"

HEADERS = {
    "x-api-key": os.getenv("API_KEY"),
    "userid": os.getenv("USER_ID"),
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Content-Type": "application/x-www-form-urlencoded",
}


def get_gw(params):
    """GET request to GridWorld endpoint (location)."""
    resp = requests.get(GW_URL, params=params, headers=HEADERS)
    resp.raise_for_status()
    return resp.json()


def post_gw(data):
    """POST request to GridWorld endpoint (enter, move)."""
    resp = requests.post(GW_URL, data=data, headers=HEADERS)
    resp.raise_for_status()
    return resp.json()


def get_score(params):
    """GET request to Score endpoint (runs, score)."""
    resp = requests.get(SCORE_URL, params=params, headers=HEADERS)
    resp.raise_for_status()
    return resp.json()
