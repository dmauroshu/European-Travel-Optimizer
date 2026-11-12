"""Identify the RouteStack sandbox authentication format safely."""

from base64 import b64encode
from datetime import date, timedelta
from pathlib import Path
import json
import tomllib

import requests


PROJECT_ROOT = Path(__file__).resolve().parent
SECRETS_FILE = PROJECT_ROOT / ".streamlit" / "secrets.toml"
BASE_URL = "https://evolvemcp.routestack.ai"


def load_credentials():
    if not SECRETS_FILE.exists():
        raise FileNotFoundError(
            f"Secrets file not found: {SECRETS_FILE}"
        )

    with SECRETS_FILE.open("rb") as file:
        secrets = tomllib.load(file)

    api_key = str(secrets.get("ROUTESTACK_API_KEY", "")).strip()
    api_secret = str(
        secrets.get("ROUTESTACK_API_SECRET", "")
    ).strip()
    partner_token = str(
        secrets.get("ROUTESTACK_PARTNER_TOKEN", "")
    ).strip()

    if not api_key or not api_secret:
        raise RuntimeError(
            "ROUTESTACK_API_KEY and ROUTESTACK_API_SECRET "
            "must both be present in secrets.toml."
        )

    return api_key, api_secret, partner_token


def authentication_profiles(api_key, api_secret, partner_token):
    basic_value = b64encode(
        f"{api_key}:{api_secret}".encode("utf-8")
    ).decode("ascii")

    common = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    profiles = [
        (
            "bearer_key_plus_x_headers",
            {
                **common,
                "Authorization": f"Bearer {api_key}",
                "X-API-Key": api_key,
                "X-API-Secret": api_secret,
            },
        ),
        (
            "basic_key_and_secret",
            {
                **common,
                "Authorization": f"Basic {basic_value}",
                "X-API-Key": api_key,
            },
        ),
        (
            "bearer_secret_plus_key_header",
            {
                **common,
                "Authorization": f"Bearer {api_secret}",
                "X-API-Key": api_key,
            },
        ),
        (
            "x_api_key_and_secret_only",
            {
                **common,
                "X-API-Key": api_key,
                "X-API-Secret": api_secret,
            },
        ),
        (
            "api_key_and_secret_headers",
            {
                **common,
                "API-Key": api_key,
                "API-Secret": api_secret,
            },
        ),
    ]

    if partner_token:
        profiles.append(
            (
                "partner_token_bearer",
                {
                    **common,
                    "Authorization": f"Bearer {partner_token}",
                    "X-API-Key": api_key,
                    "X-API-Secret": api_secret,
                },
            )
        )

    return profiles


def safe_message(response, api_key, api_secret, partner_token):
    try:
        payload = response.json()
        message = (
            payload.get("message")
            or payload.get("error")
            or payload.get("detail")
            or "JSON response returned"
        )
    except (ValueError, AttributeError):
        message = response.text[:200] or "No response message"

    message = str(message)
    for sensitive_value in (api_key, api_secret, partner_token):
        if sensitive_value:
            message = message.replace(sensitive_value, "[REDACTED]")

    return message[:300]


def main():
    api_key, api_secret, partner_token = load_credentials()

    print("RouteStack sandbox authentication diagnostic")
    print("Credentials loaded: yes")
    print("API key length:", len(api_key))
    print("API secret length:", len(api_secret))
    print("Partner token present:", bool(partner_token))
    print()

    travel_date = (date.today() + timedelta(days=90)).isoformat()
    payload = {
        "from": "PIT",
        "to": "LHR",
        "date": travel_date,
        "adults": 1,
        "travelers": 1,
        "currency": "USD",
        "tripType": "one_way",
    }

    endpoints = [
        "/v1/flights/search",
        "/mcp/flight/search",
        "/mcp/flights/search",
    ]

    profiles = authentication_profiles(
        api_key,
        api_secret,
        partner_token,
    )

    for endpoint in endpoints:
        endpoint_exists = True

        for profile_name, headers in profiles:
            try:
                response = requests.post(
                    f"{BASE_URL}{endpoint}",
                    headers=headers,
                    json=payload,
                    timeout=45,
                )
            except requests.RequestException as error:
                print(
                    endpoint,
                    profile_name,
                    "NETWORK ERROR:",
                    type(error).__name__,
                )
                continue

            status = response.status_code
            message = safe_message(
                response,
                api_key,
                api_secret,
                partner_token,
            )

            print(
                f"{endpoint} | {profile_name} | "
                f"HTTP {status} | {message}"
            )

            if status in {404, 405}:
                endpoint_exists = False
                break

            if status == 200:
                print()
                print("AUTHENTICATION METHOD FOUND:", profile_name)
                print("WORKING ENDPOINT:", endpoint)
                return

            if status not in {401, 403}:
                print()
                print(
                    "AUTHENTICATION APPEARS ACCEPTED:",
                    profile_name,
                )
                print("WORKING ENDPOINT:", endpoint)
                print(
                    "The non-authentication error above indicates "
                    "that the request schema needs adjustment."
                )
                return

        if not endpoint_exists:
            continue

    print()
    print("No authentication profile succeeded.")
    print(
        "Re-copy the sandbox key and secret from RouteStack, "
        "or request RouteStack's required REST header names."
    )


if __name__ == "__main__":
    main()
