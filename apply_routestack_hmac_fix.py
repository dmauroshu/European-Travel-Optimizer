"""Patch src/pricing.py to use RouteStack HMAC partner-token exchange."""

from pathlib import Path
import shutil


PROJECT_ROOT = Path(__file__).resolve().parent
TARGET = PROJECT_ROOT / "src" / "pricing.py"
BACKUP = PROJECT_ROOT / "src" / "pricing.py.before_hmac_fix"


NEW_FUNCTION = '''def authenticate_routestack(mode):
    """Create an HMAC and exchange it for a temporary partner token."""

    api_key = get_secret_value("ROUTESTACK_API_KEY")
    api_secret = get_secret_value("ROUTESTACK_API_SECRET")
    configured_token = get_secret_value(
        "ROUTESTACK_PARTNER_TOKEN"
    )

    if not api_key:
        raise RuntimeError(
            "ROUTESTACK_API_KEY is missing from Streamlit secrets."
        )

    if not api_secret:
        raise RuntimeError(
            "ROUTESTACK_API_SECRET is missing from Streamlit secrets."
        )

    if configured_token:
        return str(configured_token)

    if mode in ROUTESTACK_AUTH_TOKENS:
        return ROUTESTACK_AUTH_TOKENS[mode]

    base_url = str(
        get_secret_value(
            "MCP_BASE_URL",
            ROUTESTACK_BASE_URLS[mode],
        )
    ).rstrip("/")

    timestamp = int(time.time())
    nonce = str(uuid.uuid4())
    signing_payload = f"{api_key}:{timestamp}:{nonce}"

    signature_bytes = hmac.new(
        str(api_secret).encode("utf-8"),
        signing_payload.encode("utf-8"),
        sha256,
    ).digest()

    signature = (
        urlsafe_b64encode(signature_bytes)
        .decode("ascii")
        .rstrip("=")
    )

    request_body = {
        "apiKey": str(api_key),
        "hmac": signature,
        "timestamp": timestamp,
        "nonce": nonce,
    }

    try:
        response = requests.post(
            f"{base_url}/mcp/auth/partner-token",
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            json=request_body,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as error:
        raise RuntimeError(
            "RouteStack partner-token exchange could not be "
            f"reached: {type(error).__name__}: {error}"
        ) from error

    try:
        response_payload = response.json()
    except ValueError:
        response_payload = {}

    if not response.ok:
        message = (
            response_payload.get("message")
            or response_payload.get("error")
            or response_payload.get("detail")
            or f"HTTP {response.status_code}"
        )
        raise RuntimeError(
            "RouteStack partner-token exchange failed: "
            f"{message}"
        )

    token = response_payload.get("token")

    if not token:
        raise RuntimeError(
            "RouteStack accepted the signed request but did not "
            "return a partner token."
        )

    ROUTESTACK_AUTH_TOKENS[mode] = str(token)
    return str(token)


'''


def add_import(source, anchor, new_line):
    if new_line.strip() in source:
        return source
    if anchor not in source:
        raise RuntimeError(f"Could not find import anchor: {anchor}")
    return source.replace(anchor, anchor + new_line, 1)


def main():
    if not TARGET.exists():
        raise FileNotFoundError(
            "Run this file from the European-Travel-Optimizer folder. "
            "src/pricing.py was not found."
        )

    source = TARGET.read_text(encoding="utf-8")

    start_marker = "def authenticate_routestack(mode):"
    end_marker = "def build_routestack_headers(mode):"

    if start_marker not in source or end_marker not in source:
        raise RuntimeError(
            "The expected authentication functions were not found. "
            "Make sure the latest RouteStack pricing.py is installed."
        )

    shutil.copy2(TARGET, BACKUP)

    source = add_import(
        source,
        "from datetime import date, datetime, timezone\n",
        "from base64 import urlsafe_b64encode\n",
    )
    source = add_import(
        source,
        "from base64 import urlsafe_b64encode\n",
        "from hashlib import sha256\n",
    )
    source = add_import(source, "import csv\n", "import hmac\n")
    source = add_import(source, "import os\n", "import time\nimport uuid\n")

    start = source.index(start_marker)
    end = source.index(end_marker, start)
    source = source[:start] + NEW_FUNCTION + source[end:]

    # Honor the exact MCP_BASE_URL supplied by RouteStack for token
    # exchange, OpenAPI discovery, and flight/hotel searches.
    source = source.replace(
        "base_url = ROUTESTACK_BASE_URLS[mode]",
        "base_url = str(get_secret_value(\n"
        "        \"MCP_BASE_URL\", ROUTESTACK_BASE_URLS[mode]\n"
        "    )).rstrip(\"/\")",
    )

    compile(source, str(TARGET), "exec")
    TARGET.write_text(source, encoding="utf-8")

    print("RouteStack HMAC authentication patch completed.")
    print("Updated:", TARGET)
    print("Backup:", BACKUP)


if __name__ == "__main__":
    main()
