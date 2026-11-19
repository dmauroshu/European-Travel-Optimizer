from datetime import date, datetime, timezone
from base64 import urlsafe_b64encode
from hashlib import sha256
from pathlib import Path
import csv
import hmac
import json
import math
import os
import time
import uuid

import pandas as pd
import requests


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

AIRPORT_MAPPING_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "destination_airports.csv"
)

RUNTIME_FOLDER = PROJECT_ROOT / "runtime_data"
CACHE_FOLDER = RUNTIME_FOLDER / "pricing_cache"
CALL_LOG_FILE = RUNTIME_FOLDER / "pricing_requests.csv"

VALID_MODES = {"mock", "sandbox", "live"}
CURRENCY = "USD"

ROUTESTACK_BASE_URLS = {
    "sandbox": "https://evolvemcp.routestack.ai",
    "live": "https://mcp.routestack.ai",
}

ROUTESTACK_FLIGHT_PATHS = [
    "/v1/flights/search",
    "/mcp/flight/search",
    "/mcp/flights/search",
]

ROUTESTACK_HOTEL_DESTINATION_PATHS = [
    "/mcp/hotel/search-destinations",
]

ROUTESTACK_HOTEL_PATHS = [
    "/mcp/hotel/search-hotels",
]

REQUEST_TIMEOUT_SECONDS = 120
SANDBOX_REQUEST_ATTEMPTS = 2
DISCOVERED_PATHS = {}
ROUTESTACK_AUTH_TOKENS = {}


# ============================================================
# GENERAL HELPERS
# ============================================================

def utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


def ensure_runtime_folders():
    RUNTIME_FOLDER.mkdir(parents=True, exist_ok=True)
    CACHE_FOLDER.mkdir(parents=True, exist_ok=True)


def parse_date(value):
    if isinstance(value, date):
        return value

    return date.fromisoformat(str(value))


def normalize_airport_code(value):
    code = str(value).strip().upper()

    if len(code) != 3 or not code.isalpha():
        raise ValueError(
            f"Airport code must contain three letters: {code}"
        )

    return code


def stable_number(text, minimum, maximum):
    """Return a deterministic integer for repeatable mocks."""
    digest = sha256(text.encode("utf-8")).hexdigest()
    integer_value = int(digest[:12], 16)
    return minimum + integer_value % (maximum - minimum + 1)


def create_cache_key(parameters):
    serialized = json.dumps(
        parameters,
        sort_keys=True,
        default=str,
    )

    return sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def calculate_season_factor(travel_date):
    travel_date = parse_date(travel_date)

    if travel_date.month in {6, 7, 8, 12}:
        return 1.20

    if travel_date.month in {4, 5, 9, 10}:
        return 1.05

    return 0.95


def apply_budget(result, budget):
    updated_result = dict(result)

    if budget is None:
        updated_result["entered_budget"] = None
        updated_result["within_budget"] = None
        updated_result["budget_remaining"] = None
        return updated_result

    budget = float(budget)
    estimated_total = float(updated_result["estimated_total"])

    updated_result["entered_budget"] = budget
    updated_result["within_budget"] = estimated_total <= budget
    updated_result["budget_remaining"] = round(
        budget - estimated_total,
        2,
    )

    return updated_result


# ============================================================
# AIRPORT MAPPINGS
# ============================================================

def load_airport_mappings():
    if not AIRPORT_MAPPING_FILE.exists():
        raise FileNotFoundError(
            "app_data/destination_airports.csv was not found."
        )

    mappings = pd.read_csv(AIRPORT_MAPPING_FILE)

    required_columns = {
        "city_key",
        "destination_name",
        "primary_airport_code",
    }

    missing_columns = required_columns - set(mappings.columns)

    if missing_columns:
        raise ValueError(
            "Airport mappings are missing: "
            + ", ".join(sorted(missing_columns))
        )

    return mappings


def get_destination_airport(city_key, airport_mappings=None):
    if airport_mappings is None:
        airport_mappings = load_airport_mappings()

    matches = airport_mappings[
        airport_mappings["city_key"] == city_key
    ]

    if matches.empty:
        raise ValueError(
            f"No airport mapping exists for {city_key}."
        )

    row = matches.iloc[0]

    return {
        "city_key": row["city_key"],
        "destination_name": row["destination_name"],
        "primary_airport_code": normalize_airport_code(
            row["primary_airport_code"]
        ),
    }


# ============================================================
# CACHE
# ============================================================

def get_cache_path(cache_key):
    return CACHE_FOLDER / f"{cache_key}.json"


def load_cached_result(cache_key):
    # Prefer the shared Supabase cache in deployed/classroom use.
    try:
        from src.database import load_price_cache

        shared_result = load_price_cache(cache_key)
        if shared_result is not None:
            return shared_result
    except Exception:
        # Local development can continue if Supabase is unavailable.
        pass

    cache_path = get_cache_path(cache_key)

    if not cache_path.exists():
        return None

    with cache_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_cached_result(cache_key, result, parameters=None):
    ensure_runtime_folders()

    with get_cache_path(cache_key).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result, file, indent=2, default=str)

    try:
        from src.database import save_price_cache

        save_price_cache(
            cache_key=cache_key,
            request_parameters=parameters or {},
            response_data=result,
            provider="RouteStack",
            lifetime_minutes=60,
        )
    except Exception:
        # The local cache remains available during a database outage.
        pass


# ============================================================
# REQUEST LOGGING
# ============================================================

def log_pricing_request(
    search_type,
    mode,
    cache_key,
    cache_hit,
    status,
    details="",
    error_message="",
):
    ensure_runtime_folders()

    fieldnames = [
        "timestamp_utc",
        "search_type",
        "mode",
        "cache_key",
        "cache_hit",
        "status",
        "details",
        "error_message",
    ]

    row = {
        "timestamp_utc": utc_timestamp(),
        "search_type": search_type,
        "mode": mode,
        "cache_key": cache_key,
        "cache_hit": cache_hit,
        "status": status,
        "details": details,
        "error_message": error_message,
    }

    file_exists = CALL_LOG_FILE.exists()

    with CALL_LOG_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


# ============================================================
# ITINERARY VALIDATION
# ============================================================

def validate_itinerary_inputs(
    itinerary,
    travel_legs,
    traveler_profile,
):
    required_itinerary_columns = {
        "city_key",
        "destination_name",
        "hotel_check_in",
        "hotel_check_out",
        "nights",
        "primary_airport_code",
        "route_order",
    }

    required_leg_columns = {
        "leg_number",
        "leg_type",
        "from_airport",
        "to_airport",
        "departure_date",
    }

    missing_itinerary = (
        required_itinerary_columns
        - set(itinerary.columns)
    )

    missing_legs = required_leg_columns - set(travel_legs.columns)

    if missing_itinerary:
        raise ValueError(
            "Itinerary is missing: "
            + ", ".join(sorted(missing_itinerary))
        )

    if missing_legs:
        raise ValueError(
            "Travel legs are missing: "
            + ", ".join(sorted(missing_legs))
        )

    for field in [
        "departure_airport",
        "number_of_travelers",
        "total_budget",
        "cabin_preference",
    ]:
        if field not in traveler_profile:
            raise ValueError(
                f"Traveler profile is missing: {field}"
            )

    if itinerary.empty:
        raise ValueError("The itinerary contains no destinations.")

    if travel_legs.empty:
        raise ValueError("The itinerary contains no travel legs.")

    valid_cabins = {"Economy", "Business", "First"}
    cabin_preference = str(
        traveler_profile["cabin_preference"]
    ).strip()

    if cabin_preference not in valid_cabins:
        raise ValueError(
            "Cabin preference must be Economy, Business or First."
        )


def build_itinerary_cache_parameters(
    itinerary,
    travel_legs,
    traveler_profile,
    mode,
):
    ordered_itinerary = itinerary.sort_values("route_order")
    ordered_legs = travel_legs.sort_values("leg_number")

    hotel_parameters = []

    for _, row in ordered_itinerary.iterrows():
        hotel_parameters.append(
            {
                "city_key": row["city_key"],
                "check_in": row["hotel_check_in"],
                "check_out": row["hotel_check_out"],
                "nights": int(row["nights"]),
            }
        )

    leg_parameters = []

    for _, row in ordered_legs.iterrows():
        leg_parameters.append(
            {
                "leg_number": int(row["leg_number"]),
                "leg_type": row["leg_type"],
                "from_airport": row["from_airport"],
                "to_airport": row["to_airport"],
                "departure_date": row["departure_date"],
                "recommended_transport": row.get(
                    "recommended_transport",
                    "",
                ),
            }
        )

    return {
        "search_type": "coordinated_itinerary",
        "mode": mode,
        "cabin_preference": traveler_profile[
            "cabin_preference"
        ],
        "travelers": int(
            traveler_profile["number_of_travelers"]
        ),
        "origin_airport": normalize_airport_code(
            traveler_profile["departure_airport"]
        ),
        "hotels": hotel_parameters,
        "travel_legs": leg_parameters,
        "currency": CURRENCY,
    }


# ============================================================
# ITINERARY-AWARE MOCK PRICING
# ============================================================

def generate_mock_international_fare(
    first_airport,
    last_airport,
    origin_airport,
    departure_date,
    return_date,
    travelers,
):
    seed = (
        f"international-{origin_airport}-{first_airport}-"
        f"{last_airport}-{departure_date}-{return_date}"
    )

    base_per_person = stable_number(seed, 525, 1250)
    season_factor = calculate_season_factor(departure_date)
    price_per_person = round(base_per_person * season_factor, 2)

    return {
        "leg_group": "International open-jaw itinerary",
        "from_airport": origin_airport,
        "first_arrival_airport": first_airport,
        "final_departure_airport": last_airport,
        "departure_date": str(departure_date),
        "return_date": str(return_date),
        "price_per_person": price_per_person,
        "travelers": travelers,
        "total_price": round(price_per_person * travelers, 2),
    }


def generate_mock_internal_leg(row, travelers):
    transport = str(
        row.get("recommended_transport", "Flight")
    )

    seed = (
        f"internal-{row['from_airport']}-"
        f"{row['to_airport']}-{row['departure_date']}-"
        f"{transport}"
    )

    if "train" in transport.lower():
        base_per_person = stable_number(seed, 35, 150)
    else:
        base_per_person = stable_number(seed, 60, 280)

    season_factor = calculate_season_factor(
        row["departure_date"]
    )

    price_per_person = round(
        base_per_person * season_factor,
        2,
    )

    return {
        "leg_number": int(row["leg_number"]),
        "leg_type": row["leg_type"],
        "from_city": row.get("from_city", ""),
        "to_city": row.get("to_city", ""),
        "from_airport": row["from_airport"],
        "to_airport": row["to_airport"],
        "departure_date": row["departure_date"],
        "transport": transport,
        "price_per_person": price_per_person,
        "travelers": travelers,
        "total_price": round(price_per_person * travelers, 2),
    }


def accommodation_city_multiplier(city_key):
    """Apply a small destination-cost adjustment to lodging estimates."""

    city_key = str(city_key).strip().lower()

    high_cost_cities = {
        "amsterdam_netherlands",
        "copenhagen_denmark",
        "interlaken_switzerland",
        "london_united_kingdom",
        "reykjavik_iceland",
    }
    above_average_cities = {
        "dublin_ireland",
        "edinburgh_scotland",
        "paris_france",
        "santorini_greece",
        "venice_italy",
    }
    value_cities = {
        "athens_greece",
        "budapest_hungary",
        "istanbul_turkey",
        "prague_czech_republic",
    }

    if city_key in high_cost_cities:
        return 1.25
    if city_key in above_average_cities:
        return 1.12
    if city_key in value_cities:
        return 0.85
    return 1.0


def generate_mock_hotel_stay(
    row,
    travelers,
    lodging_preference="Hostel / lowest cost",
):
    nights = int(row["nights"])
    travelers = int(travelers)
    lodging_preference = str(lodging_preference)

    seed = (
        f"hotel-{row['city_key']}-"
        f"{row['hotel_check_in']}-{row['hotel_check_out']}-"
        f"{lodging_preference}"
    )

    if lodging_preference == "Hostel / lowest cost":
        # Hostels are priced per bed and traveler, not as private rooms.
        base_nightly_rate = stable_number(seed, 28, 65)
        units = travelers
        rooms = None
        pricing_unit = "bed per traveler"
        accommodation_type = "Hostel"
    elif lodging_preference == "Budget hotel":
        base_nightly_rate = stable_number(seed, 75, 145)
        units = max(1, math.ceil(travelers / 2))
        rooms = units
        pricing_unit = "room"
        accommodation_type = "Budget hotel"
    else:
        base_nightly_rate = stable_number(seed, 130, 240)
        units = max(1, math.ceil(travelers / 2))
        rooms = units
        pricing_unit = "room"
        accommodation_type = "Moderate hotel"

    season_factor = calculate_season_factor(
        row["hotel_check_in"]
    )
    city_factor = accommodation_city_multiplier(
        row["city_key"]
    )

    nightly_rate = round(
        base_nightly_rate * season_factor * city_factor,
        2,
    )

    total_price = round(
        nightly_rate * nights * units,
        2,
    )

    return {
        "city_key": row["city_key"],
        "destination_name": row["destination_name"],
        "check_in": row["hotel_check_in"],
        "check_out": row["hotel_check_out"],
        "nights": nights,
        "rooms": rooms,
        "accommodation_type": accommodation_type,
        "pricing_unit": pricing_unit,
        "nightly_rate_per_unit": nightly_rate,
        "nightly_rate_per_room": (
            nightly_rate if pricing_unit == "room" else None
        ),
        "total_price": total_price,
    }


def generate_mock_itinerary_pricing(
    itinerary,
    travel_legs,
    traveler_profile,
):
    ordered_itinerary = (
        itinerary.sort_values("route_order")
        .reset_index(drop=True)
    )

    ordered_legs = (
        travel_legs.sort_values("leg_number")
        .reset_index(drop=True)
    )

    travelers = int(
        traveler_profile["number_of_travelers"]
    )
    lodging_preference = traveler_profile.get(
        "lodging_preference",
        "Hostel / lowest cost",
    )

    origin_airport = normalize_airport_code(
        traveler_profile["departure_airport"]
    )

    first_destination = ordered_itinerary.iloc[0]
    final_destination = ordered_itinerary.iloc[-1]
    outbound_leg = ordered_legs.iloc[0]
    return_leg = ordered_legs.iloc[-1]

    international_fare = generate_mock_international_fare(
        first_airport=first_destination["primary_airport_code"],
        last_airport=final_destination["primary_airport_code"],
        origin_airport=origin_airport,
        departure_date=outbound_leg["departure_date"],
        return_date=return_leg["departure_date"],
        travelers=travelers,
    )

    internal_leg_results = []

    for _, leg in ordered_legs.iterrows():
        if leg["leg_type"] == "Between destinations":
            internal_leg_results.append(
                generate_mock_internal_leg(leg, travelers)
            )

    hotel_results = []

    for _, destination in ordered_itinerary.iterrows():
        hotel_results.append(
            generate_mock_hotel_stay(
                destination,
                travelers,
                lodging_preference,
            )
        )

    total_destination_nights = int(
        ordered_itinerary["nights"].sum()
    )

    local_transport_results = []

    for _, destination in ordered_itinerary.iterrows():
        daily_per_person = stable_number(
            f"local-{destination['city_key']}",
            12,
            35,
        )

        total_price = round(
            daily_per_person
            * int(destination["nights"])
            * travelers,
            2,
        )

        local_transport_results.append(
            {
                "destination_name": destination["destination_name"],
                "daily_price_per_person": daily_per_person,
                "days": int(destination["nights"]),
                "travelers": travelers,
                "total_price": total_price,
            }
        )

    daily_food_activity_allowance = stable_number(
        "food-activities-" + "-".join(
            ordered_itinerary["city_key"].tolist()
        ),
        65,
        115,
    )

    food_activity_total = round(
        daily_food_activity_allowance
        * total_destination_nights
        * travelers,
        2,
    )

    international_total = float(
        international_fare["total_price"]
    )

    internal_transport_total = round(
        sum(result["total_price"] for result in internal_leg_results),
        2,
    )

    hotel_total = round(
        sum(result["total_price"] for result in hotel_results),
        2,
    )

    local_transport_total = round(
        sum(result["total_price"] for result in local_transport_results),
        2,
    )

    estimated_total = round(
        international_total
        + internal_transport_total
        + hotel_total
        + local_transport_total
        + food_activity_total,
        2,
    )

    return {
        "pricing_mode": "mock",
        "is_live_price": False,
        "price_warning": (
            "Simulated itinerary estimate for testing. "
            "This is not a live fare or booking quote."
        ),
        "currency": CURRENCY,
        "travelers": travelers,
        "destination_count": len(ordered_itinerary),
        "destination_nights": total_destination_nights,
        "route": ordered_itinerary["destination_name"].tolist(),
        "international_fare": international_fare,
        "internal_legs": internal_leg_results,
        "hotel_stays": hotel_results,
        "local_transport": local_transport_results,
        "daily_food_activity_allowance_per_person": (
            daily_food_activity_allowance
        ),
        "international_flight_total": international_total,
        "internal_transport_total": internal_transport_total,
        "hotel_total": hotel_total,
        "local_transport_total": local_transport_total,
        "food_activity_total": food_activity_total,
        "estimated_total": estimated_total,
        "generated_at_utc": utc_timestamp(),
    }


# ============================================================
# ROUTESTACK REST CLIENT
# ============================================================

def get_secret_value(name, default=None):
    """Read configuration from Streamlit secrets or the environment."""

    environment_value = os.getenv(name)
    if environment_value not in (None, ""):
        return environment_value

    try:
        import streamlit as st

        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass

    return default


def authenticate_routestack(mode):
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


def build_routestack_headers(mode):
    """Build server-side RouteStack headers without logging credentials."""

    api_key = get_secret_value("ROUTESTACK_API_KEY")
    api_secret = get_secret_value("ROUTESTACK_API_SECRET")
    partner_token = get_secret_value("ROUTESTACK_PARTNER_TOKEN")
    bearer_token = authenticate_routestack(mode)

    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {bearer_token}",
        "X-API-Key": str(api_key),
    }

    if api_secret:
        headers["X-API-Secret"] = str(api_secret)

    if partner_token:
        headers["X-Partner-Token"] = str(partner_token)
        headers["Partner-Token"] = str(partner_token)

    return headers


def discover_routestack_paths(mode, resource_name):
    """Read public OpenAPI paths so minor RouteStack path changes are safe."""

    cache_key = (mode, resource_name)
    if cache_key in DISCOVERED_PATHS:
        return DISCOVERED_PATHS[cache_key]

    base_url = str(get_secret_value(
        "MCP_BASE_URL", ROUTESTACK_BASE_URLS[mode]
    )).rstrip("/")

    for schema_path in ("/openapi.json", "/docs/openapi.json"):
        try:
            response = requests.get(
                f"{base_url}{schema_path}",
                timeout=15,
            )
            if not response.ok:
                continue

            paths = response.json().get("paths", {})
            matches = [
                path
                for path, operations in paths.items()
                if resource_name in path.lower()
                and "search" in path.lower()
                and isinstance(operations, dict)
                and "post" in operations
            ]

            if matches:
                DISCOVERED_PATHS[cache_key] = matches
                return matches
        except (requests.RequestException, ValueError):
            continue

    DISCOVERED_PATHS[cache_key] = []
    return []


def post_routestack_search(
    mode,
    possible_paths,
    payload,
    resource_name,
):
    """Call one RouteStack search endpoint with safe path fallback."""

    base_url = str(get_secret_value(
        "MCP_BASE_URL", ROUTESTACK_BASE_URLS[mode]
    )).rstrip("/")
    headers = build_routestack_headers(mode)
    last_error = None
    discovered_paths = discover_routestack_paths(
        mode,
        resource_name,
    )
    paths_to_try = list(
        dict.fromkeys(discovered_paths + possible_paths)
    )

    for path in paths_to_try:
        url = f"{base_url}{path}"

        maximum_attempts = (
            SANDBOX_REQUEST_ATTEMPTS
            if mode == "sandbox"
            else 1
        )
        response = None
        last_request_error = None

        for attempt_number in range(1, maximum_attempts + 1):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
                break
            except (
                requests.exceptions.ConnectTimeout,
                requests.exceptions.ReadTimeout,
            ) as error:
                last_request_error = error

                if attempt_number == maximum_attempts:
                    raise RuntimeError(
                        "RouteStack sandbox timed out after "
                        f"{maximum_attempts} attempt(s), each allowing "
                        f"{REQUEST_TIMEOUT_SECONDS} seconds. The search "
                        "service may be temporarily slow; retry the "
                        "pricing button shortly."
                    ) from error
            except requests.RequestException as error:
                raise RuntimeError(
                    "RouteStack could not be reached. "
                    f"{type(error).__name__}: {error}"
                ) from error

        if response is None:
            raise RuntimeError(
                "RouteStack did not return a response. "
                f"Last request error: {last_request_error}"
            )

        if response.status_code in {404, 405}:
            last_error = (
                f"{path} returned HTTP {response.status_code}"
            )
            continue

        if response.status_code == 401:
            raise RuntimeError(
                "RouteStack returned HTTP 401. Verify the API key, "
                "partner token and sandbox/production mode."
            )

        if response.status_code == 403:
            raise RuntimeError(
                "RouteStack returned HTTP 403. The current key does "
                "not have access to this pricing environment."
            )

        if response.status_code == 429:
            raise RuntimeError(
                "RouteStack's request limit was reached. Try again "
                "later or use a cached result."
            )

        try:
            response_payload = response.json()
        except ValueError as error:
            raise RuntimeError(
                "RouteStack returned a non-JSON response with "
                f"HTTP {response.status_code}."
            ) from error

        if not response.ok:
            message = response_payload.get(
                "message",
                response_payload.get("error", "Unknown API error"),
            )
            raise RuntimeError(
                f"RouteStack returned HTTP {response.status_code}: "
                f"{message}"
            )

        return response_payload, path

    raise RuntimeError(
        "No compatible RouteStack search endpoint was found. "
        f"Last response: {last_error}"
    )


def find_offer_records(payload):
    """Locate offer dictionaries across common API response wrappers."""

    preferred_keys = (
        "offers",
        "results",
        "flights",
        "hotels",
        "items",
        "data",
    )

    if isinstance(payload, list):
        records = [item for item in payload if isinstance(item, dict)]
        if records:
            return records

    if not isinstance(payload, dict):
        return []

    for key in preferred_keys:
        value = payload.get(key)

        if isinstance(value, list):
            records = [item for item in value if isinstance(item, dict)]
            if records:
                return records

        if isinstance(value, dict):
            nested_records = find_offer_records(value)
            if nested_records:
                return nested_records

    for value in payload.values():
        if isinstance(value, (dict, list)):
            nested_records = find_offer_records(value)
            if nested_records:
                return nested_records

    return []


def extract_numeric_price(value):
    """Extract a positive price from scalar or nested price data."""

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if float(value) > 0 else None

    if isinstance(value, str):
        cleaned = "".join(
            character
            for character in value
            if character.isdigit() or character in {".", "-"}
        )
        try:
            number = float(cleaned)
            return number if number > 0 else None
        except ValueError:
            return None

    if isinstance(value, dict):
        for key in (
            "total",
            "totalAmount",
            "total_amount",
            "totalFare",
            "total_fare",
            "total_price",
            "totalPrice",
            "grand_total",
            "grandTotal",
            "finalPrice",
            "final_price",
            "sellingPrice",
            "selling_price",
            "offeredFare",
            "offered_fare",
            "publishedFare",
            "published_fare",
            "netFare",
            "net_fare",
            "baseFare",
            "base_fare",
            "amount",
            "value",
        ):
            if key in value:
                price = extract_numeric_price(value[key])
                if price is not None:
                    return price

    return None


def extract_offer_price(offer):
    """Read a comparable total from a RouteStack offer."""

    for key in (
        "totalAmount",
        "total_amount",
        "totalFare",
        "total_fare",
        "total_price",
        "totalPrice",
        "grand_total",
        "grandTotal",
        "finalPrice",
        "final_price",
        "sellingPrice",
        "selling_price",
        "offeredFare",
        "offered_fare",
        "publishedFare",
        "published_fare",
        "netFare",
        "net_fare",
        "ourprice",
        "ourPrice",
        "baseprice",
        "basePrice",
        "price",
        "amount",
        "rate",
    ):
        if key in offer:
            price = extract_numeric_price(offer[key])
            if price is not None:
                return price

    # RouteStack suppliers frequently nest the amount inside a
    # fare or pricing object rather than on the offer itself.
    for key in (
        "fare",
        "fares",
        "pricing",
        "priceDetails",
        "price_details",
        "payment",
        "rates",
    ):
        if key not in offer:
            continue

        value = offer[key]

        if isinstance(value, dict):
            price = extract_numeric_price(value)
            if price is not None:
                return price

        if isinstance(value, list):
            for item in value:
                price = extract_numeric_price(item)
                if price is not None:
                    return price

    return None


def walk_response_dictionaries(value):
    """Yield every dictionary in a nested RouteStack response."""

    if isinstance(value, dict):
        yield value
        for nested_value in value.values():
            yield from walk_response_dictionaries(nested_value)

    elif isinstance(value, list):
        for item in value:
            yield from walk_response_dictionaries(item)


def extract_booking_url(offer):
    for key in (
        "booking_url",
        "bookingUrl",
        "deep_link",
        "deepLink",
        "checkout_url",
        "url",
    ):
        value = offer.get(key)
        if isinstance(value, str) and value.startswith("http"):
            return value
    return None


def choose_lowest_priced_offer(payload):
    offers = find_offer_records(payload)
    priced_offers = []
    seen_offer_ids = set()

    for offer in offers:
        price = extract_offer_price(offer)
        if price is not None:
            priced_offers.append((price, offer))
            seen_offer_ids.add(id(offer))

    # The provider response can use wrappers not known in advance.
    # Search all nested dictionaries as a safe fallback, but only
    # accept dictionaries containing recognized pricing fields.
    if not priced_offers:
        for offer in walk_response_dictionaries(payload):
            if id(offer) in seen_offer_ids:
                continue

            price = extract_offer_price(offer)
            if price is not None:
                priced_offers.append((price, offer))
                seen_offer_ids.add(id(offer))

    if not priced_offers:
        diagnostic = json.dumps(
            payload,
            default=str,
            ensure_ascii=True,
        )[:1800]
        raise RuntimeError(
            "RouteStack returned no offers with a readable price. "
            "Response sample: " + diagnostic
        )

    price, offer = min(priced_offers, key=lambda item: item[0])

    return {
        "price": round(float(price), 2),
        "booking_url": extract_booking_url(offer),
        "provider": offer.get(
            "provider",
            offer.get("airline", offer.get("name", "RouteStack")),
        ),
        "offer_count": len(priced_offers),
    }


def choose_lowest_priced_flight(payload):
    """Select a real priced itinerary, never envelope metadata."""

    if (
        payload.get("success") is False
        and str(payload.get("code")) == "1051"
    ):
        raise LookupError(
            payload.get(
                "message",
                "Flights not found for the given search condition.",
            )
        )

    itineraries = payload.get("result")

    if not isinstance(itineraries, list):
        itineraries = []

    priced_itineraries = []

    for itinerary in itineraries:
        if not isinstance(itinerary, dict):
            continue

        selected_price = None
        selected_field = None

        # RouteStack documents these fields on each item in
        # result[]. Currency rates live at the response envelope
        # and must never be interpreted as ticket prices.
        for field in (
            "ourprice",
            "showOurprice",
            "totalFare",
            "baseFare",
        ):
            if field not in itinerary:
                continue

            candidate = extract_numeric_price(itinerary[field])

            if candidate is not None and candidate >= 10:
                selected_price = candidate
                selected_field = field
                break

        if selected_price is not None:
            priced_itineraries.append(
                (selected_price, selected_field, itinerary)
            )

    if not priced_itineraries:
        diagnostic = json.dumps(
            payload,
            default=str,
            ensure_ascii=True,
        )[:1800]
        raise RuntimeError(
            "RouteStack returned flight results but none contained "
            "a valid itinerary fare in ourprice, showOurprice, "
            "totalFare or baseFare. Response sample: " + diagnostic
        )

    price, price_field, itinerary = min(
        priced_itineraries,
        key=lambda item: item[0],
    )

    segments = itinerary.get("flights")
    if not isinstance(segments, list):
        segments = []

    first_segment = next(
        (
            segment
            for segment in segments
            if isinstance(segment, dict)
        ),
        {},
    )

    provider = (
        first_segment.get("airline")
        or itinerary.get("providerName")
        or "RouteStack"
    )

    return {
        "price": round(float(price), 2),
        "price_field": price_field,
        "booking_url": extract_booking_url(itinerary),
        "provider": provider,
        "offer_count": len(priced_itineraries),
        "fare_source_code": itinerary.get("fareSourceCode"),
    }


def generate_sandbox_flight_fallback(leg, travelers):
    """Create a clearly labeled estimate when sandbox inventory is absent."""

    leg_type = str(leg["leg_type"])
    seed = (
        f"sandbox-fallback-{leg['from_airport']}-"
        f"{leg['to_airport']}-{leg['departure_date']}"
    )

    if leg_type in {
        "International outbound",
        "International return",
    }:
        base_per_person = stable_number(seed, 300, 800)
    else:
        base_per_person = stable_number(seed, 60, 280)

    price_per_person = round(
        base_per_person
        * calculate_season_factor(leg["departure_date"]),
        2,
    )

    return {
        "leg_number": int(leg["leg_number"]),
        "leg_type": leg_type,
        "from_city": leg.get("from_city", ""),
        "to_city": leg.get("to_city", ""),
        "from_airport": normalize_airport_code(
            leg["from_airport"]
        ),
        "to_airport": normalize_airport_code(leg["to_airport"]),
        "departure_date": str(leg["departure_date"]),
        "travelers": int(travelers),
        "price_per_person": price_per_person,
        "total_price": round(
            price_per_person * int(travelers),
            2,
        ),
        "provider": "Estimated fallback",
        "price_field": "sandbox_estimate",
        "fare_source_code": None,
        "booking_url": None,
        "offer_count": 0,
        "endpoint": None,
        "pricing_source": "estimated_fallback",
        "is_estimated": True,
        "estimate_reason": (
            "RouteStack sandbox returned code 1051: no cached "
            "inventory for this route and date."
        ),
    }


def generate_sandbox_hotel_fallback(
    destination,
    travelers,
    error,
    lodging_preference="Hostel / lowest cost",
):
    """Return a labeled hotel estimate when sandbox inventory times out."""

    estimate = generate_mock_hotel_stay(
        destination,
        travelers,
        lodging_preference,
    )

    return {
        "city_key": destination["city_key"],
        "destination_name": destination["destination_name"],
        "check_in": str(destination["hotel_check_in"]),
        "check_out": str(destination["hotel_check_out"]),
        "nights": int(destination["nights"]),
        "rooms": (
            int(estimate["rooms"])
            if estimate["rooms"] is not None
            else None
        ),
        "accommodation_type": estimate["accommodation_type"],
        "pricing_unit": estimate["pricing_unit"],
        "nightly_rate_per_unit": estimate[
            "nightly_rate_per_unit"
        ],
        "resolved_destination": destination["destination_name"],
        "destination_endpoint": None,
        "nightly_rate_per_room": estimate["nightly_rate_per_room"],
        "total_price": estimate["total_price"],
        "provider": (
            f"Estimated {estimate['accommodation_type'].lower()} fallback"
        ),
        "booking_url": None,
        "offer_count": 0,
        "endpoint": None,
        "pricing_source": "estimated_fallback",
        "is_estimated": True,
        "estimate_reason": str(error),
    }


def search_routestack_flight(
    leg,
    travelers,
    cabin_preference,
    mode,
):
    payload = {
        "from": normalize_airport_code(leg["from_airport"]),
        "to": normalize_airport_code(leg["to_airport"]),
        "date": str(leg["departure_date"]),
        "adults": int(travelers),
        "travelers": int(travelers),
        "currency": CURRENCY,
        # RouteStack's flight_search contract names this
        # required traveler-selected field ``cabin``.
        "cabin": str(cabin_preference),
        "type": "OneWay",
        "tripType": "one_way",
    }

    response_payload, endpoint = post_routestack_search(
        mode,
        ROUTESTACK_FLIGHT_PATHS,
        payload,
        resource_name="flight",
    )

    selected = choose_lowest_priced_flight(response_payload)

    return {
        "leg_number": int(leg["leg_number"]),
        "leg_type": leg["leg_type"],
        "from_city": leg.get("from_city", ""),
        "to_city": leg.get("to_city", ""),
        "from_airport": payload["from"],
        "to_airport": payload["to"],
        "departure_date": payload["date"],
        "cabin_preference": payload["cabin"],
        "trip_type": payload["type"],
        "travelers": int(travelers),
        "total_price": selected["price"],
        "provider": selected["provider"],
        "price_field": selected["price_field"],
        "fare_source_code": selected["fare_source_code"],
        "booking_url": selected["booking_url"],
        "offer_count": selected["offer_count"],
        "endpoint": endpoint,
        "pricing_source": "routestack",
        "is_estimated": False,
    }


def resolve_routestack_hotel_destination(destination, mode):
    """Resolve a city name to RouteStack's hotel destination fields."""

    response_payload, endpoint = post_routestack_search(
        mode,
        ROUTESTACK_HOTEL_DESTINATION_PATHS,
        {
            "query": destination["destination_name"],
            "type": "DESTINATION",
        },
        resource_name="hotel/search-destinations",
    )

    destination_results = response_payload.get("result")

    if not isinstance(destination_results, list):
        destination_results = []

    valid_results = []

    for item in destination_results:
        if not isinstance(item, dict):
            continue

        coordinates = item.get("coordinates")
        if not isinstance(coordinates, dict):
            continue

        if (
            not item.get("id")
            or coordinates.get("lat") is None
            or coordinates.get("long") is None
        ):
            continue

        valid_results.append(item)

    if not valid_results:
        diagnostic = json.dumps(
            response_payload,
            default=str,
            ensure_ascii=True,
        )[:1200]
        raise RuntimeError(
            "RouteStack could not resolve a hotel destination for "
            f"{destination['destination_name']}. Response sample: "
            + diagnostic
        )

    city_name = str(destination["destination_name"]).split(",")[0]
    city_name = city_name.strip().lower()

    selected = next(
        (
            item
            for item in valid_results
            if city_name
            and city_name in str(
                item.get("fullName", item.get("city", ""))
            ).lower()
        ),
        valid_results[0],
    )

    coordinates = selected["coordinates"]

    return {
        "destination_id": str(selected["id"]),
        "destination_type": str(
            selected.get("type", "DESTINATION")
        ),
        "latitude": float(coordinates["lat"]),
        "longitude": float(coordinates["long"]),
        "resolved_name": selected.get(
            "fullName",
            destination["destination_name"],
        ),
        "endpoint": endpoint,
    }


def build_room_occupancies(travelers):
    """Distribute adult travelers across rooms, two per room when possible."""

    travelers = int(travelers)
    room_count = max(1, math.ceil(travelers / 2))
    base_adults, extra_adults = divmod(travelers, room_count)

    occupancies = []

    for room_index in range(room_count):
        occupancies.append(
            {
                "adults": base_adults
                + (1 if room_index < extra_adults else 0),
                "children": 0,
                "childAges": [],
            }
        )

    return occupancies


def search_routestack_hotel(destination, travelers, mode):
    resolved_destination = resolve_routestack_hotel_destination(
        destination,
        mode,
    )
    room_occupancies = build_room_occupancies(travelers)
    room_count = len(room_occupancies)

    payload = {
        "destinationId": resolved_destination["destination_id"],
        "destinationType": resolved_destination["destination_type"],
        "lat": resolved_destination["latitude"],
        "long": resolved_destination["longitude"],
        "checkIn": str(destination["hotel_check_in"]),
        "checkOut": str(destination["hotel_check_out"]),
        "roomCount": room_count,
        "rooms": room_occupancies,
        "currency": CURRENCY,
        "page": 1,
        "limit": 20,
    }

    response_payload, endpoint = post_routestack_search(
        mode,
        ROUTESTACK_HOTEL_PATHS,
        payload,
        resource_name="hotel/search-hotels",
    )

    selected = choose_lowest_priced_offer(response_payload)

    return {
        "city_key": destination["city_key"],
        "destination_name": destination["destination_name"],
        "check_in": payload["checkIn"],
        "check_out": payload["checkOut"],
        "nights": int(destination["nights"]),
        "rooms": room_count,
        "resolved_destination": resolved_destination["resolved_name"],
        "destination_endpoint": resolved_destination["endpoint"],
        "total_price": selected["price"],
        "provider": selected["provider"],
        "booking_url": selected["booking_url"],
        "offer_count": selected["offer_count"],
        "endpoint": endpoint,
    }


def generate_routestack_itinerary_pricing(
    itinerary,
    travel_legs,
    traveler_profile,
    mode,
):
    """Price every flight leg and exact hotel stay through RouteStack."""

    travelers = int(traveler_profile["number_of_travelers"])
    cabin_preference = str(
        traveler_profile["cabin_preference"]
    )
    lodging_preference = traveler_profile.get(
        "lodging_preference",
        "Hostel / lowest cost",
    )
    ordered_itinerary = itinerary.sort_values("route_order")
    ordered_legs = travel_legs.sort_values("leg_number")

    # Build the deterministic estimate once so individual RouteStack
    # failures can fall back without cancelling the whole itinerary.
    mock_baseline = generate_mock_itinerary_pricing(
        itinerary,
        travel_legs,
        traveler_profile,
    )

    flight_results = []

    for _, leg in ordered_legs.iterrows():
        try:
            print(
                "ROUTESTACK FLIGHT ATTEMPT | "
                f"mode={mode} | "
                f"leg={int(leg['leg_number'])} | "
                f"route={leg['from_airport']}-"
                f"{leg['to_airport']} | "
                f"date={leg['departure_date']}",
                flush=True,
            )
            flight_result = search_routestack_flight(
                leg,
                travelers,
                cabin_preference,
                mode,
            )

            print(
                "ROUTESTACK FLIGHT SUCCESS | "
                f"leg={int(leg['leg_number'])} | "
                f"provider={flight_result.get('provider', 'unknown')} | "
                f"offers={flight_result.get('offer_count', 0)} | "
                f"price={flight_result.get('total_price', 'unknown')}",
                flush=True,
            )
        except (LookupError, RuntimeError) as error:
            print(
                "ROUTESTACK FLIGHT FALLBACK | "
                f"leg={int(leg['leg_number'])} | "
                f"route={leg['from_airport']}-"
                f"{leg['to_airport']} | "
                f"reason={type(error).__name__}: {error}",
                flush=True,
            )

            if mode != "sandbox":
                raise RuntimeError(str(error)) from error

            flight_result = generate_sandbox_flight_fallback(
                leg,
                travelers,
            )

        flight_results.append(flight_result)

    hotel_results = []

    for _, destination in ordered_itinerary.iterrows():
        try:
            print(
                "ROUTESTACK HOTEL ATTEMPT | "
                f"mode={mode} | "
                f"destination={destination['destination_name']} | "
                f"check_in={destination['hotel_check_in']} | "
                f"check_out={destination['hotel_check_out']}",
                flush=True,
            )

            hotel_result = search_routestack_hotel(
                destination,
                travelers,
                mode,
            )
            hotel_result["pricing_source"] = "routestack"
            hotel_result["is_estimated"] = False

            print(
                "ROUTESTACK HOTEL SUCCESS | "
                f"destination={destination['destination_name']} | "
                f"provider={hotel_result.get('provider', 'unknown')} | "
                f"offers={hotel_result.get('offer_count', 0)} | "
                f"price={hotel_result.get('total_price', 'unknown')}",
                flush=True,
            )
        except RuntimeError as error:
            print(
                "ROUTESTACK HOTEL FALLBACK | "
                f"destination={destination['destination_name']} | "
                f"reason={type(error).__name__}: {error}",
                flush=True,
            )

            if mode != "sandbox":
                raise

            hotel_result = generate_sandbox_hotel_fallback(
                destination,
                travelers,
                error,
                lodging_preference,
            )

        hotel_results.append(hotel_result)

    international_total = round(
        sum(
            result["total_price"]
            for result in flight_results
            if result["leg_type"]
            in {"International outbound", "International return"}
        ),
        2,
    )

    internal_transport_total = round(
        sum(
            result["total_price"]
            for result in flight_results
            if result["leg_type"] == "Between destinations"
        ),
        2,
    )

    hotel_total = round(
        sum(result["total_price"] for result in hotel_results),
        2,
    )

    local_transport_total = float(
        mock_baseline["local_transport_total"]
    )
    food_activity_total = float(
        mock_baseline["food_activity_total"]
    )

    estimated_total = round(
        international_total
        + internal_transport_total
        + hotel_total
        + local_transport_total
        + food_activity_total,
        2,
    )

    estimated_flight_legs = sum(
        bool(result.get("is_estimated", False))
        for result in flight_results
    )

    estimated_hotel_stays = sum(
        bool(result.get("is_estimated", False))
        for result in hotel_results
    )

    if estimated_flight_legs or estimated_hotel_stays:
        price_warning = (
            "RouteStack sandbox inventory was used where available. "
            f"{estimated_flight_legs} flight leg(s) and "
            f"{estimated_hotel_stays} hotel stay(s) could not be "
            "retrieved and are clearly labeled estimates. "
            "Production inventory may return live fares. Local "
            "transportation and food/activity allowances are also "
            "estimated."
        )
    else:
        price_warning = (
            "RouteStack flight and hotel inventory with estimated "
            "local transportation and food/activity allowances. "
            "Prices may change until booking."
        )

    return {
        "pricing_mode": mode,
        "is_live_price": mode == "live",
        "price_warning": price_warning,
        "currency": CURRENCY,
        "travelers": travelers,
        "cabin_preference": cabin_preference,
        "destination_count": len(ordered_itinerary),
        "destination_nights": int(ordered_itinerary["nights"].sum()),
        "route": ordered_itinerary["destination_name"].tolist(),
        "flight_legs": flight_results,
        "estimated_flight_legs": estimated_flight_legs,
        "hotel_stays": hotel_results,
        "estimated_hotel_stays": estimated_hotel_stays,
        "local_transport": mock_baseline["local_transport"],
        "international_flight_total": international_total,
        "internal_transport_total": internal_transport_total,
        "hotel_total": hotel_total,
        "local_transport_total": local_transport_total,
        "food_activity_total": food_activity_total,
        "estimated_total": estimated_total,
        "generated_at_utc": utc_timestamp(),
    }


# ============================================================
# SANDBOX AND LIVE SAFETY GATES
# ============================================================

def generate_sandbox_itinerary_pricing(
    itinerary,
    travel_legs,
    traveler_profile,
):
    return generate_routestack_itinerary_pricing(
        itinerary,
        travel_legs,
        traveler_profile,
        mode="sandbox",
    )


def generate_live_itinerary_pricing(
    itinerary,
    travel_legs,
    traveler_profile,
):
    allow_live = str(
        get_secret_value("ALLOW_LIVE_PRICING", "false")
    ).lower()

    if allow_live != "true":
        raise RuntimeError(
            "Live pricing is blocked. Set "
            "ALLOW_LIVE_PRICING=true only after sandbox validation."
        )

    return generate_routestack_itinerary_pricing(
        itinerary,
        travel_legs,
        traveler_profile,
        mode="live",
    )


# ============================================================
# MAIN ITINERARY PRICING FUNCTION
# ============================================================

def price_itinerary(
    itinerary,
    travel_legs,
    traveler_profile,
    mode="mock",
    force_refresh=False,
):
    ensure_runtime_folders()
    mode = str(mode).strip().lower()

    if mode not in VALID_MODES:
        raise ValueError(
            "Pricing mode must be mock, sandbox or live."
        )

    validate_itinerary_inputs(
        itinerary,
        travel_legs,
        traveler_profile,
    )

    parameters = build_itinerary_cache_parameters(
        itinerary,
        travel_legs,
        traveler_profile,
        mode,
    )

    cache_key = create_cache_key(parameters)
    budget = traveler_profile.get("total_budget")

    if not force_refresh:
        cached_result = load_cached_result(cache_key)

        if cached_result is not None:
            cached_result = apply_budget(cached_result, budget)
            cached_result["cache_hit"] = True

            log_pricing_request(
                search_type="coordinated_itinerary",
                mode=mode,
                cache_key=cache_key,
                cache_hit=True,
                status="success",
                details=json.dumps(parameters, default=str),
            )

            return cached_result

    try:
        if mode == "mock":
            result = generate_mock_itinerary_pricing(
                itinerary,
                travel_legs,
                traveler_profile,
            )
        elif mode == "sandbox":
            result = generate_sandbox_itinerary_pricing(
                itinerary,
                travel_legs,
                traveler_profile,
            )
        else:
            result = generate_live_itinerary_pricing(
                itinerary,
                travel_legs,
                traveler_profile,
            )

        result["cache_key"] = cache_key
        result["cache_hit"] = False

        # Cache the quote independently from the current budget.
        result_without_budget = dict(result)
        result_without_budget.pop("entered_budget", None)
        result_without_budget.pop("within_budget", None)
        result_without_budget.pop("budget_remaining", None)

        save_cached_result(
            cache_key,
            result_without_budget,
            parameters=parameters,
        )

        result = apply_budget(result, budget)

        log_pricing_request(
            search_type="coordinated_itinerary",
            mode=mode,
            cache_key=cache_key,
            cache_hit=False,
            status="success",
            details=json.dumps(parameters, default=str),
        )

        return result

    except Exception as error:
        log_pricing_request(
            search_type="coordinated_itinerary",
            mode=mode,
            cache_key=cache_key,
            cache_hit=False,
            status="error",
            details=json.dumps(parameters, default=str),
            error_message=str(error),
        )

        raise


# ============================================================
# BACKWARD-COMPATIBLE STANDALONE PRICING
# ============================================================

def search_destination_price(
    origin_airport,
    city_key,
    departure_date,
    return_date,
    travelers,
    budget=None,
    mode="mock",
    force_refresh=False,
):
    """
    Preserve the earlier standalone comparison while the app
    transitions to coordinated itinerary pricing.
    """
    if mode != "mock":
        raise NotImplementedError(
            "Standalone sandbox/live pricing is not connected."
        )

    destination = get_destination_airport(city_key)
    departure_date = parse_date(departure_date)
    return_date = parse_date(return_date)
    travelers = int(travelers)
    nights = (return_date - departure_date).days

    if nights < 1:
        raise ValueError("Return date must follow departure date.")

    rooms = max(1, math.ceil(travelers / 2))
    season = calculate_season_factor(departure_date)

    flight_per_person = round(
        stable_number(
            f"standalone-flight-{origin_airport}-{city_key}-"
            f"{departure_date}-{return_date}",
            420,
            1050,
        )
        * season,
        2,
    )

    hotel_nightly = round(
        stable_number(
            f"standalone-hotel-{city_key}-{departure_date}",
            90,
            285,
        )
        * season,
        2,
    )

    total_flight = round(flight_per_person * travelers, 2)
    total_hotel = round(hotel_nightly * nights * rooms, 2)
    local_transport = round(25 * travelers * nights, 2)
    estimated_total = round(
        total_flight + total_hotel + local_transport,
        2,
    )

    result = {
        "pricing_mode": "mock",
        "is_live_price": False,
        "destination_name": destination["destination_name"],
        "city_key": city_key,
        "origin_airport": normalize_airport_code(origin_airport),
        "destination_airport": destination[
            "primary_airport_code"
        ],
        "departure_date": departure_date.isoformat(),
        "return_date": return_date.isoformat(),
        "trip_nights": nights,
        "travelers": travelers,
        "flight_price_per_person": flight_per_person,
        "total_flight_price": total_flight,
        "hotel_price_per_room_night": hotel_nightly,
        "total_hotel_price": total_hotel,
        "estimated_local_transport": local_transport,
        "estimated_total": estimated_total,
        "cache_hit": False,
    }

    return apply_budget(result, budget)


def price_recommended_destinations(
    recommendations,
    traveler_profile,
    number_of_destinations=3,
    mode="mock",
):
    results = []

    for _, destination in recommendations.head(
        number_of_destinations
    ).iterrows():
        result = search_destination_price(
            origin_airport=traveler_profile["departure_airport"],
            city_key=destination["city_key"],
            departure_date=traveler_profile["start_date"],
            return_date=traveler_profile["end_date"],
            travelers=traveler_profile["number_of_travelers"],
            budget=traveler_profile["total_budget"],
            mode=mode,
        )

        result["recommendation_rank"] = destination[
            "recommendation_rank"
        ]
        result["match_percentage"] = destination[
            "match_percentage"
        ]
        results.append(result)

    return pd.DataFrame(results)


if __name__ == "__main__":
    print(
        "Pricing module loaded. Test coordinated itinerary "
        "pricing through the Streamlit app after integration."
    )
