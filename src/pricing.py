from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import os

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

AIRPORT_MAPPING_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "destination_airports.csv"
)

RUNTIME_FOLDER = (
    PROJECT_ROOT
    / "runtime_data"
)

CACHE_FOLDER = (
    RUNTIME_FOLDER
    / "pricing_cache"
)

CALL_LOG_FILE = (
    RUNTIME_FOLDER
    / "pricing_requests.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

VALID_MODES = {
    "mock",
    "live",
}

CURRENCY = "USD"


# ============================================================
# GENERAL HELPERS
# ============================================================

def ensure_runtime_folders():
    RUNTIME_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    CACHE_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )


def parse_date(value):
    if isinstance(value, date):
        return value

    return date.fromisoformat(
        str(value)
    )


def normalize_airport_code(value):
    code = str(value).strip().upper()

    if len(code) != 3:
        raise ValueError(
            f"Airport code must contain three "
            f"characters: {code}"
        )

    return code


def stable_number(text, minimum, maximum):
    """
    Produce a deterministic integer from text.

    The same search parameters always return the same
    mock price, making demonstrations reproducible.
    """
    digest = sha256(
        text.encode("utf-8")
    ).hexdigest()

    integer_value = int(
        digest[:12],
        16,
    )

    range_size = (
        maximum - minimum + 1
    )

    return (
        minimum
        + integer_value % range_size
    )


def create_cache_key(parameters):
    serialized_parameters = json.dumps(
        parameters,
        sort_keys=True,
        default=str,
    )

    return sha256(
        serialized_parameters.encode(
            "utf-8"
        )
    ).hexdigest()


# ============================================================
# AIRPORT MAPPING
# ============================================================

def load_airport_mappings():
    if not AIRPORT_MAPPING_FILE.exists():
        raise FileNotFoundError(
            "destination_airports.csv was not found. "
            "Create it in app_data before using pricing."
        )

    mappings = pd.read_csv(
        AIRPORT_MAPPING_FILE
    )

    required_columns = {
        "city_key",
        "destination_name",
        "primary_airport_code",
    }

    missing_columns = (
        required_columns
        - set(mappings.columns)
    )

    if missing_columns:
        raise ValueError(
            "The airport mapping file is missing: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    mappings[
        "primary_airport_code"
    ] = (
        mappings[
            "primary_airport_code"
        ]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    return mappings


def get_destination_airport(
    city_key,
    airport_mappings=None,
):
    if airport_mappings is None:
        airport_mappings = (
            load_airport_mappings()
        )

    matching_rows = airport_mappings[
        airport_mappings["city_key"]
        == city_key
    ]

    if matching_rows.empty:
        raise ValueError(
            f"No airport mapping exists for "
            f"destination: {city_key}"
        )

    destination = matching_rows.iloc[0]

    return {
        "city_key":
            destination["city_key"],
        "destination_name":
            destination[
                "destination_name"
            ],
        "primary_airport_code":
            normalize_airport_code(
                destination[
                    "primary_airport_code"
                ]
            ),
        "alternate_airport_codes":
            (
                ""
                if pd.isna(
                    destination.get(
                        "alternate_airport_codes",
                        "",
                    )
                )
                else str(
                    destination.get(
                        "alternate_airport_codes",
                        "",
                    )
                )
            ),
    }


# ============================================================
# CACHE
# ============================================================

def get_cache_path(cache_key):
    return (
        CACHE_FOLDER
        / f"{cache_key}.json"
    )


def load_cached_result(cache_key):
    cache_path = get_cache_path(
        cache_key
    )

    if not cache_path.exists():
        return None

    with cache_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def save_cached_result(
    cache_key,
    result,
):
    cache_path = get_cache_path(
        cache_key
    )

    with cache_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=2,
            default=str,
        )


# ============================================================
# REQUEST LOGGING
# ============================================================

def log_pricing_request(
    parameters,
    cache_key,
    cache_hit,
    status,
    error_message="",
):
    ensure_runtime_folders()

    fieldnames = [
        "timestamp_utc",
        "mode",
        "origin_airport",
        "destination_airport",
        "city_key",
        "departure_date",
        "return_date",
        "travelers",
        "cache_key",
        "cache_hit",
        "status",
        "error_message",
    ]

    row = {
        "timestamp_utc":
            datetime.utcnow().isoformat(),
        "mode":
            parameters["mode"],
        "origin_airport":
            parameters["origin_airport"],
        "destination_airport":
            parameters[
                "destination_airport"
            ],
        "city_key":
            parameters["city_key"],
        "departure_date":
            parameters["departure_date"],
        "return_date":
            parameters["return_date"],
        "travelers":
            parameters["travelers"],
        "cache_key":
            cache_key,
        "cache_hit":
            cache_hit,
        "status":
            status,
        "error_message":
            error_message,
    }

    file_exists = CALL_LOG_FILE.exists()

    with CALL_LOG_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


# ============================================================
# MOCK PRICE GENERATOR
# ============================================================

def calculate_season_factor(
    departure_date,
):
    month = departure_date.month

    # Higher-demand summer and holiday travel.
    if month in {
        6,
        7,
        8,
        12,
    }:
        return 1.20

    # Shoulder season.
    if month in {
        4,
        5,
        9,
        10,
    }:
        return 1.05

    return 0.95


def generate_mock_pricing(
    parameters,
    destination_information,
    budget=None,
):
    """
    Create realistic-looking but explicitly simulated
    prices. These values must never be presented as live
    fares or booking quotes.
    """
    departure_date = parse_date(
        parameters["departure_date"]
    )

    return_date = parse_date(
        parameters["return_date"]
    )

    trip_nights = (
        return_date - departure_date
    ).days

    travelers = int(
        parameters["travelers"]
    )

    rooms = max(
        1,
        math.ceil(
            travelers / 2
        ),
    )

    season_factor = (
        calculate_season_factor(
            departure_date
        )
    )

    flight_seed = (
        f"{parameters['origin_airport']}-"
        f"{parameters['destination_airport']}-"
        f"{parameters['departure_date']}-"
        f"{parameters['return_date']}"
    )

    hotel_seed = (
        f"{parameters['city_key']}-"
        f"{parameters['departure_date']}-hotel"
    )

    base_flight_per_person = stable_number(
        flight_seed,
        minimum=420,
        maximum=1050,
    )

    base_hotel_per_room_night = stable_number(
        hotel_seed,
        minimum=90,
        maximum=285,
    )

    flight_per_person = round(
        base_flight_per_person
        * season_factor,
        2,
    )

    hotel_per_room_night = round(
        base_hotel_per_room_night
        * season_factor,
        2,
    )

    total_flights = round(
        flight_per_person
        * travelers,
        2,
    )

    total_hotels = round(
        hotel_per_room_night
        * trip_nights
        * rooms,
        2,
    )

    estimated_local_transport = round(
        stable_number(
            parameters["city_key"],
            minimum=18,
            maximum=45,
        )
        * travelers
        * max(trip_nights, 1),
        2,
    )

    estimated_total = round(
        total_flights
        + total_hotels
        + estimated_local_transport,
        2,
    )

    budget_value = (
        float(budget)
        if budget is not None
        else None
    )

    if budget_value is None:
        within_budget = None
        budget_remaining = None
    else:
        within_budget = (
            estimated_total
            <= budget_value
        )

        budget_remaining = round(
            budget_value
            - estimated_total,
            2,
        )

    return {
        "pricing_mode":
            "mock",
        "is_live_price":
            False,
        "price_warning":
            (
                "Simulated price for interface testing. "
                "This is not a live fare or booking quote."
            ),
        "city_key":
            parameters["city_key"],
        "destination_name":
            destination_information[
                "destination_name"
            ],
        "origin_airport":
            parameters["origin_airport"],
        "destination_airport":
            parameters[
                "destination_airport"
            ],
        "departure_date":
            parameters["departure_date"],
        "return_date":
            parameters["return_date"],
        "trip_nights":
            trip_nights,
        "travelers":
            travelers,
        "rooms":
            rooms,
        "currency":
            CURRENCY,
        "flight_price_per_person":
            flight_per_person,
        "total_flight_price":
            total_flights,
        "hotel_price_per_room_night":
            hotel_per_room_night,
        "total_hotel_price":
            total_hotels,
        "estimated_local_transport":
            estimated_local_transport,
        "estimated_total":
            estimated_total,
        "entered_budget":
            budget_value,
        "within_budget":
            within_budget,
        "budget_remaining":
            budget_remaining,
        "generated_at_utc":
            datetime.utcnow().isoformat(),
    }


# ============================================================
# LIVE PRICING SAFETY GATE
# ============================================================

def generate_live_pricing(
    parameters,
    destination_information,
    budget=None,
):
    """
    Live RouteStack calls are intentionally blocked until
    its exact endpoint, request schema and response schema
    are connected and tested.
    """
    api_key = os.getenv(
        "ROUTESTACK_API_KEY"
    )

    if not api_key:
        raise RuntimeError(
            "Live pricing was requested, but "
            "ROUTESTACK_API_KEY is not available."
        )

    raise NotImplementedError(
        "Live RouteStack pricing is not enabled yet. "
        "Use mode='mock' until the API adapter has been "
        "configured and validated."
    )


# ============================================================
# MAIN PRICING FUNCTION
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
    ensure_runtime_folders()

    mode = str(mode).lower().strip()

    if mode not in VALID_MODES:
        raise ValueError(
            "Pricing mode must be either "
            "'mock' or 'live'."
        )

    origin_airport = (
        normalize_airport_code(
            origin_airport
        )
    )

    departure_date = parse_date(
        departure_date
    )

    return_date = parse_date(
        return_date
    )

    travelers = int(travelers)

    if return_date <= departure_date:
        raise ValueError(
            "Return date must be after "
            "departure date."
        )

    if travelers < 1:
        raise ValueError(
            "At least one traveler is required."
        )

    airport_mappings = (
        load_airport_mappings()
    )

    destination_information = (
        get_destination_airport(
            city_key,
            airport_mappings,
        )
    )

    parameters = {
        "mode":
            mode,
        "origin_airport":
            origin_airport,
        "destination_airport":
            destination_information[
                "primary_airport_code"
            ],
        "city_key":
            city_key,
        "departure_date":
            departure_date.isoformat(),
        "return_date":
            return_date.isoformat(),
        "travelers":
            travelers,
        "currency":
            CURRENCY,
    }

    cache_key = create_cache_key(
        parameters
    )

    if not force_refresh:
        cached_result = (
            load_cached_result(
                cache_key
            )
        )

        if cached_result is not None:
            log_pricing_request(
                parameters=parameters,
                cache_key=cache_key,
                cache_hit=True,
                status="success",
            )

            cached_result[
                "cache_hit"
            ] = True

            return cached_result

    try:
        if mode == "mock":
            result = generate_mock_pricing(
                parameters=parameters,
                destination_information=(
                    destination_information
                ),
                budget=budget,
            )
        else:
            result = generate_live_pricing(
                parameters=parameters,
                destination_information=(
                    destination_information
                ),
                budget=budget,
            )

        result["cache_key"] = cache_key
        result["cache_hit"] = False

        save_cached_result(
            cache_key,
            result,
        )

        log_pricing_request(
            parameters=parameters,
            cache_key=cache_key,
            cache_hit=False,
            status="success",
        )

        return result

    except Exception as error:
        log_pricing_request(
            parameters=parameters,
            cache_key=cache_key,
            cache_hit=False,
            status="error",
            error_message=str(error),
        )

        raise


# ============================================================
# MULTIPLE-DESTINATION MOCK SEARCH
# ============================================================

def price_recommended_destinations(
    recommendations,
    traveler_profile,
    number_of_destinations=3,
    mode="mock",
):
    required_profile_fields = [
        "departure_airport",
        "start_date",
        "end_date",
        "number_of_travelers",
        "total_budget",
    ]

    for field in required_profile_fields:
        if field not in traveler_profile:
            raise ValueError(
                f"Traveler profile is missing: {field}"
            )

    leading_destinations = (
        recommendations.head(
            number_of_destinations
        )
    )

    pricing_results = []

    for _, destination in (
        leading_destinations.iterrows()
    ):
        result = search_destination_price(
            origin_airport=(
                traveler_profile[
                    "departure_airport"
                ]
            ),
            city_key=destination[
                "city_key"
            ],
            departure_date=(
                traveler_profile[
                    "start_date"
                ]
            ),
            return_date=(
                traveler_profile[
                    "end_date"
                ]
            ),
            travelers=(
                traveler_profile[
                    "number_of_travelers"
                ]
            ),
            budget=(
                traveler_profile[
                    "total_budget"
                ]
            ),
            mode=mode,
        )

        result[
            "recommendation_rank"
        ] = destination[
            "recommendation_rank"
        ]

        result[
            "match_percentage"
        ] = destination[
            "match_percentage"
        ]

        pricing_results.append(
            result
        )

    return pd.DataFrame(
        pricing_results
    )


# ============================================================
# LOCAL TEST
# ============================================================

if __name__ == "__main__":
    print(
        "Running mock pricing test..."
    )

    test_result = (
        search_destination_price(
            origin_airport="PIT",
            city_key="london_uk",
            departure_date="2027-03-10",
            return_date="2027-03-17",
            travelers=2,
            budget=4000,
            mode="mock",
        )
    )

    print()
    print(
        json.dumps(
            test_result,
            indent=2,
        )
    )

    print()
    print(
        "Running the identical request again "
        "to test caching..."
    )

    cached_test_result = (
        search_destination_price(
            origin_airport="PIT",
            city_key="london_uk",
            departure_date="2027-03-10",
            return_date="2027-03-17",
            travelers=2,
            budget=4000,
            mode="mock",
        )
    )

    print(
        "Cache hit:",
        cached_test_result[
            "cache_hit"
        ],
    )

    print()
    print(
        "Mock pricing test complete."
    )