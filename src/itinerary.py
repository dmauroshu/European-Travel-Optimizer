from datetime import date, timedelta
from itertools import permutations
from math import asin, cos, radians, sin, sqrt

import numpy as np
import pandas as pd


# ============================================================
# DESTINATION COORDINATES
# ============================================================

CITY_COORDINATES = {
    "amsterdam_netherlands": (52.3676, 4.9041),
    "athens_greece": (37.9838, 23.7275),
    "barcelona_spain": (41.3874, 2.1686),
    "berlin_germany": (52.5200, 13.4050),
    "budapest_hungary": (47.4979, 19.0402),
    "copenhagen_denmark": (55.6761, 12.5683),
    "dublin_ireland": (53.3498, -6.2603),
    "edinburgh_scotland": (55.9533, -3.1883),
    "interlaken_switzerland": (46.6863, 7.8632),
    "istanbul_turkey": (41.0082, 28.9784),
    "lisbon_portugal": (38.7223, -9.1393),
    "london_uk": (51.5074, -0.1278),
    "madrid_spain": (40.4168, -3.7038),
    "paris_france": (48.8566, 2.3522),
    "prague_czech_republic": (50.0755, 14.4378),
    "reykjavik_iceland": (64.1466, -21.9426),
    "rome_italy": (41.9028, 12.4964),
    "santorini_greece": (36.3932, 25.4615),
    "venice_italy": (45.4408, 12.3155),
    "vienna_austria": (48.2082, 16.3738),
}


# ============================================================
# TRAVEL-PACE RULES
# ============================================================

PACE_RULES = {
    "Relaxed": {
        "minimum_nights_per_city": 3,
        "target_nights_per_city": 4,
        "automatic_maximum": 3,
    },
    "Balanced": {
        "minimum_nights_per_city": 2,
        "target_nights_per_city": 3,
        "automatic_maximum": 5,
    },
    "Fast-paced": {
        "minimum_nights_per_city": 1,
        "target_nights_per_city": 2,
        "automatic_maximum": 6,
    },
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def parse_date(value):
    if isinstance(value, date):
        return value

    return date.fromisoformat(str(value))


def normalize_destination_choice(value):
    """
    Convert interface values such as:
    - "Let the system decide"
    - "Automatic"
    - 3
    - "3"

    into either None for automatic selection or an integer.
    """
    if value is None:
        return None

    if isinstance(value, str):
        cleaned_value = value.strip().lower()

        automatic_values = {
            "",
            "auto",
            "automatic",
            "let the system decide",
            "system decide",
        }

        if cleaned_value in automatic_values:
            return None

    try:
        destination_count = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            "The destination count must be automatic "
            "or a whole number."
        )

    if destination_count < 1:
        raise ValueError(
            "At least one destination is required."
        )

    if destination_count > 6:
        raise ValueError(
            "The current itinerary planner supports "
            "a maximum of six destinations."
        )

    return destination_count


def get_pace_rules(travel_pace):
    return PACE_RULES.get(
        travel_pace,
        PACE_RULES["Balanced"],
    )


# ============================================================
# DISTANCE AND ROUTE ORDERING
# ============================================================

def haversine_distance_km(
    first_coordinates,
    second_coordinates,
):
    """
    Calculate approximate geographic distance between
    two latitude-longitude points.
    """
    first_latitude, first_longitude = (
        first_coordinates
    )

    second_latitude, second_longitude = (
        second_coordinates
    )

    earth_radius_km = 6371.0

    latitude_difference = radians(
        second_latitude - first_latitude
    )

    longitude_difference = radians(
        second_longitude - first_longitude
    )

    first_latitude = radians(
        first_latitude
    )

    second_latitude = radians(
        second_latitude
    )

    haversine_value = (
        sin(latitude_difference / 2) ** 2
        + cos(first_latitude)
        * cos(second_latitude)
        * sin(longitude_difference / 2) ** 2
    )

    angular_distance = 2 * asin(
        sqrt(haversine_value)
    )

    return (
        earth_radius_km
        * angular_distance
    )


def calculate_route_distance(city_order):
    total_distance = 0.0

    for position in range(
        len(city_order) - 1
    ):
        first_city = city_order[position]
        second_city = city_order[position + 1]

        if (
            first_city not in CITY_COORDINATES
            or second_city not in CITY_COORDINATES
        ):
            # Apply a large penalty if coordinates are missing.
            total_distance += 10000
            continue

        total_distance += haversine_distance_km(
            CITY_COORDINATES[first_city],
            CITY_COORDINATES[second_city],
        )

    return total_distance


def optimize_destination_order(
    selected_destinations,
):
    """
    Test all possible orders for up to six cities.

    The primary goal is minimizing geographic distance.
    A small recommendation-rank penalty breaks ties so
    stronger recommendations tend to appear earlier.
    """
    if len(selected_destinations) <= 1:
        optimized_destinations = (
            selected_destinations.copy()
            .reset_index(drop=True)
        )

        # Downstream itinerary, date, airport, and pricing code
        # always sorts on route_order and reads the route distance.
        # A one-city itinerary has no internal travel distance, but it
        # still needs the same schema as a multi-city itinerary.
        optimized_destinations["route_order"] = np.arange(
            1,
            len(optimized_destinations) + 1,
        )
        optimized_destinations[
            "estimated_internal_distance_km"
        ] = 0.0

        return optimized_destinations

    destination_records = (
        selected_destinations.to_dict(
            orient="records"
        )
    )

    best_order = None
    best_objective = None
    best_distance = None

    for possible_order in permutations(
        destination_records
    ):
        city_order = [
            destination["city_key"]
            for destination in possible_order
        ]

        route_distance = (
            calculate_route_distance(
                city_order
            )
        )

        first_city_rank = float(
            possible_order[0].get(
                "recommendation_rank",
                20,
            )
        )

        last_city_rank = float(
            possible_order[-1].get(
                "recommendation_rank",
                20,
            )
        )

        # Distance remains the main consideration.
        # These small penalties make the output stable when
        # a route and its reverse have identical distances.
        ranking_penalty = (
            first_city_rank * 10
            + last_city_rank * 2
        )

        objective = (
            route_distance
            + ranking_penalty
        )

        if (
            best_objective is None
            or objective < best_objective
        ):
            best_objective = objective
            best_distance = route_distance
            best_order = possible_order

    optimized_destinations = pd.DataFrame(
        list(best_order)
    )

    optimized_destinations[
        "route_order"
    ] = np.arange(
        1,
        len(optimized_destinations) + 1,
    )

    optimized_destinations[
        "estimated_internal_distance_km"
    ] = round(
        best_distance,
        1,
    )

    return optimized_destinations


# ============================================================
# DESTINATION-COUNT VALIDATION
# ============================================================

def calculate_available_destination_nights(
    start_date,
    end_date,
    arrival_offset_days=1,
):
    """
    The default assumes a traveler leaving the United States
    for Europe arrives one calendar day later.

    Example:
    Depart home March 10
    Arrive Europe March 11
    Return home March 17

    Available European hotel nights: March 11–17 = 6
    """
    start_date = parse_date(start_date)
    end_date = parse_date(end_date)

    if end_date <= start_date:
        raise ValueError(
            "The return date must be after "
            "the departure date."
        )

    first_destination_arrival = (
        start_date
        + timedelta(
            days=arrival_offset_days
        )
    )

    available_nights = (
        end_date
        - first_destination_arrival
    ).days

    if available_nights < 1:
        raise ValueError(
            "The selected dates do not leave enough time "
            "for a destination stay after travel."
        )

    return {
        "home_departure_date": start_date,
        "first_destination_arrival":
            first_destination_arrival,
        "final_departure_date": end_date,
        "available_destination_nights":
            available_nights,
        "arrival_offset_days":
            arrival_offset_days,
    }


def determine_destination_count(
    requested_destination_count,
    travel_pace,
    available_nights,
    available_recommendations,
):
    pace_rules = get_pace_rules(
        travel_pace
    )

    minimum_nights = pace_rules[
        "minimum_nights_per_city"
    ]

    target_nights = pace_rules[
        "target_nights_per_city"
    ]

    automatic_maximum = pace_rules[
        "automatic_maximum"
    ]

    maximum_by_trip_length = max(
        1,
        available_nights // minimum_nights,
    )

    absolute_maximum = min(
        6,
        available_recommendations,
        maximum_by_trip_length,
    )

    requested_destination_count = (
        normalize_destination_choice(
            requested_destination_count
        )
    )

    if requested_destination_count is None:
        automatic_count = max(
            1,
            round(
                available_nights
                / target_nights
            ),
        )

        selected_count = min(
            automatic_count,
            automatic_maximum,
            absolute_maximum,
        )

        return {
            "destination_count":
                selected_count,
            "selection_mode":
                "Automatic",
            "maximum_feasible":
                absolute_maximum,
        }

    if (
        requested_destination_count
        > available_recommendations
    ):
        raise ValueError(
            f"Only {available_recommendations} "
            "destination recommendations are available."
        )

    if (
        requested_destination_count
        > absolute_maximum
    ):
        raise ValueError(
            f"{requested_destination_count} destinations "
            f"is not practical for {available_nights} "
            f"available nights at a {travel_pace.lower()} "
            f"pace. Choose {absolute_maximum} or fewer, "
            "extend the trip, or select a faster pace."
        )

    return {
        "destination_count":
            requested_destination_count,
        "selection_mode":
            "User selected",
        "maximum_feasible":
            absolute_maximum,
    }


# ============================================================
# DESTINATION SELECTION
# ============================================================

def select_itinerary_destinations(
    recommendations,
    destination_count,
):
    required_columns = {
        "city_key",
        "destination_name",
        "destination_score",
        "recommendation_rank",
        "is_must_visit",
    }

    missing_columns = (
        required_columns
        - set(recommendations.columns)
    )

    if missing_columns:
        raise ValueError(
            "Recommendation data is missing: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    ranked_recommendations = (
        recommendations.sort_values(
            [
                "is_must_visit",
                "destination_score",
            ],
            ascending=[
                False,
                False,
            ],
        )
        .drop_duplicates("city_key")
        .reset_index(drop=True)
    )

    selected_destinations = (
        ranked_recommendations.head(
            destination_count
        )
        .copy()
    )

    if len(selected_destinations) < destination_count:
        raise ValueError(
            "There are not enough unique destinations "
            "to create the requested itinerary."
        )

    return selected_destinations


# ============================================================
# NIGHT ALLOCATION
# ============================================================

def allocate_destination_nights(
    ordered_destinations,
    available_nights,
    travel_pace,
):
    destination_count = len(
        ordered_destinations
    )

    pace_rules = get_pace_rules(
        travel_pace
    )

    minimum_nights = pace_rules[
        "minimum_nights_per_city"
    ]

    required_minimum = (
        destination_count
        * minimum_nights
    )

    if available_nights < required_minimum:
        raise ValueError(
            f"This itinerary requires at least "
            f"{required_minimum} destination nights "
            f"for a {travel_pace.lower()} pace, but "
            f"only {available_nights} are available."
        )

    allocated_nights = np.full(
        destination_count,
        minimum_nights,
        dtype=int,
    )

    remaining_nights = (
        available_nights
        - required_minimum
    )

    if remaining_nights > 0:
        recommendation_scores = (
            ordered_destinations[
                "destination_score"
            ]
            .astype(float)
            .to_numpy()
        )

        # Ensure all weights remain positive.
        recommendation_scores = np.clip(
            recommendation_scores,
            0.01,
            None,
        )

        normalized_weights = (
            recommendation_scores
            / recommendation_scores.sum()
        )

        ideal_additional_nights = (
            normalized_weights
            * remaining_nights
        )

        whole_additional_nights = (
            np.floor(
                ideal_additional_nights
            )
            .astype(int)
        )

        allocated_nights += (
            whole_additional_nights
        )

        nights_left = (
            remaining_nights
            - whole_additional_nights.sum()
        )

        fractional_remainders = (
            ideal_additional_nights
            - whole_additional_nights
        )

        remainder_order = np.argsort(
            -fractional_remainders
        )

        for position in (
            remainder_order[
                :nights_left
            ]
        ):
            allocated_nights[position] += 1

    result = ordered_destinations.copy()

    result["nights"] = allocated_nights

    return result


# ============================================================
# AIRPORT LOOKUP
# ============================================================

def attach_airport_information(
    destinations,
    airport_mappings,
):
    required_columns = {
        "city_key",
        "primary_airport_code",
    }

    missing_columns = (
        required_columns
        - set(airport_mappings.columns)
    )

    if missing_columns:
        raise ValueError(
            "Airport mapping data is missing: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    airport_columns = [
        "city_key",
        "primary_airport_code",
    ]

    if (
        "alternate_airport_codes"
        in airport_mappings.columns
    ):
        airport_columns.append(
            "alternate_airport_codes"
        )

    merged_destinations = destinations.merge(
        airport_mappings[
            airport_columns
        ],
        on="city_key",
        how="left",
        validate="one_to_one",
    )

    if (
        merged_destinations[
            "primary_airport_code"
        ]
        .isna()
        .any()
    ):
        missing_cities = (
            merged_destinations.loc[
                merged_destinations[
                    "primary_airport_code"
                ].isna(),
                "city_key",
            ]
            .tolist()
        )

        raise ValueError(
            "Airport mappings are missing for: "
            + ", ".join(missing_cities)
        )

    return merged_destinations


# ============================================================
# EXACT ITINERARY DATES
# ============================================================

def assign_itinerary_dates(
    destinations_with_nights,
    first_destination_arrival,
):
    current_date = parse_date(
        first_destination_arrival
    )

    itinerary_records = []

    for _, destination in (
        destinations_with_nights
        .sort_values("route_order")
        .iterrows()
    ):
        nights = int(
            destination["nights"]
        )

        arrival_date = current_date

        departure_date = (
            arrival_date
            + timedelta(days=nights)
        )

        record = destination.to_dict()

        record.update(
            {
                "arrival_date":
                    arrival_date.isoformat(),
                "hotel_check_in":
                    arrival_date.isoformat(),
                "departure_date":
                    departure_date.isoformat(),
                "hotel_check_out":
                    departure_date.isoformat(),
            }
        )

        itinerary_records.append(record)

        current_date = departure_date

    return pd.DataFrame(
        itinerary_records
    )


# ============================================================
# TRAVEL LEGS
# ============================================================

def build_travel_legs(
    itinerary,
    departure_airport,
    home_departure_date,
    final_return_date,
):
    departure_airport = (
        str(departure_airport)
        .strip()
        .upper()
    )

    if len(departure_airport) != 3:
        raise ValueError(
            "The departure airport must be a "
            "three-letter IATA code."
        )

    ordered_itinerary = (
        itinerary.sort_values(
            "route_order"
        )
        .reset_index(drop=True)
    )

    travel_legs = []

    first_destination = (
        ordered_itinerary.iloc[0]
    )

    travel_legs.append(
        {
            "leg_number": 1,
            "leg_type": "International outbound",
            "from_city": "Home",
            "from_airport":
                departure_airport,
            "to_city":
                first_destination[
                    "destination_name"
                ],
            "to_airport":
                first_destination[
                    "primary_airport_code"
                ],
            "departure_date":
                parse_date(
                    home_departure_date
                ).isoformat(),
            "planned_arrival_date":
                first_destination[
                    "arrival_date"
                ],
        }
    )

    for position in range(
        len(ordered_itinerary) - 1
    ):
        current_destination = (
            ordered_itinerary.iloc[
                position
            ]
        )

        next_destination = (
            ordered_itinerary.iloc[
                position + 1
            ]
        )

        transition_date = (
            current_destination[
                "departure_date"
            ]
        )

        geographic_distance = (
            haversine_distance_km(
                CITY_COORDINATES[
                    current_destination[
                        "city_key"
                    ]
                ],
                CITY_COORDINATES[
                    next_destination[
                        "city_key"
                    ]
                ],
            )
        )

        if geographic_distance <= 750:
            recommended_transport = (
                "Train or short flight"
            )
        else:
            recommended_transport = (
                "Flight"
            )

        travel_legs.append(
            {
                "leg_number":
                    len(travel_legs) + 1,
                "leg_type":
                    "Between destinations",
                "from_city":
                    current_destination[
                        "destination_name"
                    ],
                "from_airport":
                    current_destination[
                        "primary_airport_code"
                    ],
                "to_city":
                    next_destination[
                        "destination_name"
                    ],
                "to_airport":
                    next_destination[
                        "primary_airport_code"
                    ],
                "departure_date":
                    transition_date,
                "planned_arrival_date":
                    transition_date,
                "distance_km":
                    round(
                        geographic_distance,
                        1,
                    ),
                "recommended_transport":
                    recommended_transport,
            }
        )

    final_destination = (
        ordered_itinerary.iloc[-1]
    )

    travel_legs.append(
        {
            "leg_number":
                len(travel_legs) + 1,
            "leg_type":
                "International return",
            "from_city":
                final_destination[
                    "destination_name"
                ],
            "from_airport":
                final_destination[
                    "primary_airport_code"
                ],
            "to_city":
                "Home",
            "to_airport":
                departure_airport,
            "departure_date":
                parse_date(
                    final_return_date
                ).isoformat(),
            "planned_arrival_date":
                parse_date(
                    final_return_date
                ).isoformat(),
        }
    )

    return pd.DataFrame(
        travel_legs
    )


# ============================================================
# MAIN ITINERARY FUNCTION
# ============================================================

def build_itinerary(
    recommendations,
    traveler_profile,
    airport_mappings,
    arrival_offset_days=1,
):
    """
    Build a complete preliminary itinerary.

    Required traveler-profile fields:
    - departure_airport
    - start_date
    - end_date
    - travel_pace
    - desired_destination_count

    The RouteStack response will later replace estimated
    arrival timing with actual flight schedules.
    """
    required_profile_fields = [
        "departure_airport",
        "start_date",
        "end_date",
        "travel_pace",
    ]

    for field in required_profile_fields:
        if field not in traveler_profile:
            raise ValueError(
                f"Traveler profile is missing: {field}"
            )

    date_information = (
        calculate_available_destination_nights(
            start_date=(
                traveler_profile[
                    "start_date"
                ]
            ),
            end_date=(
                traveler_profile[
                    "end_date"
                ]
            ),
            arrival_offset_days=(
                arrival_offset_days
            ),
        )
    )

    desired_destination_count = (
        traveler_profile.get(
            "desired_destination_count",
            "Let the system decide",
        )
    )

    count_information = (
        determine_destination_count(
            requested_destination_count=(
                desired_destination_count
            ),
            travel_pace=(
                traveler_profile[
                    "travel_pace"
                ]
            ),
            available_nights=(
                date_information[
                    "available_destination_nights"
                ]
            ),
            available_recommendations=(
                len(recommendations)
            ),
        )
    )

    selected_destinations = (
        select_itinerary_destinations(
            recommendations=(
                recommendations
            ),
            destination_count=(
                count_information[
                    "destination_count"
                ]
            ),
        )
    )

    ordered_destinations = (
        optimize_destination_order(
            selected_destinations
        )
    )

    destinations_with_nights = (
        allocate_destination_nights(
            ordered_destinations=(
                ordered_destinations
            ),
            available_nights=(
                date_information[
                    "available_destination_nights"
                ]
            ),
            travel_pace=(
                traveler_profile[
                    "travel_pace"
                ]
            ),
        )
    )

    destinations_with_airports = (
        attach_airport_information(
            destinations=(
                destinations_with_nights
            ),
            airport_mappings=(
                airport_mappings
            ),
        )
    )

    itinerary = assign_itinerary_dates(
        destinations_with_nights=(
            destinations_with_airports
        ),
        first_destination_arrival=(
            date_information[
                "first_destination_arrival"
            ]
        ),
    )

    travel_legs = build_travel_legs(
        itinerary=itinerary,
        departure_airport=(
            traveler_profile[
                "departure_airport"
            ]
        ),
        home_departure_date=(
            date_information[
                "home_departure_date"
            ]
        ),
        final_return_date=(
            date_information[
                "final_departure_date"
            ]
        ),
    )

    summary = {
        "selection_mode":
            count_information[
                "selection_mode"
            ],
        "destination_count":
            count_information[
                "destination_count"
            ],
        "maximum_feasible_destinations":
            count_information[
                "maximum_feasible"
            ],
        "home_departure_date":
            date_information[
                "home_departure_date"
            ].isoformat(),
        "first_destination_arrival":
            date_information[
                "first_destination_arrival"
            ].isoformat(),
        "final_return_date":
            date_information[
                "final_departure_date"
            ].isoformat(),
        "available_destination_nights":
            date_information[
                "available_destination_nights"
            ],
        "travel_pace":
            traveler_profile[
                "travel_pace"
            ],
        "arrival_offset_days":
            arrival_offset_days,
        "estimated_internal_distance_km":
            (
                float(
                    itinerary[
                        "estimated_internal_distance_km"
                    ].iloc[0]
                )
                if len(itinerary) > 1
                else 0.0
            ),
    }

    return (
        itinerary,
        travel_legs,
        summary,
    )
