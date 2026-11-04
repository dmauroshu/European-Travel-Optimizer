import re
from difflib import get_close_matches

import numpy as np
import pandas as pd


# ============================================================
# SCORING CONFIGURATION
# ============================================================

VISUAL_WEIGHT = 0.65
INTEREST_WEIGHT = 0.25
CONTEXT_WEIGHT = 0.10


# The interface labels are connected to columns in
# destination_profiles.csv.
INTEREST_TO_CATEGORY = {
    "Historic architecture": "architecture",
    "Food and markets": "food_markets",
    "Famous landmarks": "landmarks",
    "Local culture": "local_life",
    "Nature and parks": "nature_parks",
    "Nightlife": "night",
    "Waterfront views": "skyline_waterfront",
    "Walkable streets": "streets",
}


# Some selected interests are better detected from Qwen
# metadata than from the original eight collection categories.
INTEREST_KEYWORDS = {
    "Museums and art": [
        "museum",
        "museums",
        "art",
        "gallery",
        "galleries",
        "painting",
        "sculpture",
        "renaissance",
        "exhibition",
    ],
    "Relaxation": [
        "relaxing",
        "relaxation",
        "peaceful",
        "calm",
        "quiet",
        "serene",
        "scenic",
        "park",
        "beach",
        "coast",
        "nature",
    ],
}


# ============================================================
# COMMENT PARSER
# ============================================================

COMMENT_KEYWORDS = {
    "soccer": [
        "soccer",
        "football",
        "football match",
        "soccer match",
        "stadium",
        "premier league",
        "champions league",
    ],
    "christmas_markets": [
        "christmas market",
        "christmas markets",
        "holiday market",
        "holiday markets",
        "festive",
        "christmas",
    ],
    "beaches": [
        "beach",
        "beaches",
        "coast",
        "coastal",
        "ocean",
        "sea",
        "seaside",
    ],
    "nightlife": [
        "nightlife",
        "night club",
        "nightclub",
        "clubs",
        "club",
        "bars",
        "bar",
        "party",
        "partying",
    ],
    "history": [
        "history",
        "historic",
        "historical",
        "ancient",
        "castle",
        "castles",
        "medieval",
        "ruins",
    ],
    "food": [
        "food",
        "restaurant",
        "restaurants",
        "cuisine",
        "cooking",
        "market",
        "markets",
        "wine",
        "vineyard",
    ],
    "museums_art": [
        "museum",
        "museums",
        "art",
        "gallery",
        "galleries",
        "painting",
        "renaissance",
    ],
    "nature": [
        "nature",
        "mountain",
        "mountains",
        "hiking",
        "hike",
        "park",
        "parks",
        "lake",
        "lakes",
        "scenery",
        "scenic",
    ],
    "romance": [
        "romantic",
        "romance",
        "couples",
        "couple",
        "honeymoon",
        "date",
        "picnic",
    ],
    "shopping": [
        "shopping",
        "shops",
        "shop",
        "fashion",
        "boutiques",
        "boutique",
    ],
    "family": [
        "family",
        "families",
        "children",
        "kids",
        "kid-friendly",
        "family-friendly",
    ],
    "relaxation": [
        "relax",
        "relaxing",
        "relaxation",
        "peaceful",
        "quiet",
        "slow-paced",
    ],
    "adventure": [
        "adventure",
        "adventurous",
        "surf",
        "surfing",
        "ski",
        "skiing",
        "kayak",
        "kayaking",
        "outdoors",
    ],
}


# ============================================================
# DESTINATION CONTEXT TAGS
# ============================================================

# These tags allow user comments such as "I want to see a
# soccer match" to influence the recommendation score.
DESTINATION_CONTEXT_TAGS = {
    "amsterdam_netherlands": {
        "museums_art",
        "nightlife",
        "history",
        "romance",
        "shopping",
        "food",
    },
    "athens_greece": {
        "history",
        "food",
        "museums_art",
        "beaches",
    },
    "barcelona_spain": {
        "soccer",
        "beaches",
        "nightlife",
        "food",
        "museums_art",
        "shopping",
    },
    "berlin_germany": {
        "history",
        "nightlife",
        "museums_art",
        "christmas_markets",
        "food",
    },
    "budapest_hungary": {
        "history",
        "nightlife",
        "romance",
        "christmas_markets",
        "relaxation",
        "food",
    },
    "copenhagen_denmark": {
        "food",
        "shopping",
        "christmas_markets",
        "romance",
        "family",
    },
    "dublin_ireland": {
        "history",
        "nightlife",
        "food",
        "soccer",
    },
    "edinburgh_scotland": {
        "history",
        "nature",
        "christmas_markets",
        "romance",
        "food",
    },
    "interlaken_switzerland": {
        "nature",
        "adventure",
        "relaxation",
        "romance",
        "christmas_markets",
    },
    "istanbul_turkey": {
        "history",
        "food",
        "shopping",
        "museums_art",
        "romance",
    },
    "lisbon_portugal": {
        "beaches",
        "food",
        "nightlife",
        "history",
        "romance",
        "soccer",
    },
    "london_uk": {
        "soccer",
        "history",
        "museums_art",
        "shopping",
        "nightlife",
        "food",
        "family",
        "christmas_markets",
    },
    "madrid_spain": {
        "soccer",
        "nightlife",
        "food",
        "museums_art",
        "history",
        "shopping",
    },
    "paris_france": {
        "museums_art",
        "romance",
        "food",
        "shopping",
        "history",
        "christmas_markets",
    },
    "prague_czech_republic": {
        "history",
        "nightlife",
        "romance",
        "christmas_markets",
        "food",
    },
    "reykjavik_iceland": {
        "nature",
        "adventure",
        "relaxation",
        "romance",
    },
    "rome_italy": {
        "history",
        "food",
        "museums_art",
        "romance",
        "shopping",
    },
    "santorini_greece": {
        "beaches",
        "romance",
        "relaxation",
        "food",
        "nature",
    },
    "venice_italy": {
        "romance",
        "history",
        "museums_art",
        "food",
        "relaxation",
    },
    "vienna_austria": {
        "history",
        "museums_art",
        "christmas_markets",
        "food",
        "romance",
    },
}


# ============================================================
# EXPLANATION LABELS
# ============================================================

CONTEXT_LABELS = {
    "soccer": "soccer and stadium experiences",
    "christmas_markets": "Christmas markets",
    "beaches": "beaches and coastal experiences",
    "nightlife": "nightlife",
    "history": "history and historic sites",
    "food": "food and local cuisine",
    "museums_art": "museums and art",
    "nature": "nature and scenery",
    "romance": "romantic experiences",
    "shopping": "shopping",
    "family": "family-friendly experiences",
    "relaxation": "relaxation",
    "adventure": "outdoor adventure",
}


# ============================================================
# VECTOR FUNCTIONS
# ============================================================

def normalize_vector(vector):
    vector = np.asarray(
        vector,
        dtype=float,
    )

    magnitude = np.linalg.norm(vector)

    if magnitude == 0:
        raise ValueError(
            "A zero-length vector cannot be normalized."
        )

    return vector / magnitude


def calculate_cosine_similarities(
    preference_vector,
    destination_embeddings,
):
    preference_vector = normalize_vector(
        preference_vector
    )

    destination_embeddings = np.asarray(
        destination_embeddings,
        dtype=float,
    )

    destination_norms = np.linalg.norm(
        destination_embeddings,
        axis=1,
        keepdims=True,
    )

    safe_norms = np.where(
        destination_norms == 0,
        1,
        destination_norms,
    )

    normalized_destinations = (
        destination_embeddings
        / safe_norms
    )

    return (
        normalized_destinations
        @ preference_vector
    )


def convert_cosine_to_score(cosine_values):
    """
    Convert cosine similarity from the theoretical range
    -1 to 1 into a score between 0 and 1.
    """
    cosine_values = np.asarray(
        cosine_values,
        dtype=float,
    )

    scores = (
        cosine_values + 1.0
    ) / 2.0

    return np.clip(
        scores,
        0.0,
        1.0,
    )


# ============================================================
# PROFILE AND TEXT FUNCTIONS
# ============================================================

def parse_comment_context(notes):
    notes = str(notes or "").lower()

    detected_context = set()

    for context_name, keywords in (
        COMMENT_KEYWORDS.items()
    ):
        for keyword in keywords:
            pattern = (
                r"\b"
                + re.escape(keyword)
                + r"\b"
            )

            if re.search(pattern, notes):
                detected_context.add(
                    context_name
                )
                break

    return detected_context


def combine_metadata_text(destination):
    metadata_columns = [
        "common_keywords",
        "common_objects",
        "common_moods",
        "common_scenes",
        "common_travel_interests",
        "top_categories",
    ]

    text_parts = []

    for column in metadata_columns:
        if column in destination.index:
            value = destination.get(
                column,
                "",
            )

            if (
                pd.notna(value)
                and str(value).strip()
            ):
                text_parts.append(
                    str(value).lower()
                )

    return " ".join(text_parts)


def keyword_match_score(
    metadata_text,
    keywords,
):
    if not keywords:
        return 0.0

    matches = 0

    for keyword in keywords:
        pattern = (
            r"\b"
            + re.escape(keyword.lower())
            + r"\b"
        )

        if re.search(
            pattern,
            metadata_text,
        ):
            matches += 1

    # A destination does not need to match every synonym.
    # Three matches produce the maximum keyword score.
    return min(
        matches / 3.0,
        1.0,
    )


# ============================================================
# INTEREST SCORING
# ============================================================

def calculate_interest_score(
    destination,
    selected_interests,
    destination_profiles,
):
    if not selected_interests:
        return None, []

    individual_scores = []
    matched_interests = []

    metadata_text = combine_metadata_text(
        destination
    )

    for interest in selected_interests:
        if interest in INTEREST_TO_CATEGORY:
            category = INTEREST_TO_CATEGORY[
                interest
            ]

            share_column = (
                f"{category}_share"
            )

            if (
                share_column
                in destination_profiles.columns
            ):
                destination_share = float(
                    destination.get(
                        share_column,
                        0.0,
                    )
                )

                maximum_share = float(
                    destination_profiles[
                        share_column
                    ].max()
                )

                if maximum_share > 0:
                    score = (
                        destination_share
                        / maximum_share
                    )
                else:
                    score = 0.0

                individual_scores.append(
                    score
                )

                if score >= 0.70:
                    matched_interests.append(
                        interest
                    )

        elif interest in INTEREST_KEYWORDS:
            score = keyword_match_score(
                metadata_text,
                INTEREST_KEYWORDS[
                    interest
                ],
            )

            individual_scores.append(
                score
            )

            if score >= 0.34:
                matched_interests.append(
                    interest
                )

    if not individual_scores:
        return None, []

    return (
        float(
            np.mean(
                individual_scores
            )
        ),
        matched_interests,
    )


# ============================================================
# CONTEXT SCORING
# ============================================================

def calculate_context_score(
    city_key,
    detected_context,
):
    if not detected_context:
        return None, []

    destination_tags = (
        DESTINATION_CONTEXT_TAGS.get(
            city_key,
            set(),
        )
    )

    matched_context = (
        detected_context
        & destination_tags
    )

    score = (
        len(matched_context)
        / len(detected_context)
    )

    return (
        float(score),
        sorted(matched_context),
    )


# ============================================================
# MUST-VISIT CITY MATCHING
# ============================================================

def normalize_city_text(value):
    value = str(value or "").lower().strip()

    value = re.sub(
        r"[^a-z0-9\s]",
        " ",
        value,
    )

    value = re.sub(
        r"\s+",
        " ",
        value,
    )

    return value.strip()


def find_must_visit_city(
    must_visit_input,
    destination_profiles,
):
    normalized_input = normalize_city_text(
        must_visit_input
    )

    if not normalized_input:
        return None

    city_lookup = {}

    for _, destination in (
        destination_profiles.iterrows()
    ):
        city_key = destination[
            "city_key"
        ]

        destination_name = destination[
            "destination_name"
        ]

        city_only = str(
            destination_name
        ).split(",")[0]

        possible_names = {
            normalize_city_text(city_key),
            normalize_city_text(
                city_key.replace("_", " ")
            ),
            normalize_city_text(
                destination_name
            ),
            normalize_city_text(
                city_only
            ),
        }

        for possible_name in possible_names:
            city_lookup[possible_name] = (
                city_key
            )

    if normalized_input in city_lookup:
        return city_lookup[
            normalized_input
        ]

    for possible_name, city_key in (
        city_lookup.items()
    ):
        if (
            normalized_input
            in possible_name
            or possible_name
            in normalized_input
        ):
            return city_key

    close_matches = get_close_matches(
        normalized_input,
        list(city_lookup.keys()),
        n=1,
        cutoff=0.70,
    )

    if close_matches:
        return city_lookup[
            close_matches[0]
        ]

    return None


# ============================================================
# TRAVEL-PACE SETTINGS
# ============================================================

def get_pace_recommendation(
    travel_pace,
    trip_length,
):
    trip_length = max(
        int(trip_length or 1),
        1,
    )

    pace_settings = {
        "Relaxed": {
            "average_nights_per_city": 4,
            "maximum_destinations": 3,
        },
        "Balanced": {
            "average_nights_per_city": 3,
            "maximum_destinations": 5,
        },
        "Fast-paced": {
            "average_nights_per_city": 2,
            "maximum_destinations": 7,
        },
    }

    settings = pace_settings.get(
        travel_pace,
        pace_settings["Balanced"],
    )

    calculated_destinations = max(
        1,
        round(
            trip_length
            / settings[
                "average_nights_per_city"
            ]
        ),
    )

    recommended_destination_count = min(
        calculated_destinations,
        settings[
            "maximum_destinations"
        ],
    )

    return {
        **settings,
        "recommended_destination_count":
            recommended_destination_count,
    }


# ============================================================
# EXPLANATION GENERATOR
# ============================================================

def build_recommendation_reason(
    destination_name,
    visual_score,
    matched_interests,
    matched_context,
    is_must_visit,
):
    reasons = []

    if visual_score >= 0.80:
        reasons.append(
            "a strong visual match with your "
            "image preferences"
        )
    elif visual_score >= 0.65:
        reasons.append(
            "a good visual match with your "
            "image preferences"
        )
    else:
        reasons.append(
            "some visual similarity to your "
            "image preferences"
        )

    if matched_interests:
        interest_text = ", ".join(
            matched_interests[:3]
        )

        reasons.append(
            f"your selected interests in "
            f"{interest_text}"
        )

    if matched_context:
        context_text = ", ".join(
            CONTEXT_LABELS.get(
                context,
                context,
            )
            for context in matched_context[:3]
        )

        reasons.append(
            f"your request for {context_text}"
        )

    if is_must_visit:
        reasons.append(
            "your must-visit requirement"
        )

    if len(reasons) == 1:
        joined_reasons = reasons[0]
    else:
        joined_reasons = (
            ", ".join(reasons[:-1])
            + " and "
            + reasons[-1]
        )

    return (
        f"{destination_name} was recommended because "
        f"of {joined_reasons}."
    )


# ============================================================
# MAIN RECOMMENDATION FUNCTION
# ============================================================

def recommend_destinations(
    final_upv,
    destination_profiles,
    destination_embeddings,
    traveler_profile,
):
    profiles = destination_profiles.copy()

    if (
        len(profiles)
        != destination_embeddings.shape[0]
    ):
        raise ValueError(
            "Destination profile and embedding counts "
            "do not match."
        )

    visual_cosines = (
        calculate_cosine_similarities(
            final_upv,
            destination_embeddings,
        )
    )

    profiles[
        "visual_cosine_similarity"
    ] = visual_cosines

    profiles["visual_score"] = (
        convert_cosine_to_score(
            visual_cosines
        )
    )

    selected_interests = (
        traveler_profile.get(
            "experience_types",
            [],
        )
    )

    notes = traveler_profile.get(
        "notes",
        "",
    )

    detected_context = (
        parse_comment_context(
            notes
        )
    )

    must_visit_input = (
        traveler_profile.get(
            "must_visit_city",
            "",
        )
    )

    must_visit_city_key = (
        find_must_visit_city(
            must_visit_input,
            profiles,
        )
    )

    result_records = []

    for _, destination in (
        profiles.iterrows()
    ):
        city_key = destination[
            "city_key"
        ]

        interest_score, matched_interests = (
            calculate_interest_score(
                destination,
                selected_interests,
                profiles,
            )
        )

        context_score, matched_context = (
            calculate_context_score(
                city_key,
                detected_context,
            )
        )

        # Only use signals that the user supplied.
        active_scores = {
            "visual": (
                float(
                    destination[
                        "visual_score"
                    ]
                ),
                VISUAL_WEIGHT,
            ),
        }

        if interest_score is not None:
            active_scores["interest"] = (
                interest_score,
                INTEREST_WEIGHT,
            )

        if context_score is not None:
            active_scores["context"] = (
                context_score,
                CONTEXT_WEIGHT,
            )

        active_weight_total = sum(
            weight
            for _, weight
            in active_scores.values()
        )

        destination_score = sum(
            score * weight
            for score, weight
            in active_scores.values()
        ) / active_weight_total

        is_must_visit = (
            city_key
            == must_visit_city_key
        )

        result_record = (
            destination.to_dict()
        )

        result_record.update(
            {
                "visual_score":
                    float(
                        destination[
                            "visual_score"
                        ]
                    ),
                "interest_score":
                    (
                        float(interest_score)
                        if interest_score
                        is not None
                        else np.nan
                    ),
                "context_score":
                    (
                        float(context_score)
                        if context_score
                        is not None
                        else np.nan
                    ),
                "destination_score":
                    float(
                        destination_score
                    ),
                "match_percentage":
                    round(
                        destination_score
                        * 100,
                        1,
                    ),
                "matched_interests":
                    " | ".join(
                        matched_interests
                    ),
                "matched_context":
                    " | ".join(
                        matched_context
                    ),
                "is_must_visit":
                    is_must_visit,
            }
        )

        result_record[
            "recommendation_reason"
        ] = build_recommendation_reason(
            destination_name=(
                destination[
                    "destination_name"
                ]
            ),
            visual_score=float(
                destination[
                    "visual_score"
                ]
            ),
            matched_interests=(
                matched_interests
            ),
            matched_context=(
                matched_context
            ),
            is_must_visit=is_must_visit,
        )

        result_records.append(
            result_record
        )

    recommendations = pd.DataFrame(
        result_records
    )

    recommendations = (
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
        .reset_index(drop=True)
    )

    recommendations[
        "recommendation_rank"
    ] = np.arange(
        1,
        len(recommendations) + 1,
    )

    trip_length = traveler_profile.get(
        "trip_length",
        7,
    )

    travel_pace = traveler_profile.get(
        "travel_pace",
        "Balanced",
    )

    pace_recommendation = (
        get_pace_recommendation(
            travel_pace,
            trip_length,
        )
    )

    diagnostics = {
        "selected_interests":
            selected_interests,
        "detected_context":
            sorted(
                detected_context
            ),
        "must_visit_input":
            must_visit_input,
        "matched_must_visit_city":
            must_visit_city_key,
        "travel_pace":
            travel_pace,
        "trip_length":
            trip_length,
        **pace_recommendation,
    }

    return (
        recommendations,
        diagnostics,
    )