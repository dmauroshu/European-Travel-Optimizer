from datetime import date, timedelta
from pathlib import Path
import re

import numpy as np
import pandas as pd
import streamlit as st

from src.recommendation import recommend_destinations
from src.itinerary import (
    build_itinerary,
    calculate_available_destination_nights,
    determine_destination_count,
)
from src.pricing import price_itinerary
from src.database import (
    save_feedback,
    save_image_rankings,
    save_itinerary,
    save_recommendations,
    start_or_update_session,
    update_session_status,
)


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="EuroMizer | Personalized European Travel",
    page_icon=":material/public:",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent

MANIFEST_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "selection_images.csv"
)

SELECTION_EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "selection_embeddings.npy"
)

ADAPTIVE_MANIFEST_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "adaptive_candidates.csv"
)

ADAPTIVE_EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "adaptive_candidate_embeddings.npy"
)

DESTINATION_PROFILES_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "destination_profiles.csv"
)

DESTINATION_EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "destination_embeddings.npy"
)

AIRPORT_MAPPING_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "destination_airports.csv"
)


# --------------------------------------------------
# Load application data
# --------------------------------------------------

@st.cache_data
def load_selection_manifest():
    manifest = pd.read_csv(
        MANIFEST_FILE
    )

    manifest = manifest.sort_values(
        by=[
            "round",
            "display_order",
        ]
    ).reset_index(drop=True)

    manifest["embedding_array_index"] = (
        np.arange(len(manifest))
    )

    return manifest


@st.cache_resource
def load_selection_embeddings():
    return np.load(
        SELECTION_EMBEDDINGS_FILE
    )


@st.cache_data
def load_adaptive_manifest():
    manifest = pd.read_csv(
        ADAPTIVE_MANIFEST_FILE
    ).reset_index(drop=True)

    manifest["adaptive_array_index"] = (
        np.arange(len(manifest))
    )

    return manifest


@st.cache_resource
def load_adaptive_embeddings():
    return np.load(
        ADAPTIVE_EMBEDDINGS_FILE
    )


@st.cache_data
def load_destination_profiles():
    return pd.read_csv(
        DESTINATION_PROFILES_FILE
    )


@st.cache_resource
def load_destination_embeddings():
    return np.load(
        DESTINATION_EMBEDDINGS_FILE
    )


@st.cache_data
def load_airport_mappings():
    return pd.read_csv(
        AIRPORT_MAPPING_FILE
    )


if not MANIFEST_FILE.exists():
    st.error(
        "selection_images.csv was not found. "
        "Run src/build_selection_data.py first."
    )
    st.stop()

if not SELECTION_EMBEDDINGS_FILE.exists():
    st.error(
        "selection_embeddings.npy was not found. "
        "Run src/build_selection_data.py first."
    )
    st.stop()

if not ADAPTIVE_MANIFEST_FILE.exists():
    st.error(
        "adaptive_candidates.csv was not found. "
        "Run src/build_adaptive_pool.py first."
    )
    st.stop()

if not ADAPTIVE_EMBEDDINGS_FILE.exists():
    st.error(
        "adaptive_candidate_embeddings.npy was not found. "
        "Run src/build_adaptive_pool.py first."
    )
    st.stop()

if not DESTINATION_PROFILES_FILE.exists():
    st.error(
        "destination_profiles.csv was not found. "
        "Run src/build_destination_profiles.py first."
    )
    st.stop()

if not DESTINATION_EMBEDDINGS_FILE.exists():
    st.error(
        "destination_embeddings.npy was not found. "
        "Run src/build_destination_profiles.py first."
    )
    st.stop()

if not AIRPORT_MAPPING_FILE.exists():
    st.error(
        "destination_airports.csv was not found. "
        "Create it in app_data before building itineraries."
    )
    st.stop()


selection_manifest = (
    load_selection_manifest()
)

selection_embeddings = (
    load_selection_embeddings()
)

adaptive_manifest = (
    load_adaptive_manifest()
)

adaptive_embeddings = (
    load_adaptive_embeddings()
)

destination_profiles = (
    load_destination_profiles()
)

destination_embeddings = (
    load_destination_embeddings()
)

airport_mappings = (
    load_airport_mappings()
)


# --------------------------------------------------
# Validate loaded data
# --------------------------------------------------

if len(selection_manifest) != 8:
    st.error(
        "The selection manifest must contain "
        "exactly eight images."
    )
    st.stop()

if selection_embeddings.shape[0] != 8:
    st.error(
        "The selection-embedding file must contain "
        "exactly eight vectors."
    )
    st.stop()

if len(adaptive_manifest) != adaptive_embeddings.shape[0]:
    st.error(
        "The adaptive manifest and adaptive embedding "
        "array contain different numbers of candidates."
    )
    st.stop()

if selection_embeddings.shape[1] != adaptive_embeddings.shape[1]:
    st.error(
        "The fixed and adaptive image embeddings have "
        "different dimensions."
    )
    st.stop()

if len(destination_profiles) != destination_embeddings.shape[0]:
    st.error(
        "The destination profile and destination embedding "
        "files contain different numbers of destinations."
    )
    st.stop()

if selection_embeddings.shape[1] != destination_embeddings.shape[1]:
    st.error(
        "The image and destination embeddings have "
        "different dimensions."
    )
    st.stop()


# --------------------------------------------------
# Session-state initialization
# --------------------------------------------------

default_session_values = {
    "stage": 1,
    "traveler_profile": {},
    "round_1_rankings": {},
    "round_2_rankings": {},
    "round_1_vector": None,
    "round_2_vector": None,
    "preliminary_upv": None,
    "adaptive_candidate_ids": [],
    "round_3_rankings": {},
    "round_3_vector": None,
    "final_upv": None,
    "mock_pricing_results": None,
    "itinerary_approved": False,
    "database_session_id": None,
    "database_last_error": None,
    "recommendations_saved": False,
    "itinerary_saved": False,
    "feedback_saved": False,
    "itinerary_pricing_result": None,
}

for key, default_value in (
    default_session_values.items()
):
    if key not in st.session_state:
        st.session_state[key] = default_value


# --------------------------------------------------
# Navigation
# --------------------------------------------------

def move_to_stage(stage_number):
    st.session_state.stage = stage_number
    st.rerun()


def reset_application():
    st.session_state.clear()
    st.rerun()


# --------------------------------------------------
# Database logging helpers
# --------------------------------------------------

def record_database_error(action, error):
    """Remember a logging error without stopping the trip workflow."""

    st.session_state.database_last_error = (
        f"{action}: {type(error).__name__}: {error}"
    )


def ensure_database_session():
    """Create one database session and reuse it across reruns."""

    try:
        session_id = start_or_update_session(
            st.session_state.traveler_profile,
            st.session_state.database_session_id,
        )
        st.session_state.database_session_id = session_id
        st.session_state.database_last_error = None
        return session_id
    except Exception as error:
        record_database_error("Saving traveler session", error)
        return None


def build_ranking_records(round_number, rankings):
    """Attach available image metadata to ranking records."""

    records = []

    if round_number in (1, 2):
        manifest = selection_manifest.copy()
        id_column = "image_id"
        manifest = manifest[
            manifest["round"] == round_number
        ]
    else:
        manifest = adaptive_manifest.copy()
        id_column = "candidate_id"

    manifest["database_candidate_id"] = (
        manifest[id_column].astype(str)
    )

    for candidate_id, ranking in rankings.items():
        matching = manifest[
            manifest["database_candidate_id"]
            == str(candidate_id)
        ]

        metadata = (
            matching.iloc[0].to_dict()
            if not matching.empty
            else {}
        )

        records.append(
            {
                "round_number": round_number,
                "candidate_id": str(candidate_id),
                "ranking": int(ranking),
                "cluster_number": metadata.get("cluster"),
                "city": metadata.get("city"),
                "original_category": metadata.get(
                    "original_category"
                ),
            }
        )

    return records


def log_ranking_round(round_number, rankings):
    """Save a ranking round and allow the interface to continue on failure."""

    session_id = (
        st.session_state.database_session_id
        or ensure_database_session()
    )

    if not session_id:
        return False

    try:
        saved = save_image_rankings(
            session_id,
            build_ranking_records(round_number, rankings),
        )
        if saved:
            update_session_status(
                session_id,
                f"image_round_{round_number}_completed",
            )
            st.session_state.database_last_error = None
        return saved
    except Exception as error:
        record_database_error(
            f"Saving image round {round_number}",
            error,
        )
        return False


# --------------------------------------------------
# Preference-vector functions
# --------------------------------------------------

RANK_TO_WEIGHT = {
    1: 1.00,
    2: 0.45,
    3: 0.15,
    4: 0.00,
}

# CLIP cosine similarities above this value normally
# represent the same scene, viewpoint or a very close visual.
NEAR_DUPLICATE_THRESHOLD = 0.94

# Balance personalization with variety during Round 3.
ADAPTIVE_RELEVANCE_WEIGHT = 0.75
ADAPTIVE_DIVERSITY_WEIGHT = 0.25


def normalize_vector(vector):
    magnitude = np.linalg.norm(
        vector
    )

    if magnitude == 0:
        raise ValueError(
            "A zero-length preference vector "
            "cannot be normalized."
        )

    return vector / magnitude


def calculate_round_vector(
    round_number,
    rankings,
):
    round_images = (
        selection_manifest[
            selection_manifest["round"]
            == round_number
        ]
        .sort_values("display_order")
    )

    vectors = []
    weights = []

    for _, image_record in (
        round_images.iterrows()
    ):
        image_id = image_record[
            "image_id"
        ]

        rank = int(
            rankings[image_id]
        )

        weight = RANK_TO_WEIGHT[
            rank
        ]

        embedding_index = int(
            image_record[
                "embedding_array_index"
            ]
        )

        vectors.append(
            selection_embeddings[
                embedding_index
            ]
        )

        weights.append(
            weight
        )

    vectors = np.asarray(
        vectors,
        dtype=float,
    )

    weights = np.asarray(
        weights,
        dtype=float,
    )

    weighted_average = np.average(
        vectors,
        axis=0,
        weights=weights,
    )

    return normalize_vector(
        weighted_average
    )


def calculate_cosine_similarities(
    preference_vector,
):
    embedding_norms = np.linalg.norm(
        selection_embeddings,
        axis=1,
        keepdims=True,
    )

    safe_norms = np.where(
        embedding_norms == 0,
        1,
        embedding_norms,
    )

    normalized_embeddings = (
        selection_embeddings
        / safe_norms
    )

    normalized_preference = (
        normalize_vector(
            preference_vector
        )
    )

    return (
        normalized_embeddings
        @ normalized_preference
    )


def cosine_similarity_to_matrix(
    preference_vector,
    embedding_matrix,
):
    matrix = np.asarray(
        embedding_matrix,
        dtype=float,
    )

    matrix_norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True,
    )

    normalized_matrix = matrix / np.where(
        matrix_norms == 0,
        1,
        matrix_norms,
    )

    return (
        normalized_matrix
        @ normalize_vector(preference_vector)
    )


def normalized_source_filename(filename):
    """
    Return the original image filename after removing a
    generated prefix such as cluster_02_. This allows the
    app to recognize the same image even when its copied
    version was renamed for the interface.
    """
    basename = Path(str(filename)).name

    return re.sub(
        r"^cluster_\d+_",
        "",
        basename,
        flags=re.IGNORECASE,
    ).lower()


def select_adaptive_candidates(
    preliminary_upv,
    number_to_select=4,
):
    """
    Choose personalized Round 3 images while removing
    visually near-duplicate scenes and preserving variety
    across categories, clusters and cities.
    """
    relevance_scores = cosine_similarity_to_matrix(
        preliminary_upv,
        adaptive_embeddings,
    )

    candidates = adaptive_manifest.copy()
    candidates["cosine_similarity"] = relevance_scores

    # Build a set containing all eight images already shown
    # during Rounds 1 and 2. Their interface copies may have
    # cluster prefixes, so normalize the names before matching.
    previously_shown_filenames = {
        normalized_source_filename(asset_path)
        for asset_path in selection_manifest["asset_path"]
    }

    candidate_filename_column = (
        "source_filename"
        if "source_filename" in candidates.columns
        else "display_filename"
    )

    candidates["normalized_source_filename"] = (
        candidates[candidate_filename_column].apply(
            normalized_source_filename
        )
    )

    candidates = candidates[
        ~candidates["normalized_source_filename"].isin(
            previously_shown_filenames
        )
    ].copy()

    # Normalize both embedding matrices so their dot product
    # is cosine similarity. This detects different files that
    # depict essentially the same skyline, street or viewpoint.
    fixed_norms = np.linalg.norm(
        selection_embeddings,
        axis=1,
        keepdims=True,
    )

    normalized_fixed_embeddings = (
        selection_embeddings
        / np.where(
            fixed_norms == 0,
            1,
            fixed_norms,
        )
    )

    adaptive_norms = np.linalg.norm(
        adaptive_embeddings,
        axis=1,
        keepdims=True,
    )

    normalized_adaptive_embeddings = (
        adaptive_embeddings
        / np.where(
            adaptive_norms == 0,
            1,
            adaptive_norms,
        )
    )

    maximum_similarity_to_fixed = (
        normalized_adaptive_embeddings
        @ normalized_fixed_embeddings.T
    ).max(axis=1)

    # Some exact filename duplicates may already have been
    # removed from ``candidates``. Use each remaining row's
    # original adaptive embedding index instead of assigning
    # the full unfiltered 48-value array to a shorter frame.
    candidate_embedding_indices = (
        candidates["adaptive_array_index"]
        .astype(int)
        .to_numpy()
    )

    candidates["similarity_to_fixed_rounds"] = (
        maximum_similarity_to_fixed[
            candidate_embedding_indices
        ]
    )

    candidates = candidates[
        candidates["similarity_to_fixed_rounds"]
        < NEAR_DUPLICATE_THRESHOLD
    ].copy()

    if len(candidates) < number_to_select:
        raise ValueError(
            "Fewer than four visually distinct adaptive "
            "images remain. Rebuild the adaptive pool with "
            "additional candidates."
        )

    candidates = candidates.sort_values(
        "cosine_similarity",
        ascending=False,
    ).reset_index(drop=True)

    selected_rows = []
    selected_ids = set()

    def candidate_text(candidate, column):
        value = str(candidate.get(column, ""))

        if value.lower() == "nan":
            return ""

        return value

    def choose_next_candidate(
        require_new_category,
        require_new_cluster,
        require_new_city,
        duplicate_threshold,
    ):
        best_candidate = None
        best_selection_score = None

        selected_categories = {
            candidate_text(row, "original_category")
            for row in selected_rows
        }

        selected_clusters = {
            candidate_text(row, "cluster")
            for row in selected_rows
        }

        selected_cities = {
            candidate_text(row, "city")
            for row in selected_rows
        }

        for _, candidate in candidates.iterrows():
            candidate_id = int(candidate["candidate_id"])

            if candidate_id in selected_ids:
                continue

            category = candidate_text(
                candidate,
                "original_category",
            )
            cluster = candidate_text(candidate, "cluster")
            city = candidate_text(candidate, "city")

            if (
                require_new_category
                and category
                and category in selected_categories
            ):
                continue

            if (
                require_new_cluster
                and cluster
                and cluster in selected_clusters
            ):
                continue

            if (
                require_new_city
                and city
                and city in selected_cities
            ):
                continue

            array_index = int(
                candidate["adaptive_array_index"]
            )

            if selected_rows:
                selected_array_indices = [
                    int(row["adaptive_array_index"])
                    for row in selected_rows
                ]

                similarities_to_selected = (
                    normalized_adaptive_embeddings[array_index]
                    @ normalized_adaptive_embeddings[
                        selected_array_indices
                    ].T
                )

                redundancy = float(
                    np.max(similarities_to_selected)
                )
            else:
                redundancy = 0.0

            if redundancy >= duplicate_threshold:
                continue

            relevance = float(
                candidate["cosine_similarity"]
            )

            selection_score = (
                ADAPTIVE_RELEVANCE_WEIGHT * relevance
                - ADAPTIVE_DIVERSITY_WEIGHT * redundancy
            )

            if (
                best_selection_score is None
                or selection_score > best_selection_score
            ):
                best_selection_score = selection_score
                best_candidate = candidate

        if best_candidate is None:
            return False

        selected_rows.append(best_candidate)
        selected_ids.add(
            int(best_candidate["candidate_id"])
        )

        return True

    # Select one image at a time. Begin with strict diversity,
    # then relax category/cluster rules only when necessary.
    while len(selected_rows) < number_to_select:
        selected = choose_next_candidate(
            require_new_category=True,
            require_new_cluster=True,
            require_new_city=True,
            duplicate_threshold=NEAR_DUPLICATE_THRESHOLD,
        )

        if not selected:
            selected = choose_next_candidate(
                require_new_category=True,
                require_new_cluster=False,
                require_new_city=True,
                duplicate_threshold=NEAR_DUPLICATE_THRESHOLD,
            )

        if not selected:
            selected = choose_next_candidate(
                require_new_category=False,
                require_new_cluster=False,
                require_new_city=True,
                duplicate_threshold=NEAR_DUPLICATE_THRESHOLD,
            )

        if not selected:
            selected = choose_next_candidate(
                require_new_category=False,
                require_new_cluster=False,
                require_new_city=False,
                duplicate_threshold=0.97,
            )

        if not selected:
            raise ValueError(
                "The adaptive pool does not contain four "
                "sufficiently distinct images. Rebuild it "
                "with more candidates per cluster."
            )

    return [
        int(row["candidate_id"])
        for row in selected_rows
    ]


def calculate_adaptive_round_vector(rankings):
    selected_ids = (
        st.session_state.adaptive_candidate_ids
    )

    vectors = []
    weights = []

    for candidate_id in selected_ids:
        record = adaptive_manifest[
            adaptive_manifest["candidate_id"]
            == candidate_id
        ].iloc[0]

        rank = int(
            rankings[str(candidate_id)]
        )

        array_index = int(
            record["adaptive_array_index"]
        )

        vectors.append(
            adaptive_embeddings[array_index]
        )
        weights.append(
            RANK_TO_WEIGHT[rank]
        )

    weighted_average = np.average(
        np.asarray(vectors, dtype=float),
        axis=0,
        weights=np.asarray(weights, dtype=float),
    )

    return normalize_vector(weighted_average)


def normalize_destination_text(value):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower(),
    ).strip("_")


def find_destination_image(destination):
    """Find an existing project image for a destination without new APIs."""

    destination_name = str(
        destination.get("destination_name", "")
    )
    city_name = destination_name.split(",")[0].strip()
    city_key = str(
        destination.get(
            "city_key",
            normalize_destination_text(destination_name),
        )
    )

    search_values = {
        normalize_destination_text(city_name),
        normalize_destination_text(city_key),
        normalize_destination_text(destination_name),
    }

    manifest_options = [
        (adaptive_manifest, ["image_path", "asset_path"]),
        (selection_manifest, ["asset_path", "image_path"]),
    ]

    preferred_categories = {
        "landmarks": 0,
        "skyline_waterfront": 1,
        "architecture": 2,
        "streets": 3,
        "nature_parks": 4,
        "local_life": 5,
        "night": 6,
        "food_markets": 7,
    }

    for manifest, path_columns in manifest_options:
        if manifest is None or manifest.empty:
            continue

        matching_rows = []

        for _, record in manifest.iterrows():
            searchable_parts = []

            for column in (
                "city_key",
                "city",
                "destination_name",
                "label",
                "image_path",
                "asset_path",
            ):
                if column in manifest.columns:
                    searchable_parts.append(
                        normalize_destination_text(record.get(column, ""))
                    )

            searchable_text = "_".join(searchable_parts)

            if any(
                value and value in searchable_text
                for value in search_values
            ):
                category = normalize_destination_text(
                    record.get(
                        "original_category",
                        record.get("category", ""),
                    )
                )
                matching_rows.append(
                    (
                        preferred_categories.get(category, 99),
                        record,
                    )
                )

        for _, record in sorted(
            matching_rows,
            key=lambda item: item[0],
        ):
            for path_column in path_columns:
                path_value = record.get(path_column)
                if pd.isna(path_value) or not str(path_value).strip():
                    continue

                image_path = PROJECT_ROOT / str(path_value)
                if image_path.exists():
                    return image_path

    return None


DESTINATION_VISUALS = {
    "amsterdam_netherlands": ("🇳🇱", "Canals & Museum District"),
    "athens_greece": ("🇬🇷", "The Acropolis"),
    "barcelona_spain": ("🇪🇸", "Sagrada Família"),
    "berlin_germany": ("🇩🇪", "Brandenburg Gate"),
    "budapest_hungary": ("🇭🇺", "Parliament on the Danube"),
    "copenhagen_denmark": ("🇩🇰", "Nyhavn Waterfront"),
    "dublin_ireland": ("🇮🇪", "Trinity College & Temple Bar"),
    "edinburgh_scotland": ("🏴", "Edinburgh Castle"),
    "interlaken_switzerland": ("🇨🇭", "The Swiss Alps"),
    "istanbul_turkey": ("🇹🇷", "Hagia Sophia & the Bosphorus"),
    "lisbon_portugal": ("🇵🇹", "Belém Tower & Yellow Trams"),
    "london_united_kingdom": ("🇬🇧", "Big Ben & the Thames"),
    "madrid_spain": ("🇪🇸", "Royal Palace of Madrid"),
    "paris_france": ("🇫🇷", "The Eiffel Tower"),
    "prague_czech_republic": ("🇨🇿", "Charles Bridge"),
    "reykjavik_iceland": ("🇮🇸", "Hallgrímskirkja & Northern Lights"),
    "rome_italy": ("🇮🇹", "The Colosseum"),
    "santorini_greece": ("🇬🇷", "The Caldera & Blue Domes"),
    "venice_italy": ("🇮🇹", "The Grand Canal"),
    "vienna_austria": ("🇦🇹", "Schönbrunn Palace"),
}


def destination_visual_details(destination):
    city_key = normalize_destination_text(
        destination.get("city_key", "")
    )
    destination_name = str(
        destination.get("destination_name", "Destination")
    )
    city_name = destination_name.split(",")[0].strip()

    flag, landmark = DESTINATION_VISUALS.get(
        city_key,
        ("🌍", "A new culture to discover"),
    )

    return city_name, flag, landmark


def render_destination_visual(destination):
    city_name, flag, landmark = destination_visual_details(
        destination
    )

    st.markdown(
        f"""
        <div class="destination-visual">
            <div class="destination-flag">{flag}</div>
            <div class="destination-city">{city_name}</div>
            <div class="destination-landmark">{landmark}</div>
            <div class="destination-invitation">GO EXPERIENCE IT</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# Interface styling
# --------------------------------------------------

st.markdown(
    """
    <style>
    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: Inter, -apple-system, BlinkMacSystemFont,
            "Segoe UI", sans-serif;
    }

    .main .block-container {
        max-width: 1280px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3 {
        font-family: "Aptos Display", "Segoe UI", sans-serif;
        letter-spacing: -0.025em;
        line-height: 1.15;
    }

    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        line-height: 1.6;
    }

    .main-title {
        font-size: clamp(2.4rem, 5vw, 4.25rem);
        font-weight: 800;
        letter-spacing: -0.055em;
        line-height: 1.02;
        margin-bottom: 0.25rem;
        background: linear-gradient(90deg, #f8fafc, #5eead4 58%, #93c5fd);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin-bottom: 0.8rem;
    }

    .brand-mark {
        width: 62px;
        height: 62px;
        display: grid;
        place-items: center;
        border-radius: 18px;
        background: linear-gradient(145deg, #0f766e, #2563eb);
        box-shadow: 0 14px 30px rgba(37, 99, 235, 0.28);
        flex: 0 0 auto;
    }

    .brand-mark svg {
        width: 38px;
        height: 38px;
    }

    .brand-name {
        color: #f8fafc;
        font-size: clamp(2.35rem, 4.5vw, 4rem);
        font-weight: 850;
        letter-spacing: -0.06em;
        line-height: 0.95;
    }

    .brand-slogan {
        color: #5eead4;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.18em;
        margin-top: 0.55rem;
    }

    .subtitle {
        color: #cbd5e1;
        font-size: 1.18rem;
        line-height: 1.65;
        max-width: 780px;
        margin: 0.65rem 0 0.35rem 0;
    }

    .creator-credit {
        color: #94a3b8;
        font-size: 0.95rem;
        font-weight: 500;
        margin-bottom: 1.5rem;
    }

    .stage-box {
        background-color: rgba(59, 130, 246, 0.12);
        border: 1px solid rgba(96, 165, 250, 0.55);
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1.5rem;
        color: var(--text-color);
    }

    .stage-box strong {
        color: var(--text-color);
    }

    .summary-box {
        background: linear-gradient(
            135deg,
            rgba(15, 118, 110, 0.16),
            rgba(59, 130, 246, 0.12)
        );
        border: 1px solid rgba(45, 212, 191, 0.35);
        border-radius: 10px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        color: var(--text-color);
    }

    .route-banner {
        background: linear-gradient(
            100deg,
            rgba(13, 148, 136, 0.22),
            rgba(37, 99, 235, 0.18)
        );
        border: 1px solid rgba(94, 234, 212, 0.4);
        border-radius: 16px;
        padding: 1.15rem 1.35rem;
        margin: 0.75rem 0 1.25rem 0;
        color: var(--text-color);
    }

    .route-banner .route-label {
        color: #94a3b8;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }

    .route-banner .route-cities {
        font-size: 1.35rem;
        font-weight: 750;
        line-height: 1.5;
    }

    .source-chip {
        display: inline-block;
        border-radius: 999px;
        padding: 0.25rem 0.65rem;
        margin: 0.1rem 0.25rem 0.1rem 0;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(59, 130, 246, 0.16);
        border: 1px solid rgba(96, 165, 250, 0.4);
        color: var(--text-color);
    }

    .travel-manifesto {
        background: linear-gradient(
            115deg,
            rgba(15, 118, 110, 0.3),
            rgba(37, 99, 235, 0.2),
            rgba(249, 115, 22, 0.14)
        );
        border: 1px solid rgba(94, 234, 212, 0.3);
        border-radius: 18px;
        padding: 1.05rem 1.25rem;
        margin: 1.25rem 0 1.5rem 0;
        color: #e2e8f0;
        font-size: 1.02rem;
    }

    .travel-manifesto strong {
        color: #5eead4;
    }

    .destination-visual {
        min-height: 220px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        border-radius: 16px;
        padding: 1rem;
        background:
            radial-gradient(circle at 20% 15%, rgba(94, 234, 212, 0.25), transparent 35%),
            radial-gradient(circle at 85% 85%, rgba(249, 115, 22, 0.18), transparent 36%),
            linear-gradient(145deg, #0f172a, #172554);
        border: 1px solid rgba(148, 163, 184, 0.28);
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.2);
    }

    .destination-flag {
        font-size: 4rem;
        line-height: 1;
        filter: drop-shadow(0 8px 12px rgba(0, 0, 0, 0.28));
    }

    .destination-city {
        margin-top: 0.75rem;
        color: #f8fafc;
        font-size: 1.25rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }

    .destination-landmark {
        color: #cbd5e1;
        font-size: 0.88rem;
        margin-top: 0.25rem;
    }

    .destination-invitation {
        color: #5eead4;
        font-size: 0.65rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        margin-top: 0.75rem;
    }

    div.stButton > button[kind="primary"] {
        border: 0;
        color: white;
        font-weight: 750;
        background: linear-gradient(90deg, #0f766e, #2563eb);
        box-shadow: 0 8px 22px rgba(37, 99, 235, 0.2);
    }

    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #14b8a6, #3b82f6);
        transform: translateY(-1px);
    }

    [data-testid="stMetricValue"] {
        font-weight: 760;
        letter-spacing: -0.035em;
    }

    .progress-step {
        display: grid;
        grid-template-columns: 32px 1fr;
        gap: 0.65rem;
        align-items: center;
        position: relative;
        padding: 0.32rem 0;
        color: #64748b;
    }

    .progress-step:not(:last-child)::after {
        content: "";
        position: absolute;
        left: 15px;
        top: 36px;
        width: 2px;
        height: 10px;
        background: #334155;
    }

    .progress-marker {
        width: 30px;
        height: 30px;
        display: grid;
        place-items: center;
        border-radius: 50%;
        border: 1px solid #475569;
        background: #111827;
        color: #94a3b8;
        font-size: 0.78rem;
        font-weight: 800;
    }

    .progress-label {
        font-size: 0.84rem;
        font-weight: 650;
        line-height: 1.2;
    }

    .progress-step.completed {
        color: #99f6e4;
    }

    .progress-step.completed .progress-marker {
        border-color: #0f766e;
        background: rgba(15, 118, 110, 0.28);
        color: #5eead4;
    }

    .progress-step.current {
        color: #f8fafc;
    }

    .progress-step.current .progress-marker {
        border-color: #60a5fa;
        background: linear-gradient(145deg, #0f766e, #2563eb);
        color: white;
        box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.12);
    }

    div[data-testid="stImage"] img {
        height: 240px;
        object-fit: cover;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    """
    <div class="brand-lockup">
        <div class="brand-mark" aria-label="EuroMizer globe logo">
            <svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                <circle cx="32" cy="32" r="23" stroke="white" stroke-width="3"/>
                <path d="M9 32H55M32 9C39 16 42 23 42 32C42 41 39 48 32 55M32 9C25 16 22 23 22 32C22 41 25 48 32 55" stroke="white" stroke-width="3" stroke-linecap="round"/>
                <path d="M15 20C25 24 39 24 49 20M15 44C25 40 39 40 49 44" stroke="white" stroke-width="2.5" stroke-linecap="round" opacity="0.85"/>
            </svg>
        </div>
        <div>
            <div class="brand-name">EuroMizer</div>
            <div class="brand-slogan">GO EXPERIENCE IT</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "A visual-first European travel planner that turns what inspires "
    "you into destinations, an optimized route and a transparent budget."
    "</div>",
    unsafe_allow_html=True,
)

if st.session_state.stage == 1:
    st.markdown(
        """
        <div class="travel-manifesto">
            <strong>Your world is bigger than your feed.</strong>
            Discover cities through the architecture, food, landscapes,
            streets and cultures that genuinely move you—then turn those
            instincts into a trip you can understand and afford.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="creator-credit">'
        "Created by Dominic Mauro, Data Analytics Student "
        "at Seton Hill University"
        "</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

progress_labels = {
    1: "Traveler Profile",
    2: "Image Round 1",
    3: "Image Round 2",
    4: "Adaptive Round 3",
    5: "Preference Profile",
    6: "Destination Recommendations",
    7: "Trip Itinerary",
}

with st.sidebar:
    st.markdown("### Trip-building progress")

    for stage_number, stage_label in (
        progress_labels.items()
    ):
        if st.session_state.stage > stage_number:
            step_state = "completed"
        elif st.session_state.stage == stage_number:
            step_state = "current"
        else:
            step_state = "upcoming"

        st.markdown(
            f"""
            <div class="progress-step {step_state}">
                <div class="progress-marker">{stage_number}</div>
                <div class="progress-label">{stage_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    progress_value = (
        st.session_state.stage / 7
    )

    st.caption(
        f"Step {st.session_state.stage} of 7 · "
        f"{progress_value * 100:.0f}% complete"
    )

    st.divider()

    if st.session_state.database_session_id:
        st.caption(
            "Your responses are saved anonymously for "
            "capstone evaluation."
        )
    elif st.session_state.database_last_error:
        st.warning("Database logging is currently unavailable.")

    if st.session_state.database_last_error:
        with st.expander("Logging details"):
            st.code(st.session_state.database_last_error)

    st.divider()

    if st.button(
        "Start Over",
        use_container_width=True,
    ):
        reset_application()


# --------------------------------------------------
# Reusable image-ranking interface
# --------------------------------------------------

def display_ranking_round(
    round_number,
    saved_rankings,
    submit_label,
):
    round_images = (
        selection_manifest[
            selection_manifest["round"]
            == round_number
        ]
        .sort_values("display_order")
    )

    st.write(
        "Rank all four images from "
        "**1 (most appealing)** to "
        "**4 (least appealing)**."
    )

    st.caption(
        "Use each ranking exactly once. "
        "Choose based on the experience or "
        "atmosphere you would most enjoy."
    )

    rankings = {}

    with st.form(
        f"round_{round_number}_form"
    ):
        columns = st.columns(4)

        for column, (_, image_record) in zip(
            columns,
            round_images.iterrows(),
        ):
            image_id = image_record[
                "image_id"
            ]

            asset_path = (
                PROJECT_ROOT
                / image_record["asset_path"]
            )

            saved_rank = saved_rankings.get(
                image_id
            )

            ranking_options = [
                "Choose a rank",
                1,
                2,
                3,
                4,
            ]

            if saved_rank in [1, 2, 3, 4]:
                default_index = (
                    ranking_options.index(
                        saved_rank
                    )
                )
            else:
                default_index = 0

            with column:
                if asset_path.exists():
                    st.image(
                        str(asset_path),
                        use_container_width=True,
                    )
                else:
                    st.error(
                        "Image file missing:\n"
                        f"{asset_path.name}"
                    )

                st.markdown(
                    f"**{image_record['label']}**"
                )

                rankings[image_id] = (
                    st.selectbox(
                        "Your ranking",
                        options=ranking_options,
                        index=default_index,
                        key=(
                            f"round_{round_number}_"
                            f"{image_id}_ranking"
                        ),
                    )
                )

        submitted = (
            st.form_submit_button(
                submit_label,
                type="primary",
                use_container_width=True,
            )
        )

    if submitted:
        selected_values = list(
            rankings.values()
        )

        if "Choose a rank" in selected_values:
            st.error(
                "Please rank all four images."
            )

            return None

        integer_rankings = {
            image_id: int(rank)
            for image_id, rank
            in rankings.items()
        }

        if (
            sorted(
                integer_rankings.values()
            )
            != [1, 2, 3, 4]
        ):
            st.error(
                "Each ranking must be used "
                "exactly once. Your rankings "
                "must include 1, 2, 3 and 4."
            )

            return None

        return integer_rankings

    return None


def display_adaptive_ranking_round():
    selected_ids = (
        st.session_state.adaptive_candidate_ids
    )

    selected_images = (
        adaptive_manifest[
            adaptive_manifest["candidate_id"]
            .isin(selected_ids)
        ]
        .set_index("candidate_id")
        .loc[selected_ids]
        .reset_index()
    )

    st.write(
        "These images were selected automatically based "
        "on your rankings in the first two rounds."
    )

    st.write(
        "Rank them from **1 (most appealing)** to "
        "**4 (least appealing)**."
    )

    st.caption(
        "Use each ranking exactly once. This round "
        "refines your final travel preference vector."
    )

    rankings = {}

    with st.form("adaptive_round_3_form"):
        selected_records = list(
            selected_images.iterrows()
        )

        for row_start in range(
            0,
            len(selected_records),
            2,
        ):
            columns = st.columns(2)

            for column, (
                display_index,
                (_, record),
            ) in zip(
                columns,
                enumerate(
                    selected_records[
                        row_start:row_start + 2
                    ],
                    start=row_start,
                ),
            ):
                candidate_id = int(
                    record["candidate_id"]
                )
                ranking_key = str(candidate_id)
                asset_path = (
                    PROJECT_ROOT
                    / record["image_path"]
                )

                saved_rank = (
                    st.session_state.round_3_rankings.get(
                        ranking_key
                    )
                )

                options = [
                    "Choose a rank",
                    1,
                    2,
                    3,
                    4,
                ]

                default_index = (
                    options.index(saved_rank)
                    if saved_rank in [1, 2, 3, 4]
                    else 0
                )

                with column:
                    if asset_path.exists():
                        st.image(
                            str(asset_path),
                            use_container_width=True,
                        )
                    else:
                        st.error(
                            "Image file missing:\n"
                            f"{asset_path.name}"
                        )

                    option_letter = chr(
                        ord("A") + display_index
                    )

                    st.markdown(
                        f"**Option {option_letter}**"
                    )

                    st.caption(
                        "Rank the visual atmosphere; "
                        "the destination is hidden."
                    )

                    rankings[ranking_key] = st.selectbox(
                        "Your ranking",
                        options=options,
                        index=default_index,
                        key=(
                            "round_3_"
                            f"{candidate_id}_ranking"
                        ),
                    )

        submitted = st.form_submit_button(
            "Create My Final Preference Profile",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return None

    selected_values = list(rankings.values())

    if "Choose a rank" in selected_values:
        st.error("Please rank all four images.")
        return None

    integer_rankings = {
        candidate_id: int(rank)
        for candidate_id, rank in rankings.items()
    }

    if sorted(integer_rankings.values()) != [1, 2, 3, 4]:
        st.error(
            "Each ranking must be used exactly once. "
            "Your rankings must include 1, 2, 3 and 4."
        )
        return None

    return integer_rankings


# --------------------------------------------------
# Stage 1: Traveler profile
# --------------------------------------------------

if st.session_state.stage == 1:
    st.markdown(
        """
        <div class="stage-box">
        <strong>Stage 1:</strong>
        Tell us about your trip. These answers will
        later be combined with your image preferences
        and live pricing.
        </div>
        """,
        unsafe_allow_html=True,
    )

    saved_profile = (
        st.session_state.traveler_profile
    )

    default_start = (
        date.today()
        + timedelta(days=60)
    )

    default_end = (
        default_start
        + timedelta(days=7)
    )

    if saved_profile.get("start_date"):
        default_start = date.fromisoformat(
            saved_profile["start_date"]
        )

    if saved_profile.get("end_date"):
        default_end = date.fromisoformat(
            saved_profile["end_date"]
        )

    with st.form(
        "traveler_profile_form"
    ):
        left_column, right_column = (
            st.columns(2)
        )

        with left_column:
            traveler_name = st.text_input(
                "Your name",
                value=saved_profile.get(
                    "traveler_name",
                    "",
                ),
                placeholder="Dominic",
            )

            departure_airport = st.text_input(
                "Departure airport",
                value=saved_profile.get(
                    "departure_airport",
                    "PIT",
                ),
                placeholder="PIT",
            )

            total_budget = st.number_input(
                "Total trip budget",
                min_value=500,
                max_value=50000,
                value=saved_profile.get(
                    "total_budget",
                    4000,
                ),
                step=100,
            )

            number_of_travelers = (
                st.number_input(
                    "Number of travelers",
                    min_value=1,
                    max_value=10,
                    value=saved_profile.get(
                        "number_of_travelers",
                        2,
                    ),
                    step=1,
                )
            )

            cabin_options = [
                "Economy",
                "Business",
                "First",
            ]

            saved_cabin_preference = saved_profile.get(
                "cabin_preference",
                "Economy",
            )

            if saved_cabin_preference not in cabin_options:
                saved_cabin_preference = "Economy"

            cabin_preference = st.selectbox(
                "Cabin preference",
                options=cabin_options,
                index=cabin_options.index(
                    saved_cabin_preference
                ),
                help=(
                    "RouteStack requires the traveler to select "
                    "Economy, Business or First before searching."
                ),
            )

            lodging_options = [
                "Hostel / lowest cost",
                "Budget hotel",
                "Moderate hotel",
            ]

            saved_lodging_preference = saved_profile.get(
                "lodging_preference",
                "Hostel / lowest cost",
            )

            if saved_lodging_preference not in lodging_options:
                saved_lodging_preference = "Hostel / lowest cost"

            lodging_preference = st.selectbox(
                "Lodging preference",
                options=lodging_options,
                index=lodging_options.index(
                    saved_lodging_preference
                ),
                help=(
                    "This controls estimated lodging when live "
                    "RouteStack hotel inventory is unavailable."
                ),
            )

        with right_column:
            travel_dates = st.date_input(
                "Travel dates",
                value=(
                    default_start,
                    default_end,
                ),
                min_value=date.today(),
            )

            travel_pace = (
                st.select_slider(
                    "Preferred travel pace",
                    options=[
                        "Relaxed",
                        "Balanced",
                        "Fast-paced",
                    ],
                    value=saved_profile.get(
                        "travel_pace",
                        "Balanced",
                    ),
                )
            )

            destination_count_options = [
                "Let the system decide",
                "1",
                "2",
                "3",
                "4",
                "5",
                "6",
            ]

            saved_destination_count = (
                str(
                    saved_profile.get(
                        "desired_destination_count",
                        "Let the system decide",
                    )
                )
            )

            if (
                saved_destination_count
                not in destination_count_options
            ):
                saved_destination_count = (
                    "Let the system decide"
                )

            desired_destination_count = st.selectbox(
                "How many destinations would you like to visit?",
                options=destination_count_options,
                index=destination_count_options.index(
                    saved_destination_count
                ),
                help=(
                    "The app will verify that your selection "
                    "is realistic for your dates and travel pace."
                ),
            )

            must_visit_city = st.text_input(
                "Must-visit city, if any",
                value=saved_profile.get(
                    "must_visit_city",
                    "",
                ),
                placeholder="London, Paris or Rome",
            )

            experience_types = (
                st.multiselect(
                    "Experiences that interest you",
                    options=[
                        "Historic architecture",
                        "Food and markets",
                        "Famous landmarks",
                        "Local culture",
                        "Nature and parks",
                        "Nightlife",
                        "Waterfront views",
                        "Walkable streets",
                        "Museums and art",
                        "Relaxation",
                    ],
                    default=saved_profile.get(
                        "experience_types",
                        [],
                    ),
                )
            )

        notes = st.text_area(
            "Anything else that matters?",
            value=saved_profile.get(
                "notes",
                "",
            ),
            placeholder=(
                "Examples: include a soccer match, "
                "prioritize Christmas markets or "
                "avoid long train rides."
            ),
        )

        submitted = (
            st.form_submit_button(
                "Continue to Image Round 1",
                type="primary",
                use_container_width=True,
            )
        )

    if submitted:
        errors = []

        if not traveler_name.strip():
            errors.append(
                "Please enter your name."
            )

        if not departure_airport.strip():
            errors.append(
                "Please enter a departure airport."
            )

        if (
            not isinstance(
                travel_dates,
                tuple,
            )
            or len(travel_dates) != 2
        ):
            errors.append(
                "Please select both travel dates."
            )

        if errors:
            for error in errors:
                st.error(error)

        else:
            start_date, end_date = (
                travel_dates
            )

            trip_length = (
                end_date - start_date
            ).days

            if trip_length < 1:
                st.error(
                    "The return date must be "
                    "after the departure date."
                )

            else:
                try:
                    date_information = (
                        calculate_available_destination_nights(
                            start_date=start_date,
                            end_date=end_date,
                            arrival_offset_days=1,
                        )
                    )

                    determine_destination_count(
                        requested_destination_count=(
                            desired_destination_count
                        ),
                        travel_pace=travel_pace,
                        available_nights=(
                            date_information[
                                "available_destination_nights"
                            ]
                        ),
                        available_recommendations=20,
                    )

                    if len(
                        departure_airport.strip()
                    ) != 3:
                        raise ValueError(
                            "Please enter a valid three-letter "
                            "departure airport code, such as PIT."
                        )

                except ValueError as error:
                    st.error(str(error))
                    st.stop()

                st.session_state[
                    "traveler_profile"
                ] = {
                    "traveler_name":
                        traveler_name.strip(),
                    "departure_airport":
                        departure_airport
                        .strip()
                        .upper(),
                    "total_budget":
                        int(total_budget),
                    "number_of_travelers":
                        int(number_of_travelers),
                    "cabin_preference":
                        cabin_preference,
                    "lodging_preference":
                        lodging_preference,
                    "start_date":
                        start_date.isoformat(),
                    "end_date":
                        end_date.isoformat(),
                    "trip_length":
                        trip_length,
                    "travel_pace":
                        travel_pace,
                    "desired_destination_count":
                        desired_destination_count,
                    "must_visit_city":
                        must_visit_city.strip(),
                    "experience_types":
                        experience_types,
                    "notes":
                        notes.strip(),
                }

                st.session_state.recommendations_saved = False
                st.session_state.itinerary_saved = False
                st.session_state.feedback_saved = False

                # Create one anonymous database session now.
                # A database outage never blocks the traveler.
                ensure_database_session()

                st.session_state[
                    "mock_pricing_results"
                ] = None

                st.session_state[
                    "itinerary_pricing_result"
                ] = None

                st.session_state[
                    "itinerary_approved"
                ] = False

                move_to_stage(2)


# --------------------------------------------------
# Stage 2: Image Round 1
# --------------------------------------------------

elif st.session_state.stage == 2:
    st.markdown(
        """
        <div class="stage-box">
        <strong>Image Round 1:</strong>
        Rank four broad travel experiences.
        </div>
        """,
        unsafe_allow_html=True,
    )

    round_1_results = (
        display_ranking_round(
            round_number=1,
            saved_rankings=(
                st.session_state[
                    "round_1_rankings"
                ]
            ),
            submit_label=(
                "Save Rankings and "
                "Continue to Round 2"
            ),
        )
    )

    if round_1_results is not None:
        st.session_state[
            "round_1_rankings"
        ] = round_1_results

        st.session_state[
            "round_1_vector"
        ] = calculate_round_vector(
            1,
            round_1_results,
        )

        log_ranking_round(1, round_1_results)

        move_to_stage(3)

    if st.button(
        "Back to Traveler Profile"
    ):
        move_to_stage(1)


# --------------------------------------------------
# Stage 3: Image Round 2
# --------------------------------------------------

elif st.session_state.stage == 3:
    st.markdown(
        """
        <div class="stage-box">
        <strong>Image Round 2:</strong>
        Refine the types of atmosphere and city
        experiences that interest you.
        </div>
        """,
        unsafe_allow_html=True,
    )

    round_2_results = (
        display_ranking_round(
            round_number=2,
            saved_rankings=(
                st.session_state[
                    "round_2_rankings"
                ]
            ),
            submit_label=(
                "Calculate My Preference Profile"
            ),
        )
    )

    if round_2_results is not None:
        st.session_state[
            "round_2_rankings"
        ] = round_2_results

        round_2_vector = (
            calculate_round_vector(
                2,
                round_2_results,
            )
        )

        st.session_state[
            "round_2_vector"
        ] = round_2_vector

        round_1_vector = np.asarray(
            st.session_state[
                "round_1_vector"
            ]
        )

        preliminary_upv = (
            0.50 * round_1_vector
            + 0.50 * round_2_vector
        )

        st.session_state[
            "preliminary_upv"
        ] = normalize_vector(
            preliminary_upv
        )

        st.session_state[
            "adaptive_candidate_ids"
        ] = select_adaptive_candidates(
            st.session_state[
                "preliminary_upv"
            ]
        )

        st.session_state[
            "round_3_rankings"
        ] = {}

        st.session_state[
            "round_3_vector"
        ] = None

        st.session_state[
            "final_upv"
        ] = None

        st.session_state.recommendations_saved = False
        st.session_state.itinerary_saved = False
        st.session_state.itinerary_pricing_result = None

        log_ranking_round(2, round_2_results)

        move_to_stage(4)

    if st.button(
        "Back to Image Round 1"
    ):
        move_to_stage(2)


# --------------------------------------------------
# Stage 4: Adaptive image round
# --------------------------------------------------

elif st.session_state.stage == 4:
    st.markdown(
        """
        <div class="stage-box">
        <strong>Adaptive Image Round 3:</strong>
        These four images were chosen by comparing your
        preliminary preference vector with the adaptive
        candidate pool.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.adaptive_candidate_ids:
        st.session_state.adaptive_candidate_ids = (
            select_adaptive_candidates(
                np.asarray(
                    st.session_state.preliminary_upv
                )
            )
        )

    round_3_results = (
        display_adaptive_ranking_round()
    )

    if round_3_results is not None:
        st.session_state.mock_pricing_results = None

        st.session_state.round_3_rankings = (
            round_3_results
        )

        round_3_vector = (
            calculate_adaptive_round_vector(
                round_3_results
            )
        )

        st.session_state.round_3_vector = (
            round_3_vector
        )

        final_upv = (
            0.30
            * np.asarray(
                st.session_state.round_1_vector
            )
            + 0.30
            * np.asarray(
                st.session_state.round_2_vector
            )
            + 0.40
            * round_3_vector
        )

        st.session_state.final_upv = (
            normalize_vector(final_upv)
        )

        st.session_state.recommendations_saved = False
        st.session_state.itinerary_saved = False
        st.session_state.itinerary_pricing_result = None

        log_ranking_round(3, round_3_results)

        move_to_stage(5)

    if st.button("Back to Image Round 2"):
        move_to_stage(3)


# --------------------------------------------------
# Stage 5: Final preference profile
# --------------------------------------------------

elif st.session_state.stage == 5:
    st.markdown(
        """
        <div class="stage-box">
        <strong>Final Preference Profile:</strong>
        Your three image-ranking rounds have been
        combined into your completed User Preference
        Vector (UPV).
        </div>
        """,
        unsafe_allow_html=True,
    )

    final_upv = np.asarray(
        st.session_state.final_upv
    )

    similarities = calculate_cosine_similarities(
        final_upv
    )

    results = selection_manifest[
        [
            "image_id",
            "cluster",
            "label",
            "round",
        ]
    ].copy()

    results["cosine_similarity"] = similarities

    results = results.sort_values(
        "cosine_similarity",
        ascending=False,
    ).reset_index(drop=True)

    st.success(
        "Your final User Preference Vector was "
        "calculated successfully."
    )

    st.subheader("Your strongest visual interests")

    top_columns = st.columns(3)

    for result_number in range(3):
        result = results.iloc[result_number]

        with top_columns[result_number]:
            st.metric(
                label=result["label"],
                value=(
                    f"{result['cosine_similarity']:.3f}"
                ),
            )
            st.caption(
                f"Cluster {result['cluster']}"
            )

    display_results = results[
        [
            "label",
            "cluster",
            "cosine_similarity",
        ]
    ].copy()

    display_results.columns = [
        "Experience",
        "Cluster",
        "Cosine Similarity",
    ]

    with st.expander(
        "Explore the similarity scores behind your profile"
    ):
        st.caption(
            "Cosine similarity measures how closely your final "
            "visual preference vector points toward each original "
            "travel experience. Higher values indicate a closer match."
        )
        st.dataframe(
            display_results,
            hide_index=True,
            use_container_width=True,
        )

    st.info(
        "Next, this final UPV will be compared with "
        "destination vectors. The resulting destination "
        "scores will then be filtered using your dates, "
        "budget, departure airport and must-visit city."
    )

    with st.expander("Technical details"):
        st.write(
            "Final UPV dimensions:",
            len(final_upv),
        )
        st.write(
            "Final UPV vector length:",
            round(
                float(np.linalg.norm(final_upv)),
                6,
            ),
        )
        st.write(
            "Formula: normalize(0.30 × Round 1 + "
            "0.30 × Round 2 + 0.40 × Round 3)"
        )
        st.write(
            "Adaptive candidate IDs:",
            st.session_state.adaptive_candidate_ids,
        )
        st.write(
            "Round 1 rankings:",
            st.session_state.round_1_rankings,
        )
        st.write(
            "Round 2 rankings:",
            st.session_state.round_2_rankings,
        )
        st.write(
            "Round 3 rankings:",
            st.session_state.round_3_rankings,
        )

    back_column, recommendation_column = st.columns(2)

    with back_column:
        if st.button(
            "Back to Adaptive Round 3",
            use_container_width=True,
        ):
            move_to_stage(4)

    with recommendation_column:
        if st.button(
            "View My Destination Recommendations",
            type="primary",
            use_container_width=True,
        ):
            move_to_stage(6)


# --------------------------------------------------
# Stage 6: Destination recommendations
# --------------------------------------------------

elif st.session_state.stage == 6:
    st.markdown(
        """
        <div class="stage-box">
        <strong>Destination Recommendations:</strong>
        Your final visual preference vector, selected
        interests and written travel priorities have been
        compared with all 20 destination profiles.
        </div>
        """,
        unsafe_allow_html=True,
    )

    recommendations, diagnostics = recommend_destinations(
        final_upv=np.asarray(
            st.session_state.final_upv
        ),
        destination_profiles=destination_profiles,
        destination_embeddings=destination_embeddings,
        traveler_profile=(
            st.session_state.traveler_profile
        ),
    )

    traveler_profile = (
        st.session_state.traveler_profile
    )

    if not st.session_state.recommendations_saved:
        recommendation_records = []

        for _, destination in recommendations.iterrows():
            recommendation_records.append(
                {
                    "recommendation_rank": destination[
                        "recommendation_rank"
                    ],
                    "destination": destination[
                        "destination_name"
                    ],
                    "visual_score": destination.get(
                        "visual_score"
                    ),
                    "interest_score": destination.get(
                        "interest_score"
                    ),
                    "must_see_adjustment": (
                        1.0
                        if bool(destination.get("is_must_visit", False))
                        else 0.0
                    ),
                    "budget_adjustment": None,
                    "final_score": (
                        float(destination["match_percentage"])
                        / 100.0
                    ),
                    "score_components": {
                        "context_score": destination.get(
                            "context_score"
                        ),
                        "match_percentage": destination.get(
                            "match_percentage"
                        ),
                        "is_must_visit": bool(
                            destination.get("is_must_visit", False)
                        ),
                    },
                }
            )

        try:
            session_id = (
                st.session_state.database_session_id
                or ensure_database_session()
            )
            if session_id:
                st.session_state.recommendations_saved = (
                    save_recommendations(
                        session_id,
                        recommendation_records,
                    )
                )
                if st.session_state.recommendations_saved:
                    update_session_status(
                        session_id,
                        "recommendations_created",
                    )
                    st.session_state.database_last_error = None
        except Exception as error:
            record_database_error(
                "Saving recommendations",
                error,
            )

    traveler_name = traveler_profile.get(
        "traveler_name",
        "Traveler",
    )

    recommended_count = int(
        diagnostics[
            "recommended_destination_count"
        ]
    )

    st.success(
        f"{traveler_name}, your recommendations are ready."
    )

    metric_columns = st.columns(4)

    with metric_columns[0]:
        st.metric(
            "Trip length",
            f"{diagnostics['trip_length']} days",
        )

    with metric_columns[1]:
        st.metric(
            "Travel pace",
            diagnostics["travel_pace"],
        )

    with metric_columns[2]:
        st.metric(
            "Suggested cities",
            recommended_count,
        )

    with metric_columns[3]:
        st.metric(
            "Typical stay",
            (
                f"{diagnostics['average_nights_per_city']} "
                "nights"
            ),
        )

    must_visit_input = diagnostics.get(
        "must_visit_input",
        "",
    )

    matched_must_visit = diagnostics.get(
        "matched_must_visit_city"
    )

    if must_visit_input:
        if matched_must_visit:
            matched_row = recommendations[
                recommendations["city_key"]
                == matched_must_visit
            ].iloc[0]

            st.info(
                f"Your must-visit request, "
                f"**{must_visit_input}**, was matched to "
                f"**{matched_row['destination_name']}** and "
                "guaranteed a place in the suggested trip."
            )
        else:
            st.warning(
                f"The must-visit entry “{must_visit_input}” "
                "could not be matched to one of the 20 "
                "available destinations."
            )

    detected_context = diagnostics.get(
        "detected_context",
        [],
    )

    if detected_context:
        readable_context = ", ".join(
            item.replace("_", " ").title()
            for item in detected_context
        )

        st.caption(
            "Detected from your additional comments: "
            f"{readable_context}."
        )

    st.subheader("Suggested destinations for this trip")

    suggested_destinations = recommendations.head(
        recommended_count
    )

    for display_position, (_, destination) in enumerate(
        suggested_destinations.iterrows(),
        start=1,
    ):
        with st.container(border=True):
            image_column, title_column, score_column = st.columns(
                [1.25, 3.6, 1]
            )

            with image_column:
                render_destination_visual(destination)

            with title_column:
                must_visit_badge = (
                    " · Must visit"
                    if bool(
                        destination["is_must_visit"]
                    )
                    else ""
                )

                st.markdown(
                    f"### {display_position}. "
                    f"{destination['destination_name']}"
                    f"{must_visit_badge}"
                )

            with score_column:
                st.metric(
                    "Overall match",
                    f"{destination['match_percentage']:.1f}%",
                )

            st.write(
                destination[
                    "recommendation_reason"
                ]
            )

            component_columns = st.columns(3)

            with component_columns[0]:
                st.metric(
                    "Visual match",
                    (
                        f"{destination['visual_score'] * 100:.1f}%"
                    ),
                )

            with component_columns[1]:
                interest_score = destination[
                    "interest_score"
                ]

                st.metric(
                    "Interest match",
                    (
                        "Not used"
                        if pd.isna(interest_score)
                        else f"{interest_score * 100:.1f}%"
                    ),
                )

            with component_columns[2]:
                context_score = destination[
                    "context_score"
                ]

                st.metric(
                    "Comment match",
                    (
                        "Not used"
                        if pd.isna(context_score)
                        else f"{context_score * 100:.1f}%"
                    ),
                )

    st.info(
        "Pricing will be calculated after the coordinated "
        "itinerary is built, using the exact dates and number "
        "of nights assigned to each destination."
    )

    score_table = recommendations[
        [
            "recommendation_rank",
            "destination_name",
            "match_percentage",
            "visual_score",
            "interest_score",
            "context_score",
            "is_must_visit",
        ]
    ].copy()

    score_table["visual_score"] = (
        score_table["visual_score"]
        * 100
    ).round(1)

    score_table["interest_score"] = (
        score_table["interest_score"]
        * 100
    ).round(1)

    score_table["context_score"] = (
        score_table["context_score"]
        * 100
    ).round(1)

    score_table.columns = [
        "Rank",
        "Destination",
        "Overall Match (%)",
        "Visual Match (%)",
        "Interest Match (%)",
        "Comment Match (%)",
        "Must Visit",
    ]

    with st.expander("Explore all 20 destination scores"):
        st.dataframe(
            score_table,
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("How the recommendations were scored"):
        st.write(
            "The standard formula uses 65% visual "
            "similarity, 25% selected-interest match "
            "and 10% comment-context match. If interests "
            "or comments are blank, the active weights "
            "are automatically rebalanced."
        )
        st.write(
            "The must-visit city is treated as a hard "
            "constraint and is placed first rather than "
            "receiving an arbitrary score bonus."
        )
        st.write(
            "Budget, dates, departure airport and traveler "
            "count have been stored but are not applied "
            "until live flight and hotel pricing is added."
        )

    st.info(
        "Continue to build one coordinated itinerary with "
        "exact dates and nights for each destination."
    )

    back_column, itinerary_column = st.columns(2)

    with back_column:
        if st.button(
            "Back to Preference Profile",
            use_container_width=True,
        ):
            move_to_stage(5)

    with itinerary_column:
        if st.button(
            "Build My Trip Itinerary",
            type="primary",
            use_container_width=True,
        ):
            move_to_stage(7)


# --------------------------------------------------
# Stage 7: Exact trip itinerary
# --------------------------------------------------

elif st.session_state.stage == 7:
    st.markdown(
        """
        <div class="stage-box">
        <strong>Trip Itinerary:</strong>
        Your destination recommendations have been converted
        into one coordinated route with exact city dates,
        hotel nights and transportation legs.
        </div>
        """,
        unsafe_allow_html=True,
    )

    recommendations, diagnostics = recommend_destinations(
        final_upv=np.asarray(
            st.session_state.final_upv
        ),
        destination_profiles=destination_profiles,
        destination_embeddings=destination_embeddings,
        traveler_profile=(
            st.session_state.traveler_profile
        ),
    )

    try:
        itinerary, travel_legs, itinerary_summary = (
            build_itinerary(
                recommendations=recommendations,
                traveler_profile=(
                    st.session_state.traveler_profile
                ),
                airport_mappings=airport_mappings,
                arrival_offset_days=1,
            )
        )

    except Exception as error:
        st.error(
            "The itinerary could not be created: "
            f"{error}"
        )

        if st.button(
            "Return to Traveler Profile",
            use_container_width=True,
        ):
            move_to_stage(1)

        st.stop()

    summary_columns = st.columns(4)

    with summary_columns[0]:
        st.metric(
            "Destinations",
            itinerary_summary[
                "destination_count"
            ],
        )

    with summary_columns[1]:
        st.metric(
            "Nights in Europe",
            itinerary_summary[
                "available_destination_nights"
            ],
        )

    with summary_columns[2]:
        st.metric(
            "Travel pace",
            itinerary_summary[
                "travel_pace"
            ],
        )

    with summary_columns[3]:
        st.metric(
            "Internal distance",
            (
                f"{itinerary_summary['estimated_internal_distance_km']:,.0f} km"
            ),
        )

    st.caption(
        "The preliminary schedule assumes the outbound "
        "flight from the United States arrives in Europe "
        "one calendar day after departure. Actual RouteStack "
        "flight times will replace this assumption later."
    )

    st.subheader("Your recommended route")

    route_names = itinerary.sort_values(
        "route_order"
    )["destination_name"].tolist()

    st.markdown(
        f"""
        <div class="route-banner">
            <div class="route-label">Your optimized European route</div>
            <div class="route-cities">{' &nbsp;→&nbsp; '.join(route_names)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for _, destination in (
        itinerary.sort_values(
            "route_order"
        ).iterrows()
    ):
        with st.container(border=True):
            image_column, heading_column, nights_column = st.columns(
                [1.35, 3.4, 1]
            )

            with image_column:
                render_destination_visual(destination)

            with heading_column:
                st.markdown(
                    f"### Stop {int(destination['route_order'])}: "
                    f"{destination['destination_name']}"
                )

                st.write(
                    f"**Arrive:** {destination['arrival_date']}"
                )

                st.write(
                    f"**Depart:** {destination['departure_date']}"
                )

                st.caption(
                    f"Airport: {destination['primary_airport_code']} · "
                    f"Recommendation match: "
                    f"{destination['match_percentage']:.1f}%"
                )

                if bool(destination["is_must_visit"]):
                    st.markdown(
                        "<span class='source-chip'>Priority destination</span>",
                        unsafe_allow_html=True,
                    )

            with nights_column:
                st.metric(
                    "Nights",
                    int(destination["nights"]),
                )

    display_legs = travel_legs.copy()

    leg_columns = [
        "leg_number",
        "leg_type",
        "from_city",
        "from_airport",
        "to_city",
        "to_airport",
        "departure_date",
        "recommended_transport",
    ]

    for column in leg_columns:
        if column not in display_legs.columns:
            display_legs[column] = ""

    display_legs = display_legs[
        leg_columns
    ]

    display_legs.columns = [
        "Leg",
        "Type",
        "From",
        "From Airport",
        "To",
        "To Airport",
        "Date",
        "Suggested Transport",
    ]

    with st.expander("View transportation schedule"):
        st.dataframe(
            display_legs,
            hide_index=True,
            use_container_width=True,
        )

    hotel_schedule = itinerary[
        [
            "route_order",
            "destination_name",
            "hotel_check_in",
            "hotel_check_out",
            "nights",
            "primary_airport_code",
        ]
    ].copy()

    hotel_schedule.columns = [
        "Stop",
        "Destination",
        "Check In",
        "Check Out",
        "Nights",
        "Airport",
    ]

    with st.expander("View lodging schedule"):
        st.dataframe(
            hotel_schedule,
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("How this itinerary was created"):
        st.write(
            "The system selected the requested number of "
            "highest-ranked destinations, guaranteed the "
            "must-visit destination, tested possible city "
            "orders to reduce geographic backtracking, and "
            "allocated nights using the travel pace and "
            "destination recommendation scores."
        )

        st.write(
            "RouteStack will later price the international "
            "legs, inter-city transportation and each hotel "
            "using the exact dates shown above."
        )

    st.subheader("Trip cost preview")

    pricing_mode = str(
        st.secrets.get("ROUTESTACK_MODE", "sandbox")
    ).strip().lower()

    if pricing_mode not in {"sandbox", "live"}:
        pricing_mode = "sandbox"

    destination_count = len(itinerary)
    expected_searches = len(travel_legs) + destination_count

    st.info(
        "EuroMizer will check flights and lodging for the exact "
        "route, dates and number of nights shown above. Prices are "
        "planning estimates and may change before booking."
    )

    if destination_count >= 3:
        st.warning(
            f"This {destination_count}-city itinerary may require "
            f"up to {expected_searches} separate pricing searches. "
            "It can take one to three minutes, so keep this tab open "
            "and click the pricing button only once."
        )
    else:
        st.caption(
            "Most one- and two-city estimates finish within a minute, "
            "although supplier response times can vary."
        )

    if pricing_mode == "sandbox":
        st.caption(
            "Pricing source: RouteStack sandbox inventory. "
            "No live-call credits will be used."
        )
        pricing_button_label = "Estimate My Trip Cost"
    else:
        st.caption(
            "Pricing source: RouteStack live inventory. A previously "
            "cached quote will be reused when available."
        )
        pricing_button_label = "Check Current Trip Prices"

    if st.button(
        pricing_button_label,
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner(
                "EuroMizer is checking flights and lodging for your "
                "exact route. Please keep this tab open..."
            ):
                st.session_state.itinerary_pricing_result = (
                    price_itinerary(
                        itinerary=itinerary,
                        travel_legs=travel_legs,
                        traveler_profile=(
                            st.session_state.traveler_profile
                        ),
                        mode=pricing_mode,
                        force_refresh=False,
                    )
                )

        except Exception as error:
            st.session_state.itinerary_pricing_result = None
            st.error(
                "RouteStack pricing could not be completed: "
                f"{error}"
            )

    pricing_result = st.session_state.itinerary_pricing_result

    if pricing_result:
        source_label = (
            "Live RouteStack inventory"
            if pricing_result.get("is_live_price")
            else "RouteStack sandbox inventory"
        )

        if pricing_result.get("cache_hit"):
            source_label += " · loaded from cache"

        st.success(source_label)
        st.caption(pricing_result.get("price_warning", ""))

        travelers = max(
            1,
            int(pricing_result.get("travelers", 1)),
        )
        trip_total = float(pricing_result["estimated_total"])
        per_traveler_total = trip_total / travelers
        total_budget = float(
            st.session_state.traveler_profile.get(
                "total_budget",
                0,
            )
        )

        st.markdown("### Your trip estimate")

        headline_columns = st.columns(4)

        with headline_columns[0]:
            st.metric(
                "Estimated trip total",
                f"${trip_total:,.2f}",
            )

        with headline_columns[1]:
            st.metric(
                "Estimated per traveler",
                f"${per_traveler_total:,.2f}",
                help=(
                    f"Trip total divided across {travelers} "
                    "traveler(s)."
                ),
            )

        with headline_columns[2]:
            st.metric(
                "Entered trip budget",
                f"${total_budget:,.2f}",
            )

        with headline_columns[3]:
            st.metric(
                "Budget position",
                (
                    f"${abs(pricing_result['budget_remaining']):,.2f} "
                    + (
                        "remaining"
                        if pricing_result.get("within_budget")
                        else "over"
                    )
                ),
                delta=(
                    "Within budget"
                    if pricing_result.get("within_budget")
                    else "Review itinerary"
                ),
                delta_color=(
                    "normal"
                    if pricing_result.get("within_budget")
                    else "inverse"
                ),
            )

        st.markdown("#### Where the estimate goes")

        local_activity_total = float(
            pricing_result["local_transport_total"]
            + pricing_result["food_activity_total"]
        )

        breakdown_values = {
            "International flights": float(
                pricing_result["international_flight_total"]
            ),
            "Between-city travel": float(
                pricing_result["internal_transport_total"]
            ),
            "Lodging": float(pricing_result["hotel_total"]),
            "Local + activities": local_activity_total,
        }

        breakdown_columns = st.columns(4)

        for column, (label, value) in zip(
            breakdown_columns,
            breakdown_values.items(),
        ):
            with column:
                share = (
                    value / trip_total * 100
                    if trip_total > 0
                    else 0
                )
                st.metric(label, f"${value:,.2f}")
                st.progress(min(max(share / 100, 0.0), 1.0))
                st.caption(f"{share:.1f}% of trip estimate")

        cost_chart = pd.DataFrame(
            {
                "Category": list(breakdown_values.keys()),
                "Estimated cost": list(breakdown_values.values()),
            }
        ).set_index("Category")

        with st.expander("View cost chart and calculation method"):
            st.bar_chart(
                cost_chart,
                horizontal=True,
                color="#14b8a6",
            )

            st.markdown(
                "**Trip total = international flights + "
                "between-city travel + lodging + local transportation "
                "+ food and activities.**"
            )
            st.write(
                f"${breakdown_values['International flights']:,.2f} + "
                f"${breakdown_values['Between-city travel']:,.2f} + "
                f"${breakdown_values['Lodging']:,.2f} + "
                f"${breakdown_values['Local + activities']:,.2f} "
                f"= **${trip_total:,.2f}**"
            )
            st.caption(
                "RouteStack supplier quotes are used where available. "
                "Unavailable components use clearly labeled estimates. "
                "These figures support planning and are not guaranteed "
                "bookable prices."
            )

        flight_rows = pricing_result.get(
            "flight_legs",
            pricing_result.get("internal_legs", []),
        )

        if flight_rows:
            flight_table = pd.DataFrame(flight_rows)

            if "total_price" in flight_table.columns:
                flight_table["price_per_traveler"] = (
                    pd.to_numeric(
                        flight_table["total_price"],
                        errors="coerce",
                    )
                    / travelers
                ).round(2)

            if "is_estimated" in flight_table.columns:
                flight_table["price_status"] = np.where(
                    flight_table["is_estimated"].fillna(False),
                    "Estimated fallback",
                    "RouteStack quote",
                )

            flight_columns = [
                column
                for column in [
                    "leg_number",
                    "from_airport",
                    "to_airport",
                    "departure_date",
                    "provider",
                    "price_status",
                    "price_per_traveler",
                    "total_price",
                    "booking_url",
                ]
                if column in flight_table.columns
            ]
            with st.expander("View detailed flight pricing"):
                st.dataframe(
                    flight_table[flight_columns],
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "booking_url": st.column_config.LinkColumn(
                            "Booking link"
                        ),
                        "total_price": st.column_config.NumberColumn(
                            "Total price",
                            format="$%.2f",
                        ),
                        "price_per_traveler": (
                            st.column_config.NumberColumn(
                                "Per traveler",
                                format="$%.2f",
                            )
                        ),
                    },
                )

        hotel_rows = pricing_result.get("hotel_stays", [])

        if hotel_rows:
            hotel_table = pd.DataFrame(hotel_rows)

            if "total_price" in hotel_table.columns:
                hotel_table["price_per_traveler"] = (
                    pd.to_numeric(
                        hotel_table["total_price"],
                        errors="coerce",
                    )
                    / travelers
                ).round(2)

            if "is_estimated" in hotel_table.columns:
                hotel_table["price_status"] = np.where(
                    hotel_table["is_estimated"].fillna(False),
                    "Estimated fallback",
                    "RouteStack quote",
                )

            hotel_columns = [
                column
                for column in [
                    "destination_name",
                    "check_in",
                    "check_out",
                    "nights",
                    "rooms",
                    "accommodation_type",
                    "pricing_unit",
                    "provider",
                    "price_status",
                    "price_per_traveler",
                    "total_price",
                    "booking_url",
                ]
                if column in hotel_table.columns
            ]
            with st.expander("View detailed lodging pricing"):
                st.dataframe(
                    hotel_table[hotel_columns],
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "booking_url": st.column_config.LinkColumn(
                            "Booking link"
                        ),
                        "total_price": st.column_config.NumberColumn(
                            "Stay total",
                            format="$%.2f",
                        ),
                        "price_per_traveler": (
                            st.column_config.NumberColumn(
                                "Per traveler",
                                format="$%.2f",
                            )
                        ),
                    },
                )

    approval_column, back_column = st.columns(2)

    with approval_column:
        st.info(
        "Final step: Your itinerary and results will not be "
        "included in the capstone analysis until you click "
        "'Approve and Submit Itinerary' below."
        )
        if st.button(
            "Approve and Submit Itinerary",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.itinerary_approved = True

            try:
                session_id = (
                    st.session_state.database_session_id
                    or ensure_database_session()
                )

                if session_id:
                    route_records = (
                        itinerary.sort_values("route_order")
                        .to_dict(orient="records")
                    )

                    nights_by_destination = {
                        str(row["destination_name"]): int(row["nights"])
                        for _, row in itinerary.iterrows()
                    }

                    pricing_details = (
                        st.session_state.itinerary_pricing_result
                        or {}
                    )

                    st.session_state.itinerary_saved = (
                        save_itinerary(
                            session_id=session_id,
                            route_records=route_records,
                            nights_by_destination=nights_by_destination,
                            pricing_mode=(
                                pricing_details.get("pricing_mode")
                                if pricing_details
                                else "not_priced"
                            ),
                            pricing_details=pricing_details,
                        )
                    )

                    if st.session_state.itinerary_saved:
                        update_session_status(
                            session_id,
                            "itinerary_approved",
                            completed=True,
                        )
                        st.session_state.database_last_error = None

            except Exception as error:
                record_database_error(
                    "Saving itinerary",
                    error,
                )

    with back_column:
        if st.button(
            "Back to Recommendations",
            use_container_width=True,
        ):
            st.session_state.itinerary_approved = False
            st.session_state.itinerary_saved = False
            move_to_stage(6)

    if st.session_state.itinerary_approved:
        st.success(
        "Submission complete. Your itinerary has been securely "
         "saved for the capstone analysis. Please complete the "
        "feedback survey below."
        )

        if st.session_state.itinerary_saved:
            st.caption("✓ This completed trip was saved anonymously.")
        elif st.session_state.database_last_error:
            st.warning(
                "Your itinerary was created, but database logging "
                "did not complete. The trip itself is still usable."
            )

        st.subheader("Help improve the recommendations")

        with st.form("final_feedback_form"):
            recommendation_accuracy = st.slider(
                "How accurately did the destinations match your interests?",
                min_value=1,
                max_value=5,
                value=4,
            )

            interface_ease = st.slider(
                "How easy was the application to use?",
                min_value=1,
                max_value=5,
                value=4,
            )

            would_use_response = st.radio(
                "Would you use this tool to help plan a real trip?",
                options=["Yes", "No"],
                horizontal=True,
            )

            favorite_destination = st.selectbox(
                "Which recommended destination interested you most?",
                options=route_names,
            )

            feedback_comments = st.text_area(
                "Optional comments",
                placeholder=(
                    "What worked well, or what should be improved?"
                ),
            )

            feedback_submitted = st.form_submit_button(
                "Submit Feedback",
                type="primary",
                use_container_width=True,
            )

        if feedback_submitted:
            try:
                session_id = (
                    st.session_state.database_session_id
                    or ensure_database_session()
                )

                if not session_id:
                    raise RuntimeError(
                        "No database session is available."
                    )

                st.session_state.feedback_saved = save_feedback(
                    session_id=session_id,
                    recommendation_accuracy=recommendation_accuracy,
                    interface_ease=interface_ease,
                    would_use_again=(would_use_response == "Yes"),
                    favorite_destination=favorite_destination,
                    comments=feedback_comments,
                )

                if st.session_state.feedback_saved:
                    update_session_status(
                        session_id,
                        "completed_with_feedback",
                        completed=True,
                    )
                    st.session_state.database_last_error = None
                    st.success(
                        "Your Feedback was saved, thank you for "
                        "your help, from Dom"
                    )

            except Exception as error:
                record_database_error("Saving feedback", error)
                st.error(
                    "Your feedback could not be saved, but your "
                    "itinerary remains available."
                )
