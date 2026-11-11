from datetime import date, timedelta
from pathlib import Path
import re

import numpy as np
import pandas as pd
import streamlit as st

from src.recommendation import recommend_destinations
from src.pricing import price_recommended_destinations
from src.itinerary import (
    build_itinerary,
    calculate_available_destination_nights,
    determine_destination_count,
)


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="European Travel Optimizer",
    page_icon="✈️",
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
# Preference-vector functions
# --------------------------------------------------

RANK_TO_WEIGHT = {
    1: 4.0,
    2: 3.0,
    3: 2.0,
    4: 1.0,
}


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
    Choose images similar to the preliminary UPV while
    preserving variety across clusters and cities.
    """
    similarities = cosine_similarity_to_matrix(
        preliminary_upv,
        adaptive_embeddings,
    )

    candidates = adaptive_manifest.copy()
    candidates["cosine_similarity"] = similarities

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

    if len(candidates) < number_to_select:
        raise ValueError(
            "Fewer than four unused adaptive images remain "
            "after excluding images from Rounds 1 and 2."
        )

    candidates = candidates.sort_values(
        "cosine_similarity",
        ascending=False,
    ).reset_index(drop=True)

    selected_rows = []
    selected_ids = set()
    selected_clusters = set()
    selected_cities = set()

    def add_candidates(
        require_new_cluster,
        require_new_city,
    ):
        for _, candidate in candidates.iterrows():
            candidate_id = int(
                candidate["candidate_id"]
            )
            cluster = str(candidate.get("cluster", ""))
            city = str(candidate.get("city", ""))

            if candidate_id in selected_ids:
                continue

            if (
                require_new_cluster
                and cluster in selected_clusters
            ):
                continue

            if (
                require_new_city
                and city
                and city != "nan"
                and city in selected_cities
            ):
                continue

            selected_rows.append(candidate)
            selected_ids.add(candidate_id)
            selected_clusters.add(cluster)

            if city and city != "nan":
                selected_cities.add(city)

            if len(selected_rows) == number_to_select:
                return True

        return False

    # Start with unique clusters and unique cities.
    if not add_candidates(True, True):
        # Relax city uniqueness but preserve cluster variety.
        if not add_candidates(True, False):
            # Final fallback: use the highest remaining scores.
            add_candidates(False, False)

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


# --------------------------------------------------
# Interface styling
# --------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.6rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }

    .subtitle {
        color: #64748b;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }

    .stage-box {
        background-color: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1.5rem;
    }

    .summary-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.25rem;
        margin-bottom: 1rem;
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
    '<div class="main-title">'
    "European Travel Optimizer"
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    "Discover destinations that match your visual "
    "preferences, travel interests, dates and budget."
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
    st.header("Your Progress")

    for stage_number, stage_label in (
        progress_labels.items()
    ):
        if (
            st.session_state.stage
            == stage_number
        ):
            st.write(
                f"➡️ **{stage_number}. "
                f"{stage_label}**"
            )

        elif (
            st.session_state.stage
            > stage_number
        ):
            st.write(
                f"✅ {stage_number}. "
                f"{stage_label}"
            )

        else:
            st.write(
                f"○ {stage_number}. "
                f"{stage_label}"
            )

    progress_value = (
        st.session_state.stage / 7
    )

    st.progress(
        min(progress_value, 1.0)
    )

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
        columns = st.columns(4)

        for column, (_, record) in zip(
            columns,
            selected_images.iterrows(),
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

                city = str(
                    record.get("city", "Travel scene")
                ).replace("_", " ").title()

                category = str(
                    record.get(
                        "original_category",
                        "",
                    )
                ).replace("_", " ").title()

                st.markdown(f"**{city}**")

                if category and category != "Nan":
                    st.caption(category)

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

                st.session_state[
                    "mock_pricing_results"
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

    st.subheader(
        "Similarity to the original travel experiences"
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
            title_column, score_column = st.columns(
                [4, 1]
            )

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

    st.subheader(
        "Optional standalone price comparison — prototype"
    )

    st.write(
        "Test the pricing interface using simulated prices "
        "for your three highest-ranked destinations."
    )

    st.warning(
        "Mock prices are generated for development and are "
        "not live fares or booking quotes. Each destination "
        "is priced as a separate round trip for your full "
        "date range; these totals are not yet a combined "
        "multi-city itinerary."
    )

    if st.button(
        "Check Mock Prices for Top 3 Destinations",
        type="primary",
        use_container_width=True,
    ):
        try:
            with st.spinner(
                "Generating mock flight and hotel prices..."
            ):
                mock_results = (
                    price_recommended_destinations(
                        recommendations=recommendations,
                        traveler_profile=traveler_profile,
                        number_of_destinations=min(
                            3,
                            len(recommendations),
                        ),
                        mode="mock",
                    )
                )

            # Recalculate affordability using the current
            # session budget. This prevents an older cached
            # search from retaining an outdated budget value.
            current_budget = float(
                traveler_profile["total_budget"]
            )

            mock_results["entered_budget"] = (
                current_budget
            )

            mock_results["within_budget"] = (
                mock_results["estimated_total"]
                <= current_budget
            )

            mock_results["budget_remaining"] = (
                current_budget
                - mock_results["estimated_total"]
            ).round(2)

            st.session_state.mock_pricing_results = (
                mock_results.to_dict(
                    orient="records"
                )
            )

        except Exception as error:
            st.error(
                "Mock pricing could not be completed: "
                f"{error}"
            )

    if st.session_state.mock_pricing_results:
        mock_results = pd.DataFrame(
            st.session_state.mock_pricing_results
        )

        st.success(
            "Mock pricing completed without using any "
            "RouteStack API calls."
        )

        for _, price_result in mock_results.iterrows():
            with st.container(border=True):
                heading_column, total_column = st.columns(
                    [4, 1]
                )

                with heading_column:
                    st.markdown(
                        f"### {price_result['destination_name']}"
                    )

                    st.caption(
                        f"{price_result['origin_airport']} → "
                        f"{price_result['destination_airport']} · "
                        f"{int(price_result['trip_nights'])} nights · "
                        f"{int(price_result['travelers'])} traveler(s)"
                    )

                with total_column:
                    st.metric(
                        "Mock total",
                        f"${price_result['estimated_total']:,.2f}",
                    )

                price_columns = st.columns(4)

                with price_columns[0]:
                    st.metric(
                        "Flights",
                        f"${price_result['total_flight_price']:,.2f}",
                    )

                with price_columns[1]:
                    st.metric(
                        "Hotels",
                        f"${price_result['total_hotel_price']:,.2f}",
                    )

                with price_columns[2]:
                    st.metric(
                        "Local transport",
                        f"${price_result['estimated_local_transport']:,.2f}",
                    )

                with price_columns[3]:
                    budget_remaining = float(
                        price_result["budget_remaining"]
                    )

                    st.metric(
                        "Budget remaining",
                        f"${budget_remaining:,.2f}",
                        delta=(
                            "Within budget"
                            if bool(
                                price_result["within_budget"]
                            )
                            else "Over budget"
                        ),
                        delta_color=(
                            "normal"
                            if bool(
                                price_result["within_budget"]
                            )
                            else "inverse"
                        ),
                    )

                cache_message = (
                    "Loaded from cache"
                    if bool(price_result["cache_hit"])
                    else "New mock estimate saved to cache"
                )

                st.caption(
                    f"{cache_message}. Simulated values only."
                )

        pricing_table = mock_results[
            [
                "destination_name",
                "destination_airport",
                "match_percentage",
                "total_flight_price",
                "total_hotel_price",
                "estimated_local_transport",
                "estimated_total",
                "within_budget",
                "cache_hit",
            ]
        ].copy()

        pricing_table.columns = [
            "Destination",
            "Airport",
            "Recommendation Match (%)",
            "Mock Flights ($)",
            "Mock Hotels ($)",
            "Mock Local Transport ($)",
            "Mock Total ($)",
            "Within Budget",
            "Cache Hit",
        ]

        st.dataframe(
            pricing_table,
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("All destination scores")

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
        "### "
        + " → ".join(route_names)
    )

    for _, destination in (
        itinerary.sort_values(
            "route_order"
        ).iterrows()
    ):
        with st.container(border=True):
            heading_column, nights_column = st.columns(
                [4, 1]
            )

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

            with nights_column:
                st.metric(
                    "Hotel nights",
                    int(destination["nights"]),
                )

            if bool(destination["is_must_visit"]):
                st.success(
                    "Included as your must-visit destination."
                )

    st.subheader("Transportation plan")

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

    st.dataframe(
        display_legs,
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Hotel schedule")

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

    st.warning(
        "Pricing for this coordinated itinerary is not yet "
        "enabled. The earlier mock-price comparison treats "
        "each city as a separate full trip and should not be "
        "interpreted as the total for this itinerary."
    )

    approval_column, back_column = st.columns(2)

    with approval_column:
        if st.button(
            "Approve This Itinerary",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.itinerary_approved = True

    with back_column:
        if st.button(
            "Back to Recommendations",
            use_container_width=True,
        ):
            st.session_state.itinerary_approved = False
            move_to_stage(6)

    if st.session_state.itinerary_approved:
        st.success(
            "Itinerary approved. It is ready for coordinated "
            "mock pricing and RouteStack sandbox integration."
        )
