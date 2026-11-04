from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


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


selection_manifest = (
    load_selection_manifest()
)

selection_embeddings = (
    load_selection_embeddings()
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
    4: "Preference Profile",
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
        st.session_state.stage / 4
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
                    "must_visit_city":
                        must_visit_city.strip(),
                    "experience_types":
                        experience_types,
                    "notes":
                        notes.strip(),
                }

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

        move_to_stage(4)

    if st.button(
        "Back to Image Round 1"
    ):
        move_to_stage(2)


# --------------------------------------------------
# Stage 4: Preliminary preference profile
# --------------------------------------------------

elif st.session_state.stage == 4:
    st.markdown(
        """
        <div class="stage-box">
        <strong>Preliminary Preference Profile:</strong>
        Your eight rankings have been converted into
        a numerical representation of your visual
        travel preferences.
        </div>
        """,
        unsafe_allow_html=True,
    )

    preference_vector = np.asarray(
        st.session_state[
            "preliminary_upv"
        ]
    )

    similarities = (
        calculate_cosine_similarities(
            preference_vector
        )
    )

    results = (
        selection_manifest[
            [
                "image_id",
                "cluster",
                "label",
                "round",
            ]
        ]
        .copy()
    )

    results["cosine_similarity"] = (
        similarities
    )

    results = results.sort_values(
        by="cosine_similarity",
        ascending=False,
    ).reset_index(drop=True)

    st.success(
        "Your preliminary User Preference "
        "Vector was calculated successfully."
    )

    st.subheader(
        "Your strongest visual interests"
    )

    top_columns = st.columns(3)

    for result_number in range(3):
        result = results.iloc[
            result_number
        ]

        with top_columns[
            result_number
        ]:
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
        "Similarity to all eight experiences"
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

    with st.expander(
        "Technical details"
    ):
        st.write(
            "UPV dimensions:",
            len(preference_vector),
        )

        st.write(
            "UPV vector length:",
            round(
                float(
                    np.linalg.norm(
                        preference_vector
                    )
                ),
                6,
            ),
        )

        st.write(
            "Round 1 rankings:",
            st.session_state[
                "round_1_rankings"
            ],
        )

        st.write(
            "Round 2 rankings:",
            st.session_state[
                "round_2_rankings"
            ],
        )

    st.info(
        "The next development step will use this "
        "preference vector to choose four new images "
        "for an adaptive third round."
    )

    back_column, future_column = (
        st.columns(2)
    )

    with back_column:
        if st.button(
            "Back to Image Round 2",
            use_container_width=True,
        ):
            move_to_stage(3)

    with future_column:
        st.button(
            "Adaptive Round 3 Coming Next",
            disabled=True,
            use_container_width=True,
        )