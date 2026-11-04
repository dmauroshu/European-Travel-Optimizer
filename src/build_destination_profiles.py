from pathlib import Path
import ast
import json
import re

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "embeddings"
    / "image_embeddings.npy"
)

EMBEDDING_INDEX_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "embeddings"
    / "embedding_index.csv"
)

CLUSTER_METADATA_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "clustering"
    / "cluster_assignments_with_metadata.csv"
)

QWEN_METADATA_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "qwen"
    / "combined"
    / "qwen_image_metadata_combined.csv"
)

OUTPUT_PROFILE_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "destination_profiles.csv"
)

OUTPUT_EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "app_data"
    / "destination_embeddings.npy"
)


# ============================================================
# KNOWN VALUES
# ============================================================

KNOWN_CATEGORIES = [
    "architecture",
    "food_markets",
    "landmarks",
    "local_life",
    "nature_parks",
    "night",
    "skyline_waterfront",
    "streets",
]

CATEGORY_TO_EXPERIENCE = {
    "architecture": "Historic architecture",
    "food_markets": "Food and markets",
    "landmarks": "Famous landmarks",
    "local_life": "Local culture",
    "nature_parks": "Nature and parks",
    "night": "Nightlife",
    "skyline_waterfront": "Waterfront views",
    "streets": "Walkable streets",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalize_vector(vector):
    vector = np.asarray(vector, dtype=np.float32)
    magnitude = np.linalg.norm(vector)

    if magnitude == 0:
        return vector

    return vector / magnitude


def find_column(dataframe, possible_names):
    normalized_columns = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for possible_name in possible_names:
        normalized_name = possible_name.strip().lower()

        if normalized_name in normalized_columns:
            return normalized_columns[normalized_name]

    return None


def normalize_filename(value):
    filename = Path(str(value)).name

    filename = re.sub(
        r"^cluster_\d+_",
        "",
        filename,
        flags=re.IGNORECASE,
    )

    return filename.lower()


def format_destination_name(city_key):
    special_names = {
        "london_uk": "London, United Kingdom",
        "paris_france": "Paris, France",
        "rome_italy": "Rome, Italy",
        "amsterdam_netherlands": "Amsterdam, Netherlands",
        "barcelona_spain": "Barcelona, Spain",
        "dublin_ireland": "Dublin, Ireland",
        "edinburgh_scotland": "Edinburgh, Scotland",
        "madrid_spain": "Madrid, Spain",
        "lisbon_portugal": "Lisbon, Portugal",
        "prague_czech_republic": "Prague, Czech Republic",
        "santorini_greece": "Santorini, Greece",
        "venice_italy": "Venice, Italy",
        "athens_greece": "Athens, Greece",
        "copenhagen_denmark": "Copenhagen, Denmark",
        "berlin_germany": "Berlin, Germany",
        "budapest_hungary": "Budapest, Hungary",
        "vienna_austria": "Vienna, Austria",
        "istanbul_turkey": "Istanbul, Turkey",
        "interlaken_switzerland": "Interlaken, Switzerland",
        "reykjavik_iceland": "Reykjavik, Iceland",
    }

    if city_key in special_names:
        return special_names[city_key]

    return city_key.replace("_", " ").title()


def infer_city_from_value(value):
    """
    Infer the city key from a path or filename by finding
    where the category name begins.
    """
    text = str(value).replace("\\", "/").lower()

    path_parts = [
        part
        for part in text.split("/")
        if part
    ]

    # A destination folder may already be a path component.
    for part in path_parts[:-1]:
        cleaned_part = re.sub(
            r"^cluster_\d+_",
            "",
            part,
        )

        if any(
            category not in cleaned_part
            for category in KNOWN_CATEGORIES
        ):
            # Only accept folder-like city names containing
            # an underscore.
            if "_" in cleaned_part:
                return cleaned_part

    filename = normalize_filename(text)

    filename_without_extension = Path(
        filename
    ).stem

    category_positions = []

    for category in KNOWN_CATEGORIES:
        marker = f"_{category}_"
        position = filename_without_extension.find(marker)

        if position >= 0:
            category_positions.append(
                (
                    position,
                    category,
                )
            )

    if category_positions:
        first_position, _ = min(
            category_positions,
            key=lambda item: item[0],
        )

        return filename_without_extension[
            :first_position
        ]

    return None


def infer_category_from_value(value):
    text = str(value).lower()

    for category in KNOWN_CATEGORIES:
        if (
            f"/{category}/" in text
            or f"_{category}_" in text
            or text.endswith(f"/{category}")
        ):
            return category

    return None


def clean_city_value(value):
    if pd.isna(value):
        return None

    city = str(value).strip().lower()
    city = city.replace(",", "")
    city = city.replace("-", "_")
    city = re.sub(r"\s+", "_", city)
    city = re.sub(r"_+", "_", city)

    return city.strip("_")


def clean_category_value(value):
    if pd.isna(value):
        return None

    category = str(value).strip().lower()
    category = category.replace(" ", "_")
    category = category.replace("-", "_")

    aliases = {
        "food_market": "food_markets",
        "food_and_markets": "food_markets",
        "nature_park": "nature_parks",
        "nature_and_parks": "nature_parks",
        "skyline_and_waterfront": "skyline_waterfront",
        "waterfront": "skyline_waterfront",
        "nightlife": "night",
        "street": "streets",
        "landmark": "landmarks",
    }

    return aliases.get(category, category)


def top_value_summary(series, number=3):
    valid_values = (
        series.dropna()
        .astype(str)
        .str.strip()
    )

    valid_values = valid_values[
        valid_values != ""
    ]

    if valid_values.empty:
        return ""

    counts = valid_values.value_counts()

    return " | ".join(
        f"{value}: {count}"
        for value, count
        in counts.head(number).items()
    )


def split_metadata_values(value):
    if pd.isna(value):
        return []

    if isinstance(value, list):
        return [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

    text = str(value).strip()

    if not text:
        return []

    # Attempt to read stored Python or JSON lists.
    if (
        text.startswith("[")
        and text.endswith("]")
    ):
        try:
            parsed = ast.literal_eval(text)

            if isinstance(parsed, list):
                return [
                    str(item).strip()
                    for item in parsed
                    if str(item).strip()
                ]
        except (
            ValueError,
            SyntaxError,
        ):
            pass

        try:
            parsed = json.loads(text)

            if isinstance(parsed, list):
                return [
                    str(item).strip()
                    for item in parsed
                    if str(item).strip()
                ]
        except json.JSONDecodeError:
            pass

    values = re.split(
        r"[|,;]",
        text,
    )

    return [
        value.strip()
        for value in values
        if value.strip()
    ]


def top_metadata_terms(series, number=8):
    terms = []

    for value in series.dropna():
        terms.extend(
            split_metadata_values(value)
        )

    if not terms:
        return ""

    normalized_terms = [
        term.lower().strip()
        for term in terms
        if term.strip()
    ]

    counts = pd.Series(
        normalized_terms
    ).value_counts()

    return " | ".join(
        counts.head(number).index.tolist()
    )


# ============================================================
# VALIDATE FILES
# ============================================================

required_files = [
    EMBEDDINGS_FILE,
    EMBEDDING_INDEX_FILE,
]

for required_file in required_files:
    if not required_file.exists():
        raise FileNotFoundError(
            f"Required file was not found:\n"
            f"{required_file}"
        )

OUTPUT_PROFILE_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD EMBEDDINGS AND INDEX
# ============================================================

print("Loading CLIP embeddings and image index...")

image_embeddings = np.load(
    EMBEDDINGS_FILE
)

embedding_index = pd.read_csv(
    EMBEDDING_INDEX_FILE
).reset_index(drop=True)

if len(embedding_index) != image_embeddings.shape[0]:
    raise ValueError(
        "The number of embedding-index rows does not "
        "match the number of image embeddings.\n"
        f"Index rows: {len(embedding_index)}\n"
        f"Embedding rows: {image_embeddings.shape[0]}"
    )

embedding_index["embedding_array_index"] = np.arange(
    len(embedding_index)
)


# ============================================================
# IDENTIFY EMBEDDING-INDEX COLUMNS
# ============================================================

index_filename_column = find_column(
    embedding_index,
    [
        "filename",
        "image_filename",
        "file_name",
        "image_path",
        "relative_path",
        "path",
    ],
)

index_city_column = find_column(
    embedding_index,
    [
        "city",
        "destination",
        "location",
    ],
)

index_category_column = find_column(
    embedding_index,
    [
        "original_category",
        "category",
        "image_category",
    ],
)

if index_filename_column is None:
    raise ValueError(
        "No filename or image-path column was found in "
        "embedding_index.csv.\n"
        f"Columns found: {list(embedding_index.columns)}"
    )

embedding_index["normalized_filename"] = (
    embedding_index[index_filename_column]
    .apply(normalize_filename)
)

if index_city_column is not None:
    embedding_index["city_key"] = (
        embedding_index[index_city_column]
        .apply(clean_city_value)
    )
else:
    embedding_index["city_key"] = (
        embedding_index[index_filename_column]
        .apply(infer_city_from_value)
    )

if index_category_column is not None:
    embedding_index["original_category"] = (
        embedding_index[index_category_column]
        .apply(clean_category_value)
    )
else:
    embedding_index["original_category"] = (
        embedding_index[index_filename_column]
        .apply(infer_category_from_value)
    )


# ============================================================
# LOAD CLUSTER METADATA IF AVAILABLE
# ============================================================

if CLUSTER_METADATA_FILE.exists():
    print("Loading cluster assignments and metadata...")

    cluster_metadata = pd.read_csv(
        CLUSTER_METADATA_FILE
    )

    cluster_filename_column = find_column(
        cluster_metadata,
        [
            "filename",
            "image_filename",
            "file_name",
            "image_path",
            "relative_path",
            "path",
        ],
    )

    cluster_column = find_column(
        cluster_metadata,
        [
            "cluster",
            "cluster_id",
            "cluster_label",
            "kmeans_cluster",
        ],
    )

    if cluster_filename_column is not None:
        cluster_metadata["normalized_filename"] = (
            cluster_metadata[
                cluster_filename_column
            ].apply(normalize_filename)
        )

        columns_to_merge = [
            "normalized_filename",
        ]

        if cluster_column is not None:
            cluster_metadata = (
                cluster_metadata.rename(
                    columns={
                        cluster_column:
                            "cluster"
                    }
                )
            )

            columns_to_merge.append(
                "cluster"
            )

        cluster_city_column = find_column(
            cluster_metadata,
            [
                "city",
                "destination",
                "location",
            ],
        )

        cluster_category_column = find_column(
            cluster_metadata,
            [
                "original_category",
                "category",
                "image_category",
            ],
        )

        if cluster_city_column is not None:
            cluster_metadata[
                "metadata_city"
            ] = cluster_metadata[
                cluster_city_column
            ].apply(clean_city_value)

            columns_to_merge.append(
                "metadata_city"
            )

        if cluster_category_column is not None:
            cluster_metadata[
                "metadata_category"
            ] = cluster_metadata[
                cluster_category_column
            ].apply(clean_category_value)

            columns_to_merge.append(
                "metadata_category"
            )

        cluster_metadata_for_merge = (
            cluster_metadata[
                columns_to_merge
            ]
            .drop_duplicates(
                "normalized_filename"
            )
        )

        embedding_index = embedding_index.merge(
            cluster_metadata_for_merge,
            on="normalized_filename",
            how="left",
        )

        if "metadata_city" in embedding_index.columns:
            embedding_index["city_key"] = (
                embedding_index["city_key"]
                .fillna(
                    embedding_index[
                        "metadata_city"
                    ]
                )
            )

        if "metadata_category" in embedding_index.columns:
            embedding_index[
                "original_category"
            ] = (
                embedding_index[
                    "original_category"
                ]
                .fillna(
                    embedding_index[
                        "metadata_category"
                    ]
                )
            )
    else:
        print(
            "Warning: Cluster metadata could not be "
            "merged because it lacks a filename column."
        )
else:
    print(
        "Warning: cluster_assignments_with_metadata.csv "
        "was not found. Cluster summaries will be blank."
    )


# ============================================================
# LOAD QWEN METADATA IF AVAILABLE
# ============================================================

qwen_columns_added = []

if QWEN_METADATA_FILE.exists():
    print("Loading combined Qwen metadata...")

    qwen_metadata = pd.read_csv(
        QWEN_METADATA_FILE
    )

    qwen_filename_column = find_column(
        qwen_metadata,
        [
            "filename",
            "image_filename",
            "file_name",
            "image_path",
            "relative_path",
            "path",
        ],
    )

    if qwen_filename_column is not None:
        qwen_metadata["normalized_filename"] = (
            qwen_metadata[
                qwen_filename_column
            ].apply(normalize_filename)
        )

        metadata_column_groups = {
            "qwen_caption": [
                "caption",
                "description",
                "image_description",
                "detailed_description",
            ],
            "qwen_keywords": [
                "keywords",
                "tags",
                "key_terms",
            ],
            "qwen_objects": [
                "objects",
                "main_objects",
                "detected_objects",
            ],
            "qwen_colors": [
                "colors",
                "dominant_colors",
                "color_palette",
            ],
            "qwen_mood": [
                "mood",
                "vibe",
                "atmosphere",
                "mood_vibe",
            ],
            "qwen_scene": [
                "scene_type",
                "scene",
                "setting",
            ],
            "qwen_interests": [
                "travel_interests",
                "interests",
                "experience_types",
            ],
        }

        qwen_merge_columns = [
            "normalized_filename",
        ]

        rename_map = {}

        for output_name, possible_names in (
            metadata_column_groups.items()
        ):
            source_column = find_column(
                qwen_metadata,
                possible_names,
            )

            if source_column is not None:
                rename_map[source_column] = (
                    output_name
                )

                qwen_merge_columns.append(
                    source_column
                )

                qwen_columns_added.append(
                    output_name
                )

        qwen_for_merge = (
            qwen_metadata[
                qwen_merge_columns
            ]
            .rename(columns=rename_map)
            .drop_duplicates(
                "normalized_filename"
            )
        )

        embedding_index = embedding_index.merge(
            qwen_for_merge,
            on="normalized_filename",
            how="left",
        )

    else:
        print(
            "Warning: Qwen metadata could not be merged "
            "because it lacks a filename column."
        )
else:
    print(
        "Warning: Combined Qwen metadata was not found. "
        "Destination embeddings will still be created."
    )


# ============================================================
# CLEAN AND VALIDATE IMAGE RECORDS
# ============================================================

missing_city_count = int(
    embedding_index["city_key"]
    .isna()
    .sum()
)

missing_category_count = int(
    embedding_index["original_category"]
    .isna()
    .sum()
)

print()
print("Images without a city:", missing_city_count)
print(
    "Images without a category:",
    missing_category_count,
)

valid_images = embedding_index[
    embedding_index["city_key"].notna()
].copy()

if valid_images.empty:
    raise RuntimeError(
        "No city values could be identified. "
        "Check the embedding-index columns and paths."
    )


# ============================================================
# BUILD ONE PROFILE AND EMBEDDING PER DESTINATION
# ============================================================

print()
print("Building destination profiles...")

destination_records = []
destination_embeddings = []

grouped_destinations = valid_images.groupby(
    "city_key",
    sort=True,
)

for destination_index, (
    city_key,
    city_images,
) in enumerate(grouped_destinations):
    embedding_positions = (
        city_images[
            "embedding_array_index"
        ]
        .astype(int)
        .to_numpy()
    )

    city_embedding_matrix = (
        image_embeddings[
            embedding_positions
        ]
    )

    average_city_embedding = (
        city_embedding_matrix.mean(
            axis=0
        )
    )

    normalized_city_embedding = (
        normalize_vector(
            average_city_embedding
        )
    )

    destination_embeddings.append(
        normalized_city_embedding
    )

    category_counts = (
        city_images["original_category"]
        .dropna()
        .value_counts()
    )

    record = {
        "destination_id":
            destination_index,
        "city_key":
            city_key,
        "destination_name":
            format_destination_name(
                city_key
            ),
        "image_count":
            len(city_images),
        "embedding_dimensions":
            len(normalized_city_embedding),
        "dominant_category":
            (
                category_counts.index[0]
                if not category_counts.empty
                else ""
            ),
        "top_categories":
            top_value_summary(
                city_images[
                    "original_category"
                ],
                number=4,
            ),
    }

    for category in KNOWN_CATEGORIES:
        category_count = int(
            category_counts.get(
                category,
                0,
            )
        )

        record[
            f"{category}_image_count"
        ] = category_count

        record[
            f"{category}_share"
        ] = round(
            category_count
            / len(city_images),
            6,
        )

    if "cluster" in city_images.columns:
        cluster_counts = (
            city_images["cluster"]
            .dropna()
            .value_counts()
        )

        record["dominant_cluster"] = (
            cluster_counts.index[0]
            if not cluster_counts.empty
            else ""
        )

        record["top_clusters"] = (
            top_value_summary(
                city_images["cluster"],
                number=4,
            )
        )

        record["cluster_count"] = int(
            city_images["cluster"]
            .dropna()
            .nunique()
        )
    else:
        record["dominant_cluster"] = ""
        record["top_clusters"] = ""
        record["cluster_count"] = 0

    if "qwen_keywords" in city_images.columns:
        record["common_keywords"] = (
            top_metadata_terms(
                city_images[
                    "qwen_keywords"
                ],
                number=10,
            )
        )
    else:
        record["common_keywords"] = ""

    if "qwen_objects" in city_images.columns:
        record["common_objects"] = (
            top_metadata_terms(
                city_images[
                    "qwen_objects"
                ],
                number=10,
            )
        )
    else:
        record["common_objects"] = ""

    if "qwen_colors" in city_images.columns:
        record["common_colors"] = (
            top_metadata_terms(
                city_images[
                    "qwen_colors"
                ],
                number=6,
            )
        )
    else:
        record["common_colors"] = ""

    if "qwen_mood" in city_images.columns:
        record["common_moods"] = (
            top_metadata_terms(
                city_images[
                    "qwen_mood"
                ],
                number=8,
            )
        )
    else:
        record["common_moods"] = ""

    if "qwen_scene" in city_images.columns:
        record["common_scenes"] = (
            top_metadata_terms(
                city_images[
                    "qwen_scene"
                ],
                number=8,
            )
        )
    else:
        record["common_scenes"] = ""

    if "qwen_interests" in city_images.columns:
        record["common_travel_interests"] = (
            top_metadata_terms(
                city_images[
                    "qwen_interests"
                ],
                number=8,
            )
        )
    else:
        record["common_travel_interests"] = ""

    destination_records.append(
        record
    )


# ============================================================
# SAVE DESTINATION DATA
# ============================================================

destination_profiles = pd.DataFrame(
    destination_records
)

destination_embedding_array = np.vstack(
    destination_embeddings
).astype(np.float32)

destination_profiles.to_csv(
    OUTPUT_PROFILE_FILE,
    index=False,
)

np.save(
    OUTPUT_EMBEDDINGS_FILE,
    destination_embedding_array,
)


# ============================================================
# FINAL VALIDATION
# ============================================================

if (
    len(destination_profiles)
    != destination_embedding_array.shape[0]
):
    raise RuntimeError(
        "Destination profile and embedding counts "
        "do not match."
    )

if (
    destination_embedding_array.shape[1]
    != image_embeddings.shape[1]
):
    raise RuntimeError(
        "Destination embeddings have the wrong "
        "number of dimensions."
    )

embedding_lengths = np.linalg.norm(
    destination_embedding_array,
    axis=1,
)

print()
print("=" * 64)
print("DESTINATION PROFILE BUILD COMPLETE")
print("=" * 64)

print(
    "Destinations created:",
    len(destination_profiles),
)

print(
    "Images included:",
    int(
        destination_profiles[
            "image_count"
        ].sum()
    ),
)

print(
    "Destination embedding shape:",
    destination_embedding_array.shape,
)

print(
    "Minimum images for one destination:",
    int(
        destination_profiles[
            "image_count"
        ].min()
    ),
)

print(
    "Maximum images for one destination:",
    int(
        destination_profiles[
            "image_count"
        ].max()
    ),
)

print(
    "Average destination-vector length:",
    round(
        float(
            embedding_lengths.mean()
        ),
        6,
    ),
)

print()
print(
    "Destination profile CSV:",
    OUTPUT_PROFILE_FILE,
)

print(
    "Destination embeddings:",
    OUTPUT_EMBEDDINGS_FILE,
)

print()
print("Destinations:")

for _, destination in (
    destination_profiles.iterrows()
):
    print(
        " - "
        f"{destination['destination_name']}: "
        f"{destination['image_count']} images"
    )

print()
print(
    "Validation passed. Destination profiles are "
    "ready for recommendation scoring."
)