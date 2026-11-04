from pathlib import Path
import re

import numpy as np
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_FOLDER = (
    PROJECT_ROOT
    / "assets"
    / "selection_images"
)

CANDIDATES_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "clustering"
    / "top5_cluster_candidates.csv"
)

EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "embeddings"
    / "image_embeddings.npy"
)

APP_DATA_FOLDER = (
    PROJECT_ROOT
    / "app_data"
)

MANIFEST_OUTPUT = (
    APP_DATA_FOLDER
    / "selection_images.csv"
)

EMBEDDINGS_OUTPUT = (
    APP_DATA_FOLDER
    / "selection_embeddings.npy"
)

APP_DATA_FOLDER.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# Questionnaire configuration
# --------------------------------------------------

cluster_configuration = {
    1: {
        "round": 1,
        "display_order": 1,
        "label": "Parks and natural scenery",
    },
    2: {
        "round": 1,
        "display_order": 2,
        "label": "Waterfronts and skylines",
    },
    7: {
        "round": 1,
        "display_order": 3,
        "label": "Food and local markets",
    },
    10: {
        "round": 1,
        "display_order": 4,
        "label": "Historic landmarks",
    },
    3: {
        "round": 2,
        "display_order": 1,
        "label": "Historic streets and local life",
    },
    4: {
        "round": 2,
        "display_order": 2,
        "label": "Nightlife and social energy",
    },
    5: {
        "round": 2,
        "display_order": 3,
        "label": "Mediterranean coastal atmosphere",
    },
    8: {
        "round": 2,
        "display_order": 4,
        "label": "Walkable European city streets",
    },
}

expected_clusters = set(
    cluster_configuration.keys()
)


# --------------------------------------------------
# Validate required files
# --------------------------------------------------

if not IMAGE_FOLDER.exists():
    raise FileNotFoundError(
        f"Image folder not found: {IMAGE_FOLDER}"
    )

if not CANDIDATES_FILE.exists():
    raise FileNotFoundError(
        f"Candidate CSV not found: {CANDIDATES_FILE}"
    )

if not EMBEDDINGS_FILE.exists():
    raise FileNotFoundError(
        f"Embeddings file not found: {EMBEDDINGS_FILE}"
    )


# --------------------------------------------------
# Load analysis data
# --------------------------------------------------

candidates = pd.read_csv(
    CANDIDATES_FILE
)

all_embeddings = np.load(
    EMBEDDINGS_FILE
)

print("Candidate rows:", len(candidates))
print("Full embedding shape:", all_embeddings.shape)


# --------------------------------------------------
# Detect important columns
# --------------------------------------------------

filename_column_candidates = [
    "filename",
    "filename_index",
    "image_filename",
]

filename_column = next(
    (
        column
        for column in filename_column_candidates
        if column in candidates.columns
    ),
    None,
)

if filename_column is None:
    raise KeyError(
        "No filename column was found. "
        f"Available columns: {candidates.columns.tolist()}"
    )

position_column_candidates = [
    "calculated_embedding_position",
    "embedding_position",
    "embedding_row",
    "embedding_row_index",
]

position_column = next(
    (
        column
        for column in position_column_candidates
        if column in candidates.columns
    ),
    None,
)

if position_column is None:
    raise KeyError(
        "No embedding-position column was found."
    )


# --------------------------------------------------
# Normalize filenames
# --------------------------------------------------

def original_filename(asset_filename):
    """
    Removes prefixes such as:
    cluster_01_
    cluster_07_
    cluster_10_
    """

    return re.sub(
        r"^cluster_\d+_",
        "",
        asset_filename,
    )


candidates["_normalized_filename"] = (
    candidates[filename_column]
    .astype(str)
    .map(original_filename)
)


# --------------------------------------------------
# Match selected images to candidate records
# --------------------------------------------------

valid_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}

selected_image_paths = sorted(
    [
        path
        for path in IMAGE_FOLDER.iterdir()
        if (
            path.is_file()
            and path.suffix.lower()
            in valid_extensions
        )
    ]
)

if len(selected_image_paths) != 8:
    raise ValueError(
        "Expected exactly 8 selected images, "
        f"but found {len(selected_image_paths)}."
    )

manifest_records = []

for image_path in selected_image_paths:
    normalized_filename = original_filename(
        image_path.name
    )

    matches = candidates[
        candidates["_normalized_filename"]
        == normalized_filename
    ]

    if len(matches) == 0:
        raise ValueError(
            "No candidate record was found for:\n"
            f"{image_path.name}\n"
            f"Normalized as: {normalized_filename}"
        )

    if len(matches) > 1:
        raise ValueError(
            "Multiple candidate records were found for:\n"
            f"{normalized_filename}"
        )

    candidate = matches.iloc[0]

    cluster = int(
        candidate["cluster"]
    )

    if cluster not in cluster_configuration:
        raise ValueError(
            f"Unexpected cluster {cluster} for "
            f"{image_path.name}."
        )

    configuration = cluster_configuration[
        cluster
    ]

    city = candidate.get(
        "city",
        candidate.get(
            "city_index",
            "",
        ),
    )

    original_category = candidate.get(
        "original_category",
        candidate.get(
            "original_category_index",
            "",
        ),
    )

    manifest_records.append(
        {
            "image_id": f"cluster_{cluster:02d}",
            "cluster": cluster,
            "round": configuration["round"],
            "display_order": (
                configuration["display_order"]
            ),
            "label": configuration["label"],
            "asset_filename": image_path.name,
            "asset_path": str(
                Path("assets")
                / "selection_images"
                / image_path.name
            ),
            "source_filename": normalized_filename,
            "embedding_position": int(
                candidate[position_column]
            ),
            "center_rank": int(
                candidate["center_rank"]
            ),
            "distance_to_cluster_center": float(
                candidate[
                    "distance_to_cluster_center"
                ]
            ),
            "city": city,
            "original_category": original_category,
        }
    )


# --------------------------------------------------
# Create and validate manifest
# --------------------------------------------------

manifest = pd.DataFrame(
    manifest_records
)

actual_clusters = set(
    manifest["cluster"].tolist()
)

if actual_clusters != expected_clusters:
    missing_clusters = (
        expected_clusters - actual_clusters
    )

    unexpected_clusters = (
        actual_clusters - expected_clusters
    )

    raise ValueError(
        "Cluster validation failed.\n"
        f"Missing clusters: {missing_clusters}\n"
        f"Unexpected clusters: {unexpected_clusters}"
    )

if manifest["cluster"].duplicated().any():
    raise ValueError(
        "More than one selected image was found "
        "for the same cluster."
    )

round_counts = (
    manifest["round"]
    .value_counts()
    .to_dict()
)

if round_counts != {1: 4, 2: 4}:
    raise ValueError(
        "Expected four images in each round, "
        f"but received: {round_counts}"
    )

manifest = manifest.sort_values(
    by=[
        "round",
        "display_order",
    ]
).reset_index(drop=True)


# --------------------------------------------------
# Extract selected embeddings in manifest order
# --------------------------------------------------

embedding_positions = (
    manifest["embedding_position"]
    .to_numpy(dtype=int)
)

if embedding_positions.min() < 0:
    raise ValueError(
        "A negative embedding position was found."
    )

if embedding_positions.max() >= len(
    all_embeddings
):
    raise ValueError(
        "An embedding position exceeds the "
        "available embedding array."
    )

selection_embeddings = all_embeddings[
    embedding_positions
]


# --------------------------------------------------
# Save application files
# --------------------------------------------------

manifest.to_csv(
    MANIFEST_OUTPUT,
    index=False,
)

np.save(
    EMBEDDINGS_OUTPUT,
    selection_embeddings,
)


# --------------------------------------------------
# Final report
# --------------------------------------------------

print("\n--------------------------------")
print("SELECTION DATA CREATED")
print("--------------------------------")

print("\nSelection manifest:\n")

print(
    manifest[
        [
            "round",
            "display_order",
            "cluster",
            "label",
            "asset_filename",
            "embedding_position",
            "center_rank",
        ]
    ].to_string(index=False)
)

print("\nManifest saved to:")
print(MANIFEST_OUTPUT)

print("\nSelected embeddings saved to:")
print(EMBEDDINGS_OUTPUT)

print(
    "\nSelected embedding shape:",
    selection_embeddings.shape,
)

print("\nVALIDATION PASSED")
print("Round 1 images: 4")
print("Round 2 images: 4")
print("Clusters:", sorted(actual_clusters))