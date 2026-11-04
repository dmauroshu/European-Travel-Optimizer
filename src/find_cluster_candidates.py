from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# File locations
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

ASSIGNMENTS_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "clustering"
    / "cluster_assignments.csv"
)

CENTERS_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "clustering"
    / "cluster_centers.npy"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "clustering"
    / "top5_cluster_candidates.csv"
)

TOP_N = 5


# --------------------------------------------------
# Validate required files
# --------------------------------------------------

required_files = [
    EMBEDDINGS_FILE,
    EMBEDDING_INDEX_FILE,
    ASSIGNMENTS_FILE,
    CENTERS_FILE,
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{file_path}"
        )

    print(f"Found: {file_path.name}")


# --------------------------------------------------
# Load files
# --------------------------------------------------

embeddings = np.load(
    EMBEDDINGS_FILE
)

cluster_centers = np.load(
    CENTERS_FILE
)

assignments = pd.read_csv(
    ASSIGNMENTS_FILE
)

embedding_index = pd.read_csv(
    EMBEDDING_INDEX_FILE
)

print("\nEmbeddings shape:", embeddings.shape)
print("Cluster centers shape:", cluster_centers.shape)
print("Assignment rows:", len(assignments))
print("Embedding-index rows:", len(embedding_index))


# --------------------------------------------------
# Validate row counts
# --------------------------------------------------

number_of_images = embeddings.shape[0]

if len(assignments) != number_of_images:
    raise ValueError(
        "The number of cluster-assignment rows "
        f"({len(assignments)}) does not match the "
        f"number of embeddings ({number_of_images})."
    )

if len(embedding_index) != number_of_images:
    raise ValueError(
        "The number of embedding-index rows "
        f"({len(embedding_index)}) does not match the "
        f"number of embeddings ({number_of_images})."
    )


# --------------------------------------------------
# Identify the cluster column
# --------------------------------------------------

cluster_column_candidates = [
    "cluster",
    "cluster_label",
    "kmeans_cluster",
    "cluster_id",
]

cluster_column = next(
    (
        column
        for column in cluster_column_candidates
        if column in assignments.columns
    ),
    None,
)

if cluster_column is None:
    raise KeyError(
        "A cluster column could not be found.\n"
        f"Available assignment columns:\n"
        f"{assignments.columns.tolist()}"
    )

print("Cluster column:", cluster_column)


# --------------------------------------------------
# Identify embedding positions
# --------------------------------------------------

position_column_candidates = [
    "embedding_position",
    "embedding_index",
    "image_index",
    "row_index",
]


def add_embedding_position(
    dataframe,
    dataframe_name,
):
    position_column = next(
        (
            column
            for column in position_column_candidates
            if column in dataframe.columns
        ),
        None,
    )

    dataframe = dataframe.copy()

    if position_column is None:
        dataframe["_embedding_position"] = np.arange(
            len(dataframe)
        )

        print(
            f"{dataframe_name}: using row order "
            "as the embedding position."
        )

    else:
        dataframe["_embedding_position"] = (
            pd.to_numeric(
                dataframe[position_column],
                errors="raise",
            ).astype(int)
        )

        print(
            f"{dataframe_name}: using "
            f"'{position_column}' as the "
            "embedding position."
        )

    if dataframe[
        "_embedding_position"
    ].duplicated().any():
        raise ValueError(
            f"{dataframe_name} contains duplicate "
            "embedding positions."
        )

    if not dataframe[
        "_embedding_position"
    ].between(
        0,
        number_of_images - 1,
    ).all():
        raise ValueError(
            f"{dataframe_name} contains an embedding "
            "position outside the valid range."
        )

    return dataframe


assignments = add_embedding_position(
    assignments,
    "Cluster assignments",
)

embedding_index = add_embedding_position(
    embedding_index,
    "Embedding index",
)


# --------------------------------------------------
# Combine cluster assignments with image information
# --------------------------------------------------

data = assignments.merge(
    embedding_index,
    on="_embedding_position",
    how="left",
    suffixes=("", "_index"),
    validate="one_to_one",
)

data["cluster"] = pd.to_numeric(
    data[cluster_column],
    errors="raise",
).astype(int)

positions = data[
    "_embedding_position"
].to_numpy(dtype=int)

cluster_labels = data[
    "cluster"
].to_numpy(dtype=int)

if cluster_labels.min() < 0:
    raise ValueError(
        "Negative cluster labels were found."
    )

if cluster_labels.max() >= len(
    cluster_centers
):
    raise ValueError(
        "A cluster label is greater than the "
        "number of available cluster centers."
    )


# --------------------------------------------------
# Calculate Euclidean distances
# --------------------------------------------------

assigned_centers = cluster_centers[
    cluster_labels
]

assigned_embeddings = embeddings[
    positions
]

data["distance_to_cluster_center"] = (
    np.linalg.norm(
        assigned_embeddings - assigned_centers,
        axis=1,
    )
)


# --------------------------------------------------
# Select five closest images per cluster
# --------------------------------------------------

top_candidates = (
    data.sort_values(
        by=[
            "cluster",
            "distance_to_cluster_center",
        ],
        ascending=[
            True,
            True,
        ],
    )
    .groupby(
        "cluster",
        group_keys=False,
    )
    .head(TOP_N)
    .copy()
)

top_candidates["center_rank"] = (
    top_candidates
    .groupby("cluster")
    .cumcount()
    + 1
)

top_candidates = top_candidates.sort_values(
    by=[
        "cluster",
        "center_rank",
    ]
).reset_index(drop=True)

top_candidates = top_candidates.rename(
    columns={
        "_embedding_position":
        "calculated_embedding_position"
    }
)


# --------------------------------------------------
# Save results
# --------------------------------------------------

top_candidates.to_csv(
    OUTPUT_FILE,
    index=False,
)

print("\n--------------------------------")
print("DISTANCE CALCULATION COMPLETE")
print("--------------------------------")
print("Candidate rows:", len(top_candidates))
print(
    "Clusters represented:",
    top_candidates["cluster"].nunique(),
)
print("Output saved to:")
print(OUTPUT_FILE)


# --------------------------------------------------
# Print a readable summary
# --------------------------------------------------

possible_display_columns = [
    "cluster",
    "center_rank",
    "distance_to_cluster_center",
    "filename",
    "image_filename",
    "relative_path",
    "image_path",
    "city",
    "original_category",
    "calculated_embedding_position",
]

display_columns = []

for column in possible_display_columns:
    if (
        column in top_candidates.columns
        and column not in display_columns
    ):
        display_columns.append(column)

print("\nClosest images by cluster:\n")

print(
    top_candidates[
        display_columns
    ].to_string(index=False)
)