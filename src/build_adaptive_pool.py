from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_IMAGE_ROOT = Path(
    "/Users/d.mauro/Documents/"
    "Capstone Image Collection/"
    "destination_images"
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

EMBEDDING_INDEX_FILE = (
    PROJECT_ROOT
    / "local_analysis"
    / "embeddings"
    / "embedding_index.csv"
)

OUTPUT_IMAGE_FOLDER = (
    PROJECT_ROOT
    / "assets"
    / "adaptive_candidates"
)

OUTPUT_MANIFEST = (
    PROJECT_ROOT
    / "app_data"
    / "adaptive_candidates.csv"
)

OUTPUT_EMBEDDINGS = (
    PROJECT_ROOT
    / "app_data"
    / "adaptive_candidate_embeddings.npy"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_column(dataframe, possible_names):
    """
    Find the first matching column name while ignoring
    capitalization and surrounding spaces.
    """
    normalized_columns = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for possible_name in possible_names:
        normalized_name = possible_name.strip().lower()

        if normalized_name in normalized_columns:
            return normalized_columns[normalized_name]

    return None


def clean_filename(filename):
    """
    Remove a cluster prefix such as:
    cluster_02_budapest_hungary_night_003_abc.jpg

    Result:
    budapest_hungary_night_003_abc.jpg
    """
    filename = Path(str(filename)).name

    return re.sub(
        r"^cluster_\d+_",
        "",
        filename,
        flags=re.IGNORECASE,
    )


def build_source_image_lookup(source_folder):
    """
    Recursively find every image in destination_images and
    build a dictionary using its filename.
    """
    valid_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }

    source_lookup = {}
    duplicate_filenames = set()

    for image_path in source_folder.rglob("*"):
        if (
            image_path.is_file()
            and image_path.suffix.lower() in valid_extensions
        ):
            filename = image_path.name

            if filename in source_lookup:
                duplicate_filenames.add(filename)
            else:
                source_lookup[filename] = image_path

    if duplicate_filenames:
        print(
            "Warning: duplicate filenames found:",
            len(duplicate_filenames),
        )
        print(
            "The first matching path will be used for each duplicate."
        )

    return source_lookup


# ============================================================
# VALIDATE INPUT FILES
# ============================================================

required_paths = [
    SOURCE_IMAGE_ROOT,
    CANDIDATES_FILE,
    EMBEDDINGS_FILE,
    EMBEDDING_INDEX_FILE,
]

for required_path in required_paths:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required path was not found:\n{required_path}"
        )

OUTPUT_IMAGE_FOLDER.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_MANIFEST.parent.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading candidate information...")

candidates = pd.read_csv(CANDIDATES_FILE)
embedding_index = pd.read_csv(EMBEDDING_INDEX_FILE)
all_embeddings = np.load(EMBEDDINGS_FILE)

print("Candidate rows:", len(candidates))
print("Embedding index rows:", len(embedding_index))
print("Embedding array shape:", all_embeddings.shape)


# ============================================================
# IDENTIFY REQUIRED COLUMNS
# ============================================================

candidate_filename_column = find_column(
    candidates,
    [
        "filename",
        "image_filename",
        "file_name",
        "image_path",
        "relative_path",
        "path",
    ],
)

candidate_cluster_column = find_column(
    candidates,
    [
        "cluster",
        "cluster_id",
        "cluster_label",
        "kmeans_cluster",
    ],
)

candidate_position_column = find_column(
    candidates,
    [
        "embedding_position",
        "embedding_index",
        "embedding_row",
        "row_position",
        "row_index",
        "index",
    ],
)

distance_column = find_column(
    candidates,
    [
        "distance_to_center",
        "distance",
        "center_distance",
        "centroid_distance",
    ],
)

city_column = find_column(
    candidates,
    [
        "city",
        "destination",
        "location",
    ],
)

category_column = find_column(
    candidates,
    [
        "original_category",
        "category",
        "image_category",
    ],
)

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

if candidate_filename_column is None:
    raise ValueError(
        "The candidate CSV does not contain a recognizable "
        "filename or image-path column.\n"
        f"Columns found: {list(candidates.columns)}"
    )

if candidate_cluster_column is None:
    raise ValueError(
        "The candidate CSV does not contain a recognizable "
        "cluster column.\n"
        f"Columns found: {list(candidates.columns)}"
    )


# ============================================================
# BUILD EMBEDDING LOOKUP
# ============================================================

embedding_lookup = {}

if index_filename_column is not None:
    for row_position, row in embedding_index.iterrows():
        original_value = row[index_filename_column]
        filename = clean_filename(original_value)

        embedding_lookup[filename] = row_position

print(
    "Embedding filename mappings:",
    len(embedding_lookup),
)


# ============================================================
# FIND ALL SOURCE IMAGES
# ============================================================

print("Scanning the destination-images folder...")

source_image_lookup = build_source_image_lookup(
    SOURCE_IMAGE_ROOT
)

print(
    "Source images found:",
    len(source_image_lookup),
)


# ============================================================
# COPY CANDIDATES AND MATCH EMBEDDINGS
# ============================================================

manifest_records = []
candidate_embeddings = []
missing_images = []
missing_embeddings = []

for candidate_number, (_, row) in enumerate(
    candidates.iterrows(),
    start=1,
):
    original_candidate_value = row[
        candidate_filename_column
    ]

    source_filename = clean_filename(
        original_candidate_value
    )

    source_path = source_image_lookup.get(
        source_filename
    )

    if source_path is None:
        missing_images.append(source_filename)
        continue

    cluster_value = row[candidate_cluster_column]

    try:
        cluster_id = int(float(cluster_value))
    except (TypeError, ValueError):
        cluster_id = cluster_value

    # First try the embedding position stored in the
    # candidate CSV.
    embedding_position = None

    if candidate_position_column is not None:
        position_value = row[
            candidate_position_column
        ]

        if pd.notna(position_value):
            try:
                possible_position = int(
                    float(position_value)
                )

                if (
                    0
                    <= possible_position
                    < len(all_embeddings)
                ):
                    embedding_position = (
                        possible_position
                    )

            except (TypeError, ValueError):
                pass

    # If no usable position was stored, match the
    # embedding using the filename.
    if embedding_position is None:
        embedding_position = embedding_lookup.get(
            source_filename
        )

    if embedding_position is None:
        missing_embeddings.append(source_filename)
        continue

    output_filename = (
        f"cluster_{int(cluster_id):02d}_"
        f"{source_filename}"
        if isinstance(cluster_id, int)
        else f"cluster_{cluster_id}_{source_filename}"
    )

    destination_path = (
        OUTPUT_IMAGE_FOLDER
        / output_filename
    )

    shutil.copy2(
        source_path,
        destination_path,
    )

    web_image_path = (
        Path("assets")
        / "adaptive_candidates"
        / output_filename
    )

    record = {
        "candidate_id": len(manifest_records),
        "cluster": cluster_id,
        "source_filename": source_filename,
        "display_filename": output_filename,
        "image_path": web_image_path.as_posix(),
        "source_image_path": str(source_path),
        "embedding_position": embedding_position,
    }

    if distance_column is not None:
        record["distance_to_center"] = row[
            distance_column
        ]

    if city_column is not None:
        record["city"] = row[city_column]

    if category_column is not None:
        record["original_category"] = row[
            category_column
        ]

    manifest_records.append(record)

    candidate_embeddings.append(
        all_embeddings[embedding_position]
    )


# ============================================================
# SAVE OUTPUTS
# ============================================================

if not manifest_records:
    raise RuntimeError(
        "No candidate images were successfully matched."
    )

manifest = pd.DataFrame(manifest_records)

candidate_embedding_array = np.vstack(
    candidate_embeddings
).astype(np.float32)

manifest.to_csv(
    OUTPUT_MANIFEST,
    index=False,
)

np.save(
    OUTPUT_EMBEDDINGS,
    candidate_embedding_array,
)


# ============================================================
# VALIDATION
# ============================================================

print()
print("=" * 60)
print("ADAPTIVE ROUND 3 POOL COMPLETE")
print("=" * 60)

print(
    "Candidate images copied:",
    len(manifest),
)

print(
    "Clusters represented:",
    manifest["cluster"].nunique(),
)

print(
    "Candidate embedding shape:",
    candidate_embedding_array.shape,
)

print(
    "Missing source images:",
    len(missing_images),
)

print(
    "Missing embeddings:",
    len(missing_embeddings),
)

print()
print(
    "Image folder:",
    OUTPUT_IMAGE_FOLDER,
)

print(
    "Candidate manifest:",
    OUTPUT_MANIFEST,
)

print(
    "Candidate embeddings:",
    OUTPUT_EMBEDDINGS,
)

if missing_images:
    print()
    print("Missing source-image filenames:")

    for filename in missing_images:
        print(" -", filename)

if missing_embeddings:
    print()
    print("Missing embedding filenames:")

    for filename in missing_embeddings:
        print(" -", filename)

if len(manifest) != len(candidates):
    print()
    print(
        "WARNING: The number of saved candidates does "
        "not equal the number of candidate rows."
    )
else:
    print()
    print(
        "Validation passed: every candidate was matched."
    )

print()
print(
    "The adaptive candidate pool is ready for Round 3."
)