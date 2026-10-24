from pathlib import Path
import json

import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXTRACTED_FOLDER = (
    PROJECT_ROOT
    / "local_analysis"
    / "qwen"
    / "extracted"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "local_analysis"
    / "qwen"
    / "combined"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True,
)

METADATA_OUTPUT = (
    OUTPUT_FOLDER
    / "qwen_image_metadata_combined.csv"
)

ERROR_OUTPUT = (
    OUTPUT_FOLDER
    / "qwen_errors_combined.csv"
)


# --------------------------------------------------
# Locate and combine successful metadata files
# --------------------------------------------------

metadata_files = sorted(
    EXTRACTED_FOLDER.rglob(
        "qwen_batch_*_metadata.csv"
    )
)

print(
    "Metadata files found:",
    len(metadata_files),
)

if len(metadata_files) != 6:
    raise RuntimeError(
        "Expected 6 metadata files, "
        f"but found {len(metadata_files)}."
    )

metadata_frames = []

print("\nSuccessful records by batch:")

for metadata_file in metadata_files:
    batch_name = metadata_file.stem.replace(
        "_metadata",
        "",
    )

    batch_data = pd.read_csv(
        metadata_file
    )

    batch_data["source_batch"] = batch_name

    metadata_frames.append(batch_data)

    print(
        f"  {batch_name}: "
        f"{len(batch_data)} records"
    )

combined_metadata = pd.concat(
    metadata_frames,
    ignore_index=True,
)


# --------------------------------------------------
# Identify the best unique image identifier
# --------------------------------------------------

metadata_key = None

for candidate in [
    "image_id",
    "relative_path",
    "image_path",
    "filename",
]:
    if candidate in combined_metadata.columns:
        metadata_key = candidate
        break

if metadata_key is None:
    print(
        "\nAvailable metadata columns:"
    )
    print(
        combined_metadata.columns.tolist()
    )

    raise KeyError(
        "No usable image identifier was found "
        "in the metadata CSV files."
    )

print(
    "\nMetadata identifier:",
    metadata_key,
)


# --------------------------------------------------
# Remove duplicated successful records
# --------------------------------------------------

before_deduplication = len(
    combined_metadata
)

combined_metadata = (
    combined_metadata
    .drop_duplicates(
        subset=[metadata_key],
        keep="last",
    )
    .reset_index(drop=True)
)

duplicates_removed = (
    before_deduplication
    - len(combined_metadata)
)

combined_metadata.to_csv(
    METADATA_OUTPUT,
    index=False,
)


# --------------------------------------------------
# Locate and combine error JSONL files
# --------------------------------------------------

error_files = sorted(
    EXTRACTED_FOLDER.rglob(
        "qwen_batch_*_errors.jsonl"
    )
)

print(
    "\nError files found:",
    len(error_files),
)

if len(error_files) != 6:
    raise RuntimeError(
        "Expected 6 error files, "
        f"but found {len(error_files)}."
    )

error_records = []

print("\nError records by batch:")

for error_file in error_files:
    batch_name = error_file.stem.replace(
        "_errors",
        "",
    )

    batch_error_count = 0

    with error_file.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
                record["source_batch"] = batch_name

                error_records.append(record)
                batch_error_count += 1

            except json.JSONDecodeError as error:
                print(
                    "Invalid JSON skipped in "
                    f"{error_file.name}, "
                    f"line {line_number}: "
                    f"{error}"
                )

    print(
        f"  {batch_name}: "
        f"{batch_error_count} records"
    )


# --------------------------------------------------
# Create and clean combined error table
# --------------------------------------------------

combined_errors = pd.DataFrame(
    error_records
)

if not combined_errors.empty:
    error_key = None

    for candidate in [
        "image_id",
        "relative_path",
        "image_path",
        "filename",
    ]:
        if candidate in combined_errors.columns:
            error_key = candidate
            break

    if error_key is not None:
        combined_errors = (
            combined_errors
            .drop_duplicates(
                subset=[error_key],
                keep="last",
            )
            .reset_index(drop=True)
        )

        # Remove an error if that image later succeeded.
        if metadata_key == error_key:
            successful_ids = set(
                combined_metadata[metadata_key]
                .dropna()
                .astype(str)
            )

            combined_errors = combined_errors[
                ~combined_errors[error_key]
                .astype(str)
                .isin(successful_ids)
            ].reset_index(drop=True)

combined_errors.to_csv(
    ERROR_OUTPUT,
    index=False,
)


# --------------------------------------------------
# Validate the results
# --------------------------------------------------

successful_count = len(
    combined_metadata
)

error_count = len(
    combined_errors
)

total_count = (
    successful_count
    + error_count
)

print("\n--------------------------------")
print("QWEN COMBINATION FINISHED")
print("--------------------------------")

print(
    "Successful images:",
    successful_count,
)

print(
    "Unresolved errors:",
    error_count,
)

print(
    "Total accounted for:",
    total_count,
)

print(
    "Duplicate successful records removed:",
    duplicates_removed,
)

print(
    "\nCombined metadata saved to:"
)
print(METADATA_OUTPUT)

print(
    "\nCombined errors saved to:"
)
print(ERROR_OUTPUT)

if total_count == 1656:
    print(
        "\nVALIDATION PASSED: "
        "all 1,656 images are accounted for."
    )
else:
    print(
        "\nWARNING: expected 1,656 images, "
        f"but accounted for {total_count}."
    )