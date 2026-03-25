from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import exploration_common as common


def summarize_theme_dataset(
    theme_name: str,
    dataset_dir: Path,
    map_dir: Path,
    max_files: int | None = None,
    max_rows: int | None = 200_000,
) -> dict[str, Any]:
    files = common.get_track_files(dataset_dir, max_files=max_files)
    if not files:
        raise FileNotFoundError(f"no track files found in {dataset_dir}")

    dataset_size_bytes = sum(file_path.stat().st_size for file_path in files)
    edge_records = []
    for file_path in files:
        edge_records.append(common.read_edge_record(file_path, first=True))
        edge_records.append(common.read_edge_record(file_path, first=False))

    first_record = common.read_edge_record(files[0], first=True)
    field_names = sorted(first_record.keys())
    time_values = [record.get("time_meas", 0) for record in edge_records if record.get("time_meas")]
    start_time = min(time_values) if time_values else None
    end_time = max(time_values) if time_values else None
    duration_hours = common.safe_divide((end_time or 0) - (start_time or 0), 3_600_000_000)

    sampled_rows = 0
    sampled_ids: set[int] = set()
    type_counts: Counter[str] = Counter()
    moving_rows = 0
    velocities: list[float] = []
    x_values: list[float] = []
    y_values: list[float] = []
    shape_lengths: list[float] = []
    shape_widths: list[float] = []

    for record in common.iter_sampled_records(files, max_rows=max_rows):
        sampled_rows += 1
        sampled_ids.add(int(record.get("id", -1)))
        type_counts[str(record.get("type", "unknown"))] += 1
        if int(record.get("is_moving", 0)) == 1:
            moving_rows += 1
        velocities.append(float(record.get("velocity", 0.0)))

        position = record.get("position", {})
        shape = record.get("shape", {})
        if "x" in position:
            x_values.append(float(position["x"]))
        if "y" in position:
            y_values.append(float(position["y"]))
        if "x" in shape:
            shape_lengths.append(float(shape["x"]))
        if "y" in shape:
            shape_widths.append(float(shape["y"]))

    return {
        "theme": theme_name,
        "label": common.THEME_LABELS[theme_name],
        "dataset_dir": str(dataset_dir),
        "map_dir": str(map_dir),
        "track_files": len(files),
        "dataset_size_bytes": dataset_size_bytes,
        "dataset_size_gb": common.round_float(dataset_size_bytes / (1024**3), 3),
        "field_names": field_names,
        "sampled_rows": sampled_rows,
        "sampled_unique_ids": len(sampled_ids),
        "sampled_unique_id_density": common.round_float(
            common.safe_divide(len(sampled_ids), sampled_rows), 4
        ),
        "sampled_type_counts": dict(sorted(type_counts.items())),
        "sampled_moving_ratio": common.round_float(
            common.safe_divide(moving_rows, sampled_rows), 4
        ),
        "velocity_summary": {
            "mean": common.round_float(common.mean_or_zero(velocities), 4),
            "pstdev": common.round_float(common.pstdev_or_zero(velocities), 4),
            "max": common.round_float(max(velocities) if velocities else 0.0, 4),
        },
        "position_bbox": {
            "min_x": common.round_float(min(x_values) if x_values else 0.0, 4),
            "max_x": common.round_float(max(x_values) if x_values else 0.0, 4),
            "min_y": common.round_float(min(y_values) if y_values else 0.0, 4),
            "max_y": common.round_float(max(y_values) if y_values else 0.0, 4),
        },
        "shape_summary": {
            "mean_length": common.round_float(common.mean_or_zero(shape_lengths), 4),
            "mean_width": common.round_float(common.mean_or_zero(shape_widths), 4),
        },
        "time_range": {
            "start_microseconds": start_time,
            "end_microseconds": end_time,
            "start_iso": common.microseconds_to_iso(start_time),
            "end_iso": common.microseconds_to_iso(end_time),
            "duration_hours": common.round_float(duration_hours, 6),
        },
        "map_summary": common.summarize_geojson_dir(map_dir),
    }


def build_dataset_profile(
    theme_names: list[str], max_files: int | None = None, max_rows: int | None = 200_000
) -> dict[str, Any]:
    context = common.resolve_repo_context()
    specs = common.build_theme_specs(context.source_root)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(context.repo_root),
        "source_root": str(context.source_root),
        "themes": {},
    }
    for theme_name in theme_names:
        spec = specs[theme_name]
        payload["themes"][theme_name] = summarize_theme_dataset(
            theme_name,
            spec.dataset_dir,
            spec.map_dir,
            max_files=max_files,
            max_rows=max_rows,
        )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile track datasets across themes.")
    common.add_common_cli_args(parser, "scripts/exploration/output/dataset_profile.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_profile = build_dataset_profile(
        common.parse_theme_selection(args.theme),
        max_files=args.max_files,
        max_rows=args.max_rows,
    )
    common.write_json(args.out, dataset_profile)


if __name__ == "__main__":
    main()
