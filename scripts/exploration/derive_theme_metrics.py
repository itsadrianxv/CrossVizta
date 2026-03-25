from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import exploration_common as common


def clamp_signal(value: float) -> float:
    return common.round_float(max(1.0, min(5.0, value)), 3)


def compute_theme_metrics_from_records(
    theme_name: str, records: list[dict[str, Any]], bucket_seconds: int = 60
) -> dict[str, Any]:
    rows = len(records)
    if rows == 0:
        return {
            "theme": theme_name,
            "sampled_rows": 0,
            "driver_count": 0,
            "hard_acceleration_events": 0,
            "lateral_shift_events": 0,
            "long_stop_candidate_ids": 0,
            "heading_conflict_rate": 0.0,
            "scene_story_density": 1.0,
            "visualization_readiness_signal": 1.0,
            "implementation_ease_signal": 1.0,
            "scoring_confidence_signal": 1.0,
            "parallel_workstream_count": 1,
        }

    stationary_rows = 0
    vulnerable_rows = 0
    moving_heading_bins: Counter[int] = Counter()
    buckets: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "rows": 0,
            "stationary_rows": 0,
            "vehicle_rows": 0,
            "total_velocity": 0.0,
        }
    )
    records_by_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
    driver_speed_means: list[float] = []
    driver_stop_ratios: list[float] = []
    driver_hard_accels: list[float] = []
    heading_conflicts = 0

    bucket_span = bucket_seconds * 1_000_000
    for record in records:
        actor_type = int(record.get("type", -1))
        velocity = float(record.get("velocity", 0.0))
        is_stationary = int(record.get("is_moving", 0)) == 0 or velocity <= 0.1
        bucket = int(record.get("time_meas", 0) // bucket_span)
        bucket_entry = buckets[bucket]
        bucket_entry["rows"] += 1
        bucket_entry["total_velocity"] += velocity
        if actor_type in common.VEHICLE_TYPES:
            bucket_entry["vehicle_rows"] += 1
        if is_stationary:
            stationary_rows += 1
            bucket_entry["stationary_rows"] += 1
        if actor_type in common.VULNERABLE_TYPES:
            vulnerable_rows += 1

        if velocity > 0.1:
            heading = float(record.get("heading", 0.0))
            heading_bin = int(((heading + 3.141592653589793) / (2 * 3.141592653589793)) * 8) % 8
            moving_heading_bins[heading_bin] += 1

        if common.angle_difference(
            float(record.get("heading", 0.0)), float(record.get("orientation", 0.0))
        ) >= 1.5707963267948966:
            heading_conflicts += 1

        records_by_id[int(record.get("id", -1))].append(record)

    hard_acceleration_events = 0
    lateral_shift_events = 0
    long_stop_candidate_ids = 0
    vehicle_ids = set()

    for record_id, actor_records in records_by_id.items():
        actor_records.sort(key=lambda item: item.get("time_meas", 0))
        if any(int(item.get("type", -1)) in common.VEHICLE_TYPES for item in actor_records):
            vehicle_ids.add(record_id)

        driver_speeds: list[float] = []
        driver_stop_rows = 0
        driver_hard_accel_count = 0
        stationary_duration = 0.0

        for index, current in enumerate(actor_records):
            velocity = float(current.get("velocity", 0.0))
            driver_speeds.append(velocity)
            if int(current.get("is_moving", 0)) == 0 or velocity <= 0.1:
                driver_stop_rows += 1

            if index == 0:
                continue

            previous = actor_records[index - 1]
            delta_t = common.safe_divide(
                float(current.get("time_meas", 0)) - float(previous.get("time_meas", 0)),
                1_000_000,
            )
            if delta_t <= 0:
                continue

            acceleration = common.safe_divide(
                float(current.get("velocity", 0.0)) - float(previous.get("velocity", 0.0)),
                delta_t,
            )
            if abs(acceleration) >= 2.5:
                hard_acceleration_events += 1
                driver_hard_accel_count += 1

            current_position = current.get("position", {})
            previous_position = previous.get("position", {})
            delta_x = float(current_position.get("x", 0.0)) - float(previous_position.get("x", 0.0))
            delta_y = float(current_position.get("y", 0.0)) - float(previous_position.get("y", 0.0))
            if abs(delta_y) >= 2.5 and abs(delta_x) >= 0.5:
                lateral_shift_events += 1

            if (
                int(current.get("is_moving", 0)) == 0
                and int(previous.get("is_moving", 0)) == 0
                and float(current.get("velocity", 0.0)) <= 0.1
                and float(previous.get("velocity", 0.0)) <= 0.1
            ):
                stationary_duration += delta_t

        if stationary_duration >= 10:
            long_stop_candidate_ids += 1

        if driver_speeds:
            driver_speed_means.append(common.mean_or_zero(driver_speeds))
            driver_stop_ratios.append(common.safe_divide(driver_stop_rows, len(driver_speeds)))
            driver_hard_accels.append(driver_hard_accel_count)

    bucket_counts = [entry["rows"] for entry in buckets.values()]
    congested_buckets: list[int] = []
    for bucket in sorted(buckets):
        entry = buckets[bucket]
        mean_velocity = common.safe_divide(entry["total_velocity"], entry["rows"])
        stationary_ratio = common.safe_divide(entry["stationary_rows"], entry["rows"])
        if entry["rows"] >= 2 and mean_velocity < 3 and stationary_ratio >= 0.3:
            congested_buckets.append(bucket)

    congestion_candidate_windows = 0
    previous_bucket = None
    for bucket in congested_buckets:
        if previous_bucket is None or bucket != previous_bucket + 1:
            congestion_candidate_windows += 1
        previous_bucket = bucket

    feature_variance = common.mean_or_zero(
        [
            common.pstdev_or_zero(driver_speed_means),
            common.pstdev_or_zero(driver_stop_ratios) * 10,
            common.pstdev_or_zero(driver_hard_accels),
        ]
    )
    behavior_tag_dimensions = sum(
        int(value > 0)
        for value in [
            hard_acceleration_events,
            lateral_shift_events,
            long_stop_candidate_ids,
            heading_conflicts,
        ]
    )
    vulnerable_user_share = common.safe_divide(vulnerable_rows, rows)
    heading_conflict_rate = common.safe_divide(heading_conflicts, rows)
    stationary_ratio = common.safe_divide(stationary_rows, rows)
    vehicle_focus_ratio = common.safe_divide(
        sum(1 for record in records if int(record.get("type", -1)) in common.VEHICLE_TYPES),
        rows,
    )
    flow_volatility = common.safe_divide(
        common.pstdev_or_zero(bucket_counts),
        common.mean_or_zero(bucket_counts),
    )
    direction_entropy = common.normalized_entropy(moving_heading_bins)

    if theme_name == "high-value":
        scene_story_density = clamp_signal(
            1.5
            + hard_acceleration_events * 0.35
            + lateral_shift_events * 0.2
            + long_stop_candidate_ids * 0.5
            + vulnerable_user_share * 2.5
            + heading_conflict_rate * 2.0
        )
        visualization_signal = clamp_signal(scene_story_density + 0.5)
        implementation_signal = clamp_signal(
            4.2 - stationary_ratio * 0.6 + vulnerable_user_share * 0.2
        )
        scoring_signal = clamp_signal(4.0 + heading_conflict_rate)
        parallel_workstreams = 5
    elif theme_name == "portrait":
        scene_story_density = clamp_signal(
            1.3
            + behavior_tag_dimensions * 0.8
            + min(feature_variance, 2.5) * 0.4
            + vehicle_focus_ratio * 1.5
        )
        visualization_signal = clamp_signal(scene_story_density + vehicle_focus_ratio * 0.7)
        implementation_signal = clamp_signal(4.4 + vehicle_focus_ratio * 0.5)
        scoring_signal = clamp_signal(4.2 + min(feature_variance, 1.0))
        parallel_workstreams = 4
    else:
        scene_story_density = clamp_signal(
            1.2
            + congestion_candidate_windows * 1.1
            + flow_volatility * 1.5
            + direction_entropy * 1.5
        )
        visualization_signal = clamp_signal(scene_story_density + direction_entropy * 0.4)
        implementation_signal = clamp_signal(3.3 - stationary_ratio * 0.5 + flow_volatility * 0.3)
        scoring_signal = clamp_signal(3.1 + direction_entropy * 0.5)
        parallel_workstreams = 4

    return {
        "theme": theme_name,
        "sampled_rows": rows,
        "driver_count": len(vehicle_ids),
        "vehicle_focus_ratio": common.round_float(vehicle_focus_ratio, 4),
        "stationary_ratio": common.round_float(stationary_ratio, 4),
        "vulnerable_user_share": common.round_float(vulnerable_user_share, 4),
        "hard_acceleration_events": hard_acceleration_events,
        "lateral_shift_events": lateral_shift_events,
        "long_stop_candidate_ids": long_stop_candidate_ids,
        "heading_conflict_rate": common.round_float(heading_conflict_rate, 4),
        "behavior_tag_dimensions": behavior_tag_dimensions,
        "feature_variance": common.round_float(feature_variance, 4),
        "bucket_count": len(buckets),
        "congestion_candidate_windows": congestion_candidate_windows,
        "flow_volatility": common.round_float(flow_volatility, 4),
        "directional_entropy": common.round_float(direction_entropy, 4),
        "scene_story_density": scene_story_density,
        "visualization_readiness_signal": visualization_signal,
        "implementation_ease_signal": implementation_signal,
        "scoring_confidence_signal": scoring_signal,
        "parallel_workstream_count": parallel_workstreams,
    }


def summarize_theme_metrics(
    theme_name: str, dataset_dir: Path, max_files: int | None = None, max_rows: int | None = 200_000
) -> dict[str, Any]:
    files = common.get_track_files(dataset_dir, max_files=max_files)
    records = list(common.iter_sampled_records(files, max_rows=max_rows))
    metrics = compute_theme_metrics_from_records(theme_name, records)
    metrics["theme"] = theme_name
    metrics["label"] = common.THEME_LABELS[theme_name]
    return metrics


def build_theme_metrics(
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
        payload["themes"][theme_name] = summarize_theme_metrics(
            theme_name,
            specs[theme_name].dataset_dir,
            max_files=max_files,
            max_rows=max_rows,
        )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Derive theme-level comparison metrics.")
    common.add_common_cli_args(parser, "scripts/exploration/output/theme_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_theme_metrics(
        common.parse_theme_selection(args.theme),
        max_files=args.max_files,
        max_rows=args.max_rows,
    )
    common.write_json(args.out, payload)


if __name__ == "__main__":
    main()
