from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator


UTC = timezone.utc
THEME_ORDER = ["high-value", "portrait", "state"]
THEME_LABELS = {
    "high-value": "高价值场景可视分析",
    "portrait": "车辆驾驶画像可视分析",
    "state": "交通态势可视分析",
}
THEME_DIRS = {
    "high-value": ("高价值场景可视分析", "road10map"),
    "portrait": ("车辆驾驶画像可视分析", "road2-12-9road"),
    "state": ("交通态势可视分析", "road2-12-9road"),
}
VEHICLE_TYPES = {1, 4, 5, 6}
VULNERABLE_TYPES = {2, 3, 10}


@dataclass(frozen=True)
class ThemeSpec:
    name: str
    label: str
    dataset_dir: Path
    map_dir: Path


@dataclass(frozen=True)
class RepoContext:
    repo_root: Path
    source_root: Path
    output_root: Path
    docs_root: Path
    reference_root: Path


def detect_source_root(repo_root: Path) -> Path:
    repo_root = repo_root.resolve()
    if (repo_root / "data").exists():
        return repo_root

    parts = repo_root.parts
    if ".worktrees" in parts:
        marker = parts.index(".worktrees")
        candidate = Path(*parts[:marker])
        if (candidate / "data").exists():
            return candidate

    return repo_root


def resolve_repo_context(anchor: Path | None = None) -> RepoContext:
    anchor_path = (anchor or Path(__file__)).resolve()
    search_roots = [anchor_path] + list(anchor_path.parents)
    repo_root = next(
        parent
        for parent in search_roots
        if (parent / "README.md").exists() and (parent / ".git").exists()
    )
    source_root = detect_source_root(repo_root)
    reference_root = repo_root / "reference" / "markdown"
    if not reference_root.exists():
        reference_root = source_root / "reference" / "markdown"
    return RepoContext(
        repo_root=repo_root,
        source_root=source_root,
        output_root=repo_root / "scripts" / "exploration" / "output",
        docs_root=repo_root / "docs" / "insights",
        reference_root=reference_root,
    )


def build_theme_specs(source_root: Path) -> dict[str, ThemeSpec]:
    specs: dict[str, ThemeSpec] = {}
    for name in THEME_ORDER:
        dataset_dir_name, map_dir_name = THEME_DIRS[name]
        dataset_dir = source_root / "data" / dataset_dir_name
        map_dir = dataset_dir / map_dir_name
        specs[name] = ThemeSpec(
            name=name,
            label=THEME_LABELS[name],
            dataset_dir=dataset_dir,
            map_dir=map_dir,
        )
    return specs


def parse_theme_selection(value: str) -> list[str]:
    if value == "all":
        return list(THEME_ORDER)
    return [value]


def add_common_cli_args(parser: argparse.ArgumentParser, default_out: str) -> None:
    parser.add_argument(
        "--theme",
        choices=[*THEME_ORDER, "all"],
        default="all",
        help="Theme to analyze. Use 'all' to process every theme.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional limit on the number of track/reference files to process.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=200_000,
        help="Maximum sampled rows across selected track files. Use 0 for all rows.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(default_out),
        help="Output file path.",
    )


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(path: Path, content: str) -> None:
    ensure_parent(path)
    path.write_text(content, encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def get_track_files(dataset_dir: Path, max_files: int | None = None) -> list[Path]:
    files = sorted(dataset_dir.glob("part-*.json"))
    if max_files is not None and max_files > 0:
        return files[:max_files]
    return files


def allocate_file_budgets(file_count: int, max_rows: int | None) -> list[int | None]:
    if file_count <= 0:
        return []
    if max_rows is None or max_rows <= 0:
        return [None] * file_count
    base = max_rows // file_count
    remainder = max_rows % file_count
    budgets = [base] * file_count
    for index in range(remainder):
        budgets[index] += 1
    return budgets


def parse_embedded_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value in (None, ""):
        return {}
    if isinstance(value, str):
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return loaded if isinstance(loaded, dict) else {}
    return {}


def normalize_track_record(record: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(record)
    normalized["position"] = parse_embedded_json(record.get("position"))
    normalized["shape"] = parse_embedded_json(record.get("shape"))
    return normalized


def iter_sampled_records(
    files: list[Path], max_rows: int | None = None
) -> Iterator[dict[str, Any]]:
    for file_path, budget in zip(files, allocate_file_budgets(len(files), max_rows)):
        with file_path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if budget is not None and index >= budget:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                yield normalize_track_record(json.loads(stripped))


def read_edge_record(file_path: Path, *, first: bool) -> dict[str, Any]:
    if first:
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    return normalize_track_record(json.loads(stripped))
        raise ValueError(f"no records in {file_path}")

    with file_path.open("rb") as handle:
        handle.seek(0, 2)
        position = handle.tell()
        buffer = b""
        block_size = 8192
        while position > 0:
            chunk_size = min(block_size, position)
            position -= chunk_size
            handle.seek(position)
            buffer = handle.read(chunk_size) + buffer
            lines = [line for line in buffer.splitlines() if line.strip()]
            if lines:
                return normalize_track_record(json.loads(lines[-1].decode("utf-8")))

    raise ValueError(f"no records in {file_path}")


def microseconds_to_iso(value: int | float | None) -> str | None:
    if value in (None, 0):
        return None
    timestamp = float(value) / 1_000_000
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def round_float(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def mean_or_zero(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        return 0.0
    return float(statistics.fmean(materialized))


def pstdev_or_zero(values: Iterable[float]) -> float:
    materialized = list(values)
    if len(materialized) < 2:
        return 0.0
    return float(statistics.pstdev(materialized))


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def angle_difference(a: float, b: float) -> float:
    delta = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(delta)


def normalized_entropy(counter: Counter[int] | Counter[str]) -> float:
    total = sum(counter.values())
    if total <= 1:
        return 0.0
    entropy = 0.0
    for count in counter.values():
        probability = count / total
        entropy -= probability * math.log(probability, 2)
    max_entropy = math.log(len(counter), 2)
    return safe_divide(entropy, max_entropy)


def summarize_geojson_dir(map_dir: Path) -> dict[str, Any]:
    per_file: list[dict[str, Any]] = []
    geometry_counts: Counter[str] = Counter()
    total_features = 0

    if map_dir.exists():
        for file_path in sorted(map_dir.glob("*.geojson")):
            payload = json.loads(file_path.read_text(encoding="utf-8"))
            features = payload.get("features", [])
            geometries = Counter(
                (feature.get("geometry") or {}).get("type", "Unknown")
                for feature in features
            )
            feature_count = len(features)
            total_features += feature_count
            geometry_counts.update(geometries)
            per_file.append(
                {
                    "file": file_path.name,
                    "feature_count": feature_count,
                    "geometry_type_counts": dict(sorted(geometries.items())),
                }
            )

    if total_features <= 500:
        topology_band = "compact_intersection"
    elif total_features <= 1200:
        topology_band = "medium_road_network"
    else:
        topology_band = "large_corridor_network"

    return {
        "total_features": total_features,
        "geometry_type_counts": dict(sorted(geometry_counts.items())),
        "files": per_file,
        "topology_complexity_band": topology_band,
    }
