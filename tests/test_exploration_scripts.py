from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_module(module_name: str, relative_path: str):
    module_path = REPO_ROOT / relative_path
    if not module_path.exists():
        raise AssertionError(f"missing module: {module_path}")

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"unable to load module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class ExplorationCommonTests(unittest.TestCase):
    def test_detect_source_root_from_worktree_layout(self):
        common = load_module(
            "exploration_common", "scripts/exploration/exploration_common.py"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            primary_root = base / "CrossVizta"
            worktree_root = primary_root / ".worktrees" / "codex" / "branch-a"
            (primary_root / "data").mkdir(parents=True)
            worktree_root.mkdir(parents=True)

            detected = common.detect_source_root(worktree_root)

            self.assertEqual(detected, primary_root)


class ProfileTracksTests(unittest.TestCase):
    def test_summarize_theme_dataset_reports_core_profile(self):
        profile_tracks = load_module(
            "profile_tracks", "scripts/exploration/profile_tracks.py"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            dataset_dir = base / "high-value"
            map_dir = dataset_dir / "map"
            dataset_dir.mkdir(parents=True)
            map_dir.mkdir(parents=True)

            rows = [
                {
                    "id": 101,
                    "seq": 1,
                    "is_moving": 1,
                    "position": json.dumps({"x": 0.0, "y": 1.0}),
                    "shape": json.dumps({"x": 4.5, "y": 1.8, "z": 1.6}),
                    "orientation": 0.0,
                    "velocity": 12.0,
                    "type": 1,
                    "heading": 0.0,
                    "time_meas": 1_000_000,
                },
                {
                    "id": 102,
                    "seq": 2,
                    "is_moving": 0,
                    "position": json.dumps({"x": 5.0, "y": 1.5}),
                    "shape": json.dumps({"x": 0.6, "y": 0.6, "z": 1.7}),
                    "orientation": 1.0,
                    "velocity": 0.0,
                    "type": 2,
                    "heading": 1.1,
                    "time_meas": 4_000_000,
                },
            ]
            track_path = dataset_dir / "part-00000.json"
            track_path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
                encoding="utf-8",
            )

            geojson = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
                        "properties": {},
                    },
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [0, 0]},
                        "properties": {},
                    },
                ],
            }
            (map_dir / "lane.geojson").write_text(
                json.dumps(geojson, ensure_ascii=False), encoding="utf-8"
            )

            summary = profile_tracks.summarize_theme_dataset(
                "high-value",
                dataset_dir,
                map_dir,
                max_files=None,
                max_rows=20,
            )

            self.assertEqual(summary["theme"], "high-value")
            self.assertEqual(summary["track_files"], 1)
            self.assertEqual(summary["sampled_rows"], 2)
            self.assertEqual(summary["sampled_unique_ids"], 2)
            self.assertIn("position", summary["field_names"])
            self.assertAlmostEqual(summary["time_range"]["duration_hours"], 3 / 3600, places=6)
            self.assertEqual(summary["sampled_type_counts"]["1"], 1)
            self.assertEqual(summary["map_summary"]["total_features"], 2)
            self.assertEqual(summary["map_summary"]["geometry_type_counts"]["LineString"], 1)


class ThemeMetricsTests(unittest.TestCase):
    def test_compute_theme_metrics_captures_high_value_and_state_proxies(self):
        derive_theme_metrics = load_module(
            "derive_theme_metrics", "scripts/exploration/derive_theme_metrics.py"
        )

        records = [
            {
                "id": 1,
                "type": 1,
                "is_moving": 1,
                "velocity": 2.0,
                "heading": 0.0,
                "orientation": 0.0,
                "time_meas": 0,
                "position": {"x": 0.0, "y": 0.0},
            },
            {
                "id": 1,
                "type": 1,
                "is_moving": 1,
                "velocity": 8.0,
                "heading": 0.0,
                "orientation": 0.0,
                "time_meas": 1_000_000,
                "position": {"x": 5.0, "y": 0.0},
            },
            {
                "id": 2,
                "type": 2,
                "is_moving": 0,
                "velocity": 0.0,
                "heading": 0.0,
                "orientation": 1.7,
                "time_meas": 0,
                "position": {"x": 1.0, "y": 1.0},
            },
            {
                "id": 2,
                "type": 2,
                "is_moving": 0,
                "velocity": 0.0,
                "heading": 0.0,
                "orientation": 1.7,
                "time_meas": 11_000_000,
                "position": {"x": 1.0, "y": 1.0},
            },
            {
                "id": 3,
                "type": 1,
                "is_moving": 1,
                "velocity": 1.0,
                "heading": 3.14,
                "orientation": 0.0,
                "time_meas": 15_000_000,
                "position": {"x": 3.0, "y": 0.0},
            },
        ]

        high_value_metrics = derive_theme_metrics.compute_theme_metrics_from_records(
            "high-value", records, bucket_seconds=10
        )
        state_metrics = derive_theme_metrics.compute_theme_metrics_from_records(
            "state", records, bucket_seconds=10
        )

        self.assertEqual(high_value_metrics["sampled_rows"], 5)
        self.assertGreaterEqual(high_value_metrics["hard_acceleration_events"], 1)
        self.assertEqual(high_value_metrics["long_stop_candidate_ids"], 1)
        self.assertGreater(high_value_metrics["heading_conflict_rate"], 0)
        self.assertEqual(state_metrics["congestion_candidate_windows"], 1)
        self.assertGreater(state_metrics["directional_entropy"], 0)


class ReferenceAnalysisTests(unittest.TestCase):
    def test_summarize_reference_document_classifies_focus_and_stack(self):
        analyze_references = load_module(
            "analyze_references", "scripts/exploration/analyze_references.py"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            markdown_path = Path(tmp_dir) / "sample.md"
            markdown_path.write_text(
                "\n".join(
                    [
                        "## 车辆驾驶画像可视分析",
                        "使用的分析工具或开发工具：React, D3, Python",
                        "共计耗费时间（人天）：5X30 人天",
                        "## 模块一：驾驶行为画像视图",
                        "## 模块二：评分系统",
                    ]
                ),
                encoding="utf-8",
            )

            summary = analyze_references.summarize_reference_document(markdown_path)

            self.assertEqual(summary["theme_focus"], "portrait")
            self.assertEqual(summary["person_days"], 150)
            self.assertIn("React", summary["tech_stack"])
            self.assertIn("驾驶行为画像视图", "".join(summary["notable_headings"]))


class DecisionMatrixTests(unittest.TestCase):
    def test_build_decision_matrix_prefers_high_value_when_weighted_score_is_highest(self):
        build_decision_matrix = load_module(
            "build_decision_matrix", "scripts/exploration/build_decision_matrix.py"
        )

        dataset_profile = {
            "generated_at": "2026-03-25T00:00:00Z",
            "themes": {
                "high-value": {
                    "dataset_size_gb": 4.3,
                    "time_range": {"duration_hours": 23.2},
                    "map_summary": {"total_features": 440},
                    "sampled_unique_ids": 13000,
                },
                "portrait": {
                    "dataset_size_gb": 2.9,
                    "time_range": {"duration_hours": 1.0},
                    "map_summary": {"total_features": 1605},
                    "sampled_unique_ids": 25000,
                },
                "state": {
                    "dataset_size_gb": 4.8,
                    "time_range": {"duration_hours": 8.9},
                    "map_summary": {"total_features": 1605},
                    "sampled_unique_ids": 26000,
                },
            },
        }
        theme_metrics = {
            "generated_at": "2026-03-25T00:00:00Z",
            "themes": {
                "high-value": {
                    "scene_story_density": 5.0,
                    "parallel_workstream_count": 5,
                    "implementation_ease_signal": 4.0,
                    "visualization_readiness_signal": 5.0,
                    "scoring_confidence_signal": 4.0,
                },
                "portrait": {
                    "scene_story_density": 4.0,
                    "parallel_workstream_count": 4,
                    "implementation_ease_signal": 5.0,
                    "visualization_readiness_signal": 4.0,
                    "scoring_confidence_signal": 4.5,
                },
                "state": {
                    "scene_story_density": 3.0,
                    "parallel_workstream_count": 4,
                    "implementation_ease_signal": 3.0,
                    "visualization_readiness_signal": 3.0,
                    "scoring_confidence_signal": 3.0,
                },
            },
        }
        reference_summary = {
            "generated_at": "2026-03-25T00:00:00Z",
            "theme_support": {
                "high-value": {"focused_count": 2, "mixed_count": 2, "reusable_pattern_count": 8},
                "portrait": {"focused_count": 1, "mixed_count": 1, "reusable_pattern_count": 5},
                "state": {"focused_count": 1, "mixed_count": 2, "reusable_pattern_count": 6},
            },
        }

        decision = build_decision_matrix.build_decision_matrix(
            dataset_profile, theme_metrics, reference_summary
        )

        self.assertEqual(decision["overall_ranking"][0]["theme"], "high-value")
        self.assertEqual(decision["recommended_theme"], "high-value")
        self.assertEqual(decision["backup_theme"], "portrait")
        self.assertGreater(
            decision["overall_ranking"][0]["weighted_score"],
            decision["overall_ranking"][1]["weighted_score"],
        )


if __name__ == "__main__":
    unittest.main()
