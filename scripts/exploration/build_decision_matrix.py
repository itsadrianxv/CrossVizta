from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import exploration_common as common


WEIGHTS = {
    "time_to_high_grade": 0.25,
    "visualization_feasibility": 0.20,
    "parallel_development": 0.20,
    "reference_acceleration": 0.15,
    "implementation_ease": 0.10,
    "git_collaboration": 0.10,
}

TEAM_SPLITS = {
    "high-value": [
        "成员 1：数据清洗与候选场景规则引擎",
        "成员 2：场景回放与地图图层封装",
        "成员 3：高价值场景统计视图与交互筛选",
        "成员 4：故事化分析面板与对比视图",
        "成员 5：整合文案、打磨演示与答辩材料",
    ],
    "portrait": [
        "成员 1：车道匹配与轨迹摘要特征",
        "成员 2：驾驶标签与评分模型",
        "成员 3：个体-群体画像对比视图",
        "成员 4：回放、筛选、联动交互",
        "成员 5：案例分析、报告和答辩材料",
    ],
    "state": [
        "成员 1：时空聚合与流量指标计算",
        "成员 2：拥堵窗口与道路健康度",
        "成员 3：态势总览与趋势视图",
        "成员 4：空间热点、断面与联动筛选",
        "成员 5：结果解释、报告和答辩材料",
    ],
}


def clamp_score(value: float) -> float:
    return common.round_float(max(1.0, min(5.0, value)), 3)


def score_reference_acceleration(support: dict[str, Any]) -> tuple[float, str]:
    focused = int(support.get("focused_count", 0))
    mixed = int(support.get("mixed_count", 0))
    patterns = int(support.get("reusable_pattern_count", 0))
    score = clamp_score(1.2 + focused * 0.9 + mixed * 0.45 + min(patterns / 4, 1.5))
    evidence = (
        f"{focused} 篇强相关范例、{mixed} 篇混合范例、"
        f"{patterns} 个可复用分析/界面模式"
    )
    return score, evidence


def score_implementation_ease(
    theme_name: str, profile: dict[str, Any], metrics: dict[str, Any]
) -> tuple[float, str]:
    if "implementation_ease_signal" in metrics:
        signal = clamp_score(float(metrics["implementation_ease_signal"]))
    else:
        size_penalty = min(float(profile.get("dataset_size_gb", 0.0)) / 6.0, 1.0)
        duration_penalty = min(
            float(profile.get("time_range", {}).get("duration_hours", 0.0)) / 24.0, 1.0
        )
        feature_penalty = min(
            float(profile.get("map_summary", {}).get("total_features", 0.0)) / 1800.0, 1.0
        )
        theme_bonus = {"high-value": 0.55, "portrait": 0.95, "state": 0.2}[theme_name]
        signal = clamp_score(
            5.4 - 1.2 * size_penalty - 1.0 * duration_penalty - 1.4 * feature_penalty + theme_bonus
        )
    evidence = (
        f"数据量 {profile.get('dataset_size_gb', 0)} GB，"
        f"时间跨度 {profile.get('time_range', {}).get('duration_hours', 0)} 小时，"
        f"地图要素 {profile.get('map_summary', {}).get('total_features', 0)} 个"
    )
    return signal, evidence


def score_visualization_feasibility(
    profile: dict[str, Any], metrics: dict[str, Any], support: dict[str, Any]
) -> tuple[float, str]:
    signal = float(metrics.get("visualization_readiness_signal", metrics.get("scene_story_density", 3.0)))
    topology_features = float(profile.get("map_summary", {}).get("total_features", 0.0))
    map_bonus = 5.0 if topology_features <= 600 else 3.6
    reference_bonus = min(
        5.0,
        2.0
        + float(support.get("focused_count", 0)) * 0.6
        + float(support.get("reusable_pattern_count", 0)) * 0.12,
    )
    score = clamp_score(signal * 0.45 + map_bonus * 0.35 + reference_bonus * 0.20)
    evidence = (
        f"场景/故事密度信号 {metrics.get('scene_story_density', signal)}，"
        f"地图拓扑 {int(topology_features)} 个要素，"
        f"参考视图模式 {support.get('reusable_pattern_count', 0)} 个"
    )
    return score, evidence


def score_parallel_development(
    theme_name: str, profile: dict[str, Any], metrics: dict[str, Any], support: dict[str, Any]
) -> tuple[float, str]:
    workstreams = int(metrics.get("parallel_workstream_count", len(TEAM_SPLITS[theme_name])))
    coupling_penalty = {"high-value": 0.0, "portrait": 0.2, "state": 0.45}[theme_name]
    map_penalty = 0.4 if int(profile.get("map_summary", {}).get("total_features", 0)) > 1500 else 0.0
    support_bonus = min(
        0.45,
        (float(support.get("focused_count", 0)) + float(support.get("mixed_count", 0))) * 0.15,
    )
    score = clamp_score(2.0 + workstreams * 0.5 - coupling_penalty - map_penalty + support_bonus)
    evidence = (
        f"可拆分工作流 {workstreams} 条，"
        f"地图复杂度 {profile.get('map_summary', {}).get('topology_complexity_band', 'unknown')}，"
        f"范例支撑 {support.get('focused_count', 0) + support.get('mixed_count', 0)} 篇"
    )
    return score, evidence


def score_git_collaboration(
    parallel_score: float, ease_score: float, reference_score: float
) -> tuple[float, str]:
    score = clamp_score(parallel_score * 0.55 + ease_score * 0.25 + reference_score * 0.20)
    evidence = (
        f"并行开发得分 {parallel_score}，实现难度逆向得分 {ease_score}，"
        f"参考加速得分 {reference_score}"
    )
    return score, evidence


def score_time_to_high_grade(
    visualization_score: float,
    reference_score: float,
    ease_score: float,
    git_score: float,
) -> tuple[float, str]:
    score = clamp_score(
        visualization_score * 0.40
        + reference_score * 0.25
        + ease_score * 0.20
        + git_score * 0.15
    )
    evidence = (
        f"可视化表现 {visualization_score}、参考加速 {reference_score}、"
        f"实现效率 {ease_score}、协作效率 {git_score}"
    )
    return score, evidence


def build_decision_matrix(
    dataset_profile: dict[str, Any],
    theme_metrics: dict[str, Any],
    reference_summary: dict[str, Any],
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for theme_name in common.THEME_ORDER:
        if theme_name not in dataset_profile.get("themes", {}):
            continue
        profile = dataset_profile["themes"][theme_name]
        metrics = theme_metrics.get("themes", {}).get(theme_name, {})
        support = reference_summary.get("theme_support", {}).get(theme_name, {})

        implementation_ease, ease_evidence = score_implementation_ease(
            theme_name, profile, metrics
        )
        reference_acceleration, reference_evidence = score_reference_acceleration(support)
        visualization_feasibility, visualization_evidence = score_visualization_feasibility(
            profile, metrics, support
        )
        parallel_development, parallel_evidence = score_parallel_development(
            theme_name, profile, metrics, support
        )
        git_collaboration, git_evidence = score_git_collaboration(
            parallel_development, implementation_ease, reference_acceleration
        )
        time_to_high_grade, fast_evidence = score_time_to_high_grade(
            visualization_feasibility,
            reference_acceleration,
            implementation_ease,
            git_collaboration,
        )

        weighted_score = common.round_float(
            time_to_high_grade * WEIGHTS["time_to_high_grade"]
            + visualization_feasibility * WEIGHTS["visualization_feasibility"]
            + parallel_development * WEIGHTS["parallel_development"]
            + reference_acceleration * WEIGHTS["reference_acceleration"]
            + implementation_ease * WEIGHTS["implementation_ease"]
            + git_collaboration * WEIGHTS["git_collaboration"],
            4,
        )

        criteria = {
            "time_to_high_grade": {"score": time_to_high_grade, "evidence": fast_evidence},
            "visualization_feasibility": {
                "score": visualization_feasibility,
                "evidence": visualization_evidence,
            },
            "parallel_development": {
                "score": parallel_development,
                "evidence": parallel_evidence,
            },
            "reference_acceleration": {
                "score": reference_acceleration,
                "evidence": reference_evidence,
            },
            "implementation_ease": {"score": implementation_ease, "evidence": ease_evidence},
            "git_collaboration": {"score": git_collaboration, "evidence": git_evidence},
        }
        entries.append(
            {
                "theme": theme_name,
                "label": common.THEME_LABELS[theme_name],
                "weighted_score": weighted_score,
                "difficulty_level": common.round_float(6 - implementation_ease, 3),
                "criteria": criteria,
                "team_split": TEAM_SPLITS[theme_name],
            }
        )

    entries.sort(key=lambda item: item["weighted_score"], reverse=True)
    overall_ranking = [
        {"theme": entry["theme"], "label": entry["label"], "weighted_score": entry["weighted_score"]}
        for entry in entries
    ]

    rankings = {
        "difficulty_easiest_first": [
            {
                "theme": entry["theme"],
                "label": entry["label"],
                "implementation_ease_score": entry["criteria"]["implementation_ease"]["score"],
                "difficulty_level": entry["difficulty_level"],
            }
            for entry in sorted(
                entries,
                key=lambda item: item["criteria"]["implementation_ease"]["score"],
                reverse=True,
            )
        ],
        "visualization_feasibility": [
            {
                "theme": entry["theme"],
                "label": entry["label"],
                "score": entry["criteria"]["visualization_feasibility"]["score"],
            }
            for entry in sorted(
                entries,
                key=lambda item: item["criteria"]["visualization_feasibility"]["score"],
                reverse=True,
            )
        ],
        "parallel_development": [
            {
                "theme": entry["theme"],
                "label": entry["label"],
                "score": entry["criteria"]["parallel_development"]["score"],
            }
            for entry in sorted(
                entries,
                key=lambda item: item["criteria"]["parallel_development"]["score"],
                reverse=True,
            )
        ],
        "reference_acceleration": [
            {
                "theme": entry["theme"],
                "label": entry["label"],
                "score": entry["criteria"]["reference_acceleration"]["score"],
            }
            for entry in sorted(
                entries,
                key=lambda item: item["criteria"]["reference_acceleration"]["score"],
                reverse=True,
            )
        ],
        "git_collaboration": [
            {
                "theme": entry["theme"],
                "label": entry["label"],
                "score": entry["criteria"]["git_collaboration"]["score"],
            }
            for entry in sorted(
                entries,
                key=lambda item: item["criteria"]["git_collaboration"]["score"],
                reverse=True,
            )
        ],
        "time_to_high_grade": [
            {
                "theme": entry["theme"],
                "label": entry["label"],
                "score": entry["criteria"]["time_to_high_grade"]["score"],
            }
            for entry in sorted(
                entries,
                key=lambda item: item["criteria"]["time_to_high_grade"]["score"],
                reverse=True,
            )
        ],
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "weights": WEIGHTS,
        "themes": entries,
        "overall_ranking": overall_ranking,
        "recommended_theme": entries[0]["theme"] if entries else None,
        "backup_theme": entries[1]["theme"] if len(entries) > 1 else None,
        "rankings": rankings,
    }


def render_markdown_table(decision: dict[str, Any]) -> str:
    header = [
        "| 主题 | 总分 | 高分路径 | 可视化表现 | 并行开发 | 范例加速 | 实现难度逆向 | Git 协作 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = []
    for entry in decision["themes"]:
        criteria = entry["criteria"]
        rows.append(
            "| "
            + " | ".join(
                [
                    entry["label"],
                    f"{entry['weighted_score']:.4f}",
                    f"{criteria['time_to_high_grade']['score']:.3f}",
                    f"{criteria['visualization_feasibility']['score']:.3f}",
                    f"{criteria['parallel_development']['score']:.3f}",
                    f"{criteria['reference_acceleration']['score']:.3f}",
                    f"{criteria['implementation_ease']['score']:.3f}",
                    f"{criteria['git_collaboration']['score']:.3f}",
                ]
            )
            + " |"
        )
    recommendation = (
        f"\n\n推荐主题：**{common.THEME_LABELS.get(decision['recommended_theme'], decision['recommended_theme'])}**\n\n"
        f"备选主题：**{common.THEME_LABELS.get(decision['backup_theme'], decision['backup_theme'])}**"
    )
    return "\n".join(header + rows) + recommendation


def csv_rows_from_decision(decision: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for entry in decision["themes"]:
        criteria = entry["criteria"]
        rows.append(
            {
                "theme": entry["theme"],
                "label": entry["label"],
                "weighted_score": entry["weighted_score"],
                "time_to_high_grade": criteria["time_to_high_grade"]["score"],
                "visualization_feasibility": criteria["visualization_feasibility"]["score"],
                "parallel_development": criteria["parallel_development"]["score"],
                "reference_acceleration": criteria["reference_acceleration"]["score"],
                "implementation_ease": criteria["implementation_ease"]["score"],
                "git_collaboration": criteria["git_collaboration"]["score"],
                "difficulty_level": entry["difficulty_level"],
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the final theme decision matrix.")
    common.add_common_cli_args(parser, "scripts/exploration/output/decision_matrix.json")
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path("scripts/exploration/output/dataset_profile.json"),
        help="Path to dataset_profile.json",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("scripts/exploration/output/theme_metrics.json"),
        help="Path to theme_metrics.json",
    )
    parser.add_argument(
        "--references",
        type=Path,
        default=Path("scripts/exploration/output/reference_summary.json"),
        help="Path to reference_summary.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_profile = common.load_json(args.profile)
    theme_metrics = common.load_json(args.metrics)
    reference_summary = common.load_json(args.references)

    selected_themes = common.parse_theme_selection(args.theme)
    if args.theme != "all":
        dataset_profile["themes"] = {
            theme: dataset_profile["themes"][theme]
            for theme in selected_themes
            if theme in dataset_profile.get("themes", {})
        }
        theme_metrics["themes"] = {
            theme: theme_metrics["themes"][theme]
            for theme in selected_themes
            if theme in theme_metrics.get("themes", {})
        }
        reference_summary["theme_support"] = {
            theme: reference_summary["theme_support"][theme]
            for theme in selected_themes
            if theme in reference_summary.get("theme_support", {})
        }

    decision = build_decision_matrix(dataset_profile, theme_metrics, reference_summary)
    common.write_json(args.out, decision)
    common.write_csv(
        args.out.with_suffix(".csv"),
        [
            "theme",
            "label",
            "weighted_score",
            "time_to_high_grade",
            "visualization_feasibility",
            "parallel_development",
            "reference_acceleration",
            "implementation_ease",
            "git_collaboration",
            "difficulty_level",
        ],
        csv_rows_from_decision(decision),
    )
    common.write_markdown(args.out.with_suffix(".md"), render_markdown_table(decision))


if __name__ == "__main__":
    main()
