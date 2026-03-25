from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import exploration_common as common


FOCUS_KEYWORDS = {
    "high-value": {
        "高价值场景": 3,
        "场景还原": 2,
        "超速": 1,
        "急加": 1,
        "急减": 1,
        "逆行": 1,
        "横穿": 1,
        "切入": 1,
        "切出": 1,
    },
    "portrait": {
        "驾驶画像": 3,
        "画像": 1,
        "评分": 2,
        "评级": 2,
        "驾驶风格": 2,
        "行为画像": 2,
    },
    "state": {
        "交通态势": 3,
        "拥堵": 2,
        "健康度": 2,
        "流量": 1,
        "排队": 1,
        "断面": 1,
        "态势": 2,
    },
}

PATTERN_MAP = {
    "场景还原": "scene replay",
    "3D": "3d reconstruction",
    "热力图": "heatmap",
    "雷达图": "radar profiling",
    "聚类": "trajectory clustering",
    "平行坐标": "parallel coordinates",
    "评分": "scoring system",
    "仿真": "simulation view",
    "OD": "od flow view",
    "时间轴": "timeline control",
    "拥堵": "congestion analysis",
}


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_person_days(text: str) -> int | None:
    match = re.search(r"共计耗费时间.*?([0-9]+(?:\s*[xX*]\s*[0-9]+)?)\s*人天", text)
    if not match:
        return None
    expression = match.group(1).replace(" ", "")
    if any(symbol in expression for symbol in "xX*"):
        factors = [int(part) for part in re.split(r"[xX*]", expression) if part]
        result = 1
        for factor in factors:
            result *= factor
        return result
    return int(expression)


def extract_tech_stack(text: str) -> list[str]:
    match = re.search(r"使用的分析工具或开发工具.*?[：:]\s*(.+)", text)
    if not match:
        return []
    raw = normalize_space(match.group(1))
    separators = re.split(r"[，,、/]|(?:\s{2,})", raw)
    tools = []
    for item in separators:
        cleaned = item.strip().strip("。.;；")
        if cleaned and cleaned not in tools:
            tools.append(cleaned)
    return tools


def collect_notable_headings(text: str) -> list[str]:
    headings = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            headings.append(stripped.removeprefix("## ").strip())
    return headings[:16]


def classify_theme_focus(text: str) -> tuple[str, dict[str, int], list[str]]:
    scores = {}
    for theme, weights in FOCUS_KEYWORDS.items():
        scores[theme] = sum(text.count(keyword) * weight for keyword, weight in weights.items())
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    dominant_themes = [theme for theme, score in ranked if score > 0]
    if not dominant_themes:
        return "mixed", scores, []
    if len(ranked) > 1 and ranked[1][1] >= ranked[0][1] * 0.65:
        return "mixed", scores, dominant_themes[:2]
    return ranked[0][0], scores, dominant_themes[:2]


def infer_reusable_patterns(text: str) -> list[str]:
    patterns = []
    for keyword, label in PATTERN_MAP.items():
        if keyword in text and label not in patterns:
            patterns.append(label)
    return patterns


def summarize_reference_document(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    theme_focus, theme_scores, dominant_themes = classify_theme_focus(text)
    headings = collect_notable_headings(text)
    reusable_patterns = infer_reusable_patterns(text)
    return {
        "file": path.name,
        "theme_focus": theme_focus,
        "dominant_themes": dominant_themes,
        "theme_scores": theme_scores,
        "person_days": parse_person_days(text),
        "tech_stack": extract_tech_stack(text),
        "notable_headings": headings,
        "reusable_patterns": reusable_patterns,
    }


def aggregate_reference_support(documents: list[dict[str, Any]]) -> dict[str, Any]:
    support: dict[str, dict[str, Any]] = {}
    for theme_name in common.THEME_ORDER:
        support[theme_name] = {
            "focused_count": 0,
            "mixed_count": 0,
            "documents": [],
            "reusable_patterns": Counter(),
            "reusable_pattern_count": 0,
            "avg_person_days": 0.0,
        }

    person_days_by_theme: dict[str, list[int]] = defaultdict(list)
    for document in documents:
        if document["theme_focus"] == "mixed":
            target_themes = document["dominant_themes"]
            counter_key = "mixed_count"
        else:
            target_themes = [document["theme_focus"]]
            counter_key = "focused_count"

        for theme_name in target_themes:
            if theme_name not in support:
                continue
            support[theme_name][counter_key] += 1
            support[theme_name]["documents"].append(document["file"])
            support[theme_name]["reusable_patterns"].update(document["reusable_patterns"])
            if document.get("person_days"):
                person_days_by_theme[theme_name].append(document["person_days"])

    for theme_name, theme_support in support.items():
        theme_support["documents"] = sorted(theme_support["documents"])
        theme_support["reusable_patterns"] = dict(
            sorted(theme_support["reusable_patterns"].items())
        )
        theme_support["reusable_pattern_count"] = len(theme_support["reusable_patterns"])
        theme_support["avg_person_days"] = common.round_float(
            common.mean_or_zero(person_days_by_theme[theme_name]), 2
        )

    return support


def build_reference_summary(theme_names: list[str], max_files: int | None = None) -> dict[str, Any]:
    context = common.resolve_repo_context()
    markdown_files = sorted(context.reference_root.glob("*.md"))
    if max_files is not None and max_files > 0:
        markdown_files = markdown_files[:max_files]

    documents = [summarize_reference_document(path) for path in markdown_files]
    support = aggregate_reference_support(documents)
    filtered_support = {theme_name: support[theme_name] for theme_name in theme_names}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_root": str(context.reference_root),
        "documents": documents,
        "theme_support": filtered_support,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze reference solution markdown files.")
    common.add_common_cli_args(parser, "scripts/exploration/output/reference_summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_reference_summary(
        common.parse_theme_selection(args.theme), max_files=args.max_files
    )
    common.write_json(args.out, payload)


if __name__ == "__main__":
    main()
