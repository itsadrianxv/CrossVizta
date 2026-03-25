from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Iterable


DEFAULT_PICTURE_PROMPT = (
    "Describe the traffic scene in detail. "
    "Focus on vehicles, pedestrians, interactions, and potential risks."
)
DEFAULT_DIRECTORY_PAIRS = (
    ("reference/pdf", "reference/markdown"),
    ("docs/pdf", "docs/markdown"),
)
DEFAULT_WINDOWS_RUNTIME_ROOT = Path("D:/CrossViztaEnv")
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
DEFAULT_TESSERACT_LANGS = ("chi_sim", "eng")
ASCII_RUNTIME_ENV = "CROSSVIZTA_DOCLING_ASCII_READY"


@dataclass(frozen=True)
class DirectoryConfig:
    input_dir: Path
    output_dir: Path


@dataclass(frozen=True)
class PictureRecord:
    index: int
    self_ref: str
    asset_path: Path | None
    caption: str
    description: str


def contains_non_ascii(path_or_text: Path | str) -> bool:
    return any(ord(character) > 127 for character in str(path_or_text))


def build_ascii_runtime_alias_root(project_root: Path) -> Path:
    safe_name = "".join(
        character
        for character in project_root.name
        if character.isascii() and (character.isalnum() or character in "-_")
    )
    safe_name = safe_name or "workspace"
    digest = hashlib.sha1(str(project_root).encode("utf-8")).hexdigest()[:8]
    return Path(tempfile.gettempdir()) / "docling-ascii" / f"{safe_name}-{digest}"


def maybe_relaunch_via_ascii_alias(project_root: Path, cli_args: list[str]) -> int | None:
    if os.name != "nt" or os.environ.get(ASCII_RUNTIME_ENV) == "1":
        return None

    try:
        import docling_parse
    except ImportError:
        return None

    if not contains_non_ascii(Path(docling_parse.__file__)):
        return None

    alias_root = build_ascii_runtime_alias_root(project_root)
    ensure_windows_junction(alias_root=alias_root, target_root=project_root)

    current_executable = Path(sys.executable)
    try:
        relative_executable = current_executable.relative_to(project_root)
        alias_python = alias_root / relative_executable
    except ValueError:
        alias_python = current_executable

    script_path = Path(__file__)
    try:
        relative_script = script_path.relative_to(project_root)
        alias_script = alias_root / relative_script
    except ValueError:
        alias_script = script_path

    if not alias_python.exists():
        raise FileNotFoundError(
            f"ASCII runtime interpreter not found: {alias_python}"
        )

    env = os.environ.copy()
    env[ASCII_RUNTIME_ENV] = "1"

    print(
        "Detected a non-ASCII Docling installation path on Windows. "
        f"Re-launching via ASCII alias: {alias_root}"
    )
    completed = subprocess.run(
        [str(alias_python), str(alias_script), *cli_args],
        env=env,
        check=False,
    )
    return completed.returncode


def ensure_windows_junction(alias_root: Path, target_root: Path) -> None:
    alias_root.parent.mkdir(parents=True, exist_ok=True)

    if alias_root.exists():
        if alias_root.samefile(target_root):
            return
        raise RuntimeError(
            f"ASCII runtime alias already exists and points elsewhere: {alias_root}"
        )

    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(alias_root), str(target_root)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip()
        stdout = result.stdout.strip()
        detail = stderr or stdout or "mklink returned a non-zero exit code."
        raise RuntimeError(f"Failed to create ASCII runtime alias: {detail}")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Convert a directory of PDFs into agent-friendly Markdown with Docling."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=project_root,
        help="Repository root used to resolve default input/output directories.",
    )
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=None,
        help="Base directory for HF cache, Docling artifacts, temp files, and Tesseract data.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing source PDFs. Defaults to reference/pdf or docs/pdf.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory that will receive generated Markdown files.",
    )
    parser.add_argument(
        "--enable-picture-description",
        action="store_true",
        help="Enable Granite VLM picture descriptions.",
    )
    parser.add_argument(
        "--picture-prompt",
        default=DEFAULT_PICTURE_PROMPT,
        help="Prompt used when Granite generates picture descriptions.",
    )
    parser.add_argument(
        "--enable-ocr",
        action="store_true",
        help="Enable OCR with Tesseract CLI.",
    )
    parser.add_argument(
        "--enable-table-structure",
        action="store_true",
        help="Enable table structure recognition.",
    )
    parser.add_argument(
        "--disable-backend-text",
        action="store_true",
        help="Disable backend text extraction fallback.",
    )
    parser.add_argument(
        "--hf-endpoint",
        default=None,
        help="Optional Hugging Face endpoint override, for example https://hf-mirror.com.",
    )
    parser.add_argument(
        "--ocr-langs",
        default=",".join(DEFAULT_TESSERACT_LANGS),
        help="Comma-separated Tesseract OCR languages, for example chi_sim,eng.",
    )
    parser.add_argument(
        "--tesseract-cmd",
        type=Path,
        default=None,
        help="Optional path to the Tesseract executable.",
    )
    parser.add_argument(
        "--tessdata-dir",
        type=Path,
        default=None,
        help="Optional path to the Tesseract tessdata directory.",
    )
    parser.add_argument(
        "--force-full-page-ocr",
        action="store_true",
        help="Force Tesseract to OCR the full page instead of selected bitmap regions only.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip PDFs whose Markdown output already exists.",
    )
    return parser.parse_args()


def build_windows_runtime_environment_defaults(runtime_root: Path) -> dict[str, Path]:
    runtime_root = runtime_root.expanduser()
    return {
        "HF_HOME": runtime_root / "hf-cache",
        "HF_HUB_CACHE": runtime_root / "hf-cache" / "hub",
        "DOCLING_ARTIFACTS_PATH": runtime_root / "docling-models",
        "TEMP": runtime_root / "tmp",
        "TMP": runtime_root / "tmp",
        "TESSDATA_PREFIX": runtime_root / "Tesseract" / "tessdata",
    }


def apply_default_runtime_environment(runtime_root: Path | None = None) -> dict[str, str]:
    if os.name != "nt":
        return {}

    root = (runtime_root or DEFAULT_WINDOWS_RUNTIME_ROOT).expanduser()
    defaults = build_windows_runtime_environment_defaults(root)
    applied: dict[str, str] = {}

    for env_key, path in defaults.items():
        if not os.environ.get(env_key):
            os.environ[env_key] = str(path)
            applied[env_key] = str(path)

    for path in defaults.values():
        path.mkdir(parents=True, exist_ok=True)

    if not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = DEFAULT_HF_ENDPOINT
        applied["HF_ENDPOINT"] = DEFAULT_HF_ENDPOINT

    if not os.environ.get("HF_HUB_DISABLE_XET"):
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        applied["HF_HUB_DISABLE_XET"] = "1"

    if not os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING"):
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        applied["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    return applied


def resolve_directories(
    project_root: Path,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
) -> DirectoryConfig:
    project_root = project_root.resolve()
    resolved_input = _resolve_optional_path(project_root, input_dir)
    resolved_output = _resolve_optional_path(project_root, output_dir)

    if resolved_input and resolved_output:
        return DirectoryConfig(input_dir=resolved_input, output_dir=resolved_output)

    if resolved_input and not resolved_output:
        return DirectoryConfig(
            input_dir=resolved_input,
            output_dir=_derive_output_dir(resolved_input),
        )

    if resolved_output and not resolved_input:
        return DirectoryConfig(
            input_dir=_derive_input_dir(resolved_output),
            output_dir=resolved_output,
        )

    for input_rel, output_rel in DEFAULT_DIRECTORY_PAIRS:
        candidate_input = project_root / input_rel
        if candidate_input.exists():
            return DirectoryConfig(
                input_dir=candidate_input,
                output_dir=project_root / output_rel,
            )

    return DirectoryConfig(
        input_dir=project_root / DEFAULT_DIRECTORY_PAIRS[0][0],
        output_dir=project_root / DEFAULT_DIRECTORY_PAIRS[0][1],
    )


def _resolve_optional_path(project_root: Path, path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else (project_root / path).resolve()


def _derive_output_dir(input_dir: Path) -> Path:
    if input_dir.name.lower() == "pdf":
        return input_dir.parent / "markdown"
    return input_dir.parent / f"{input_dir.name}-markdown"


def _derive_input_dir(output_dir: Path) -> Path:
    if output_dir.name.lower() == "markdown":
        return output_dir.parent / "pdf"
    return output_dir.parent / "pdf"


def patch_huggingface_symlink_support() -> None:
    if os.name != "nt":
        return

    try:
        import huggingface_hub.file_download as file_download
    except ImportError:
        return

    file_download._are_symlinks_supported_in_dir.clear()
    file_download.are_symlinks_supported = lambda cache_dir=None: False


def _resolve_runtime_path(project_root: Path, path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else (project_root / path).resolve()


def resolve_artifacts_path(project_root: Path) -> Path | None:
    env_value = os.environ.get("DOCLING_ARTIFACTS_PATH")
    if not env_value:
        return None
    artifacts_path = Path(env_value)
    if not artifacts_path.is_absolute():
        artifacts_path = (project_root / artifacts_path).resolve()
    artifacts_path.mkdir(parents=True, exist_ok=True)
    return artifacts_path


def resolve_tesseract_command(
    project_root: Path,
    explicit_cmd: Path | None = None,
) -> str:
    if explicit_cmd is not None:
        return str(_resolve_runtime_path(project_root, explicit_cmd))

    tessdata_prefix = os.environ.get("TESSDATA_PREFIX")
    if tessdata_prefix:
        tessdata_dir = Path(tessdata_prefix)
        candidate = tessdata_dir.parent / "tesseract.exe"
        if candidate.exists():
            return str(candidate)

    default_candidate = DEFAULT_WINDOWS_RUNTIME_ROOT / "Tesseract" / "tesseract.exe"
    if os.name == "nt" and default_candidate.exists():
        return str(default_candidate)

    return "tesseract"


def resolve_tessdata_dir(
    project_root: Path,
    explicit_dir: Path | None = None,
) -> Path | None:
    if explicit_dir is not None:
        resolved = _resolve_runtime_path(project_root, explicit_dir)
        if resolved is not None:
            resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    env_value = os.environ.get("TESSDATA_PREFIX")
    if not env_value:
        return None
    tessdata_dir = Path(env_value)
    tessdata_dir.mkdir(parents=True, exist_ok=True)
    return tessdata_dir


def parse_ocr_languages(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def build_converter(
    *,
    project_root: Path,
    enable_picture_description: bool,
    picture_prompt: str,
    enable_ocr: bool,
    enable_table_structure: bool,
    force_backend_text: bool,
    ocr_languages: list[str],
    tesseract_cmd: Path | None,
    tessdata_dir: Path | None,
    force_full_page_ocr: bool,
    artifacts_path: Path | None,
):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TesseractCliOcrOptions,
        granite_picture_description,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions()
    pipeline_options.artifacts_path = artifacts_path
    pipeline_options.generate_picture_images = True
    pipeline_options.do_ocr = enable_ocr
    pipeline_options.do_table_structure = enable_table_structure
    pipeline_options.force_backend_text = force_backend_text
    pipeline_options.do_picture_description = enable_picture_description

    if enable_ocr:
        resolved_tessdata_dir = resolve_tessdata_dir(project_root, tessdata_dir)
        pipeline_options.ocr_options = TesseractCliOcrOptions(
            lang=ocr_languages,
            tesseract_cmd=resolve_tesseract_command(project_root, tesseract_cmd),
            path=None if resolved_tessdata_dir is None else str(resolved_tessdata_dir),
            force_full_page_ocr=force_full_page_ocr,
        )

    if enable_picture_description:
        picture_description_options = deepcopy(granite_picture_description)
        picture_description_options.prompt = picture_prompt
        pipeline_options.picture_description_options = picture_description_options

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def iter_pdf_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.glob("*.pdf") if path.is_file())


def export_picture_records(doc, pdf_stem: str, markdown_output_path: Path) -> list[PictureRecord]:
    asset_dir = markdown_output_path.parent / f"{pdf_stem}_assets"
    records: list[PictureRecord] = []

    for index, picture in enumerate(getattr(doc, "pictures", []), start=1):
        asset_path = _save_picture_image(
            picture=picture,
            doc=doc,
            asset_dir=asset_dir,
            file_stem=pdf_stem,
            index=index,
            markdown_output_path=markdown_output_path,
        )
        records.append(
            PictureRecord(
                index=index,
                self_ref=str(getattr(picture, "self_ref", f"#/pictures/{index - 1}")),
                asset_path=asset_path,
                caption=_safe_caption_text(picture, doc),
                description=_safe_picture_description(picture),
            )
        )

    return records


def _save_picture_image(
    picture,
    doc,
    asset_dir: Path,
    file_stem: str,
    index: int,
    markdown_output_path: Path,
) -> Path | None:
    get_image = getattr(picture, "get_image", None)
    if get_image is None:
        return None

    image = get_image(doc)
    if image is None:
        return None

    asset_dir.mkdir(parents=True, exist_ok=True)
    saved_path = asset_dir / f"{file_stem}-picture-{index}.png"
    image.save(saved_path)
    return saved_path.relative_to(markdown_output_path.parent)


def _safe_caption_text(picture, doc) -> str:
    caption_text = getattr(picture, "caption_text", None)
    if caption_text is None:
        return ""
    return str(caption_text(doc=doc) or "").strip()


def _safe_picture_description(picture) -> str:
    meta = getattr(picture, "meta", None)
    description = getattr(meta, "description", None)
    text = getattr(description, "text", "")
    return str(text or "").strip()


def build_markdown(base_markdown: str, picture_records: Iterable[PictureRecord]) -> str:
    records = list(picture_records)
    cleaned_markdown = base_markdown.rstrip()

    if not records:
        return cleaned_markdown + "\n"

    sections = [cleaned_markdown, "", "---", "", "## Image Analysis"]

    for record in records:
        sections.append("")
        sections.append(f"### Image {record.index}")
        if record.asset_path is not None:
            sections.append(f"![Image {record.index}]({record.asset_path.as_posix()})")
            sections.append("")
        sections.append(f"**Docling ref:** `{record.self_ref}`")
        sections.append("")
        sections.append(f"**Caption:** {record.caption or 'No caption extracted.'}")
        sections.append("")
        sections.append(
            f"**Description:** {record.description or 'No AI description generated.'}"
        )

    sections.append("")
    return "\n".join(sections)


def convert_pdf(converter, pdf_path: Path, output_dir: Path) -> Path:
    conversion_result = converter.convert(str(pdf_path))
    doc = conversion_result.document

    base_markdown = doc.export_to_markdown()
    output_path = output_dir / f"{pdf_path.stem}.md"
    picture_records = export_picture_records(doc, pdf_path.stem, output_path)

    header = (
        f"> Source PDF: `{pdf_path.name}`\n"
        "> Generated with Docling for agent-friendly Markdown consumption.\n\n"
    )
    final_markdown = build_markdown(header + base_markdown, picture_records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(final_markdown, encoding="utf-8")
    return output_path


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    apply_default_runtime_environment(args.runtime_root)

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint.rstrip("/")

    relaunch_exit_code = maybe_relaunch_via_ascii_alias(
        project_root=project_root,
        cli_args=sys.argv[1:],
    )
    if relaunch_exit_code is not None:
        return relaunch_exit_code

    config = resolve_directories(
        project_root=project_root,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
    )

    if not config.input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {config.input_dir}"
        )

    pdf_files = iter_pdf_files(config.input_dir)
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {config.input_dir}")

    config.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Project root: {project_root}")
    print(f"Input directory: {config.input_dir}")
    print(f"Output directory: {config.output_dir}")
    print(f"Found {len(pdf_files)} PDF file(s).")

    patch_huggingface_symlink_support()
    converter = build_converter(
        project_root=project_root,
        enable_picture_description=args.enable_picture_description,
        picture_prompt=args.picture_prompt,
        enable_ocr=args.enable_ocr,
        enable_table_structure=args.enable_table_structure,
        force_backend_text=not args.disable_backend_text,
        ocr_languages=parse_ocr_languages(args.ocr_langs),
        tesseract_cmd=args.tesseract_cmd,
        tessdata_dir=args.tessdata_dir,
        force_full_page_ocr=args.force_full_page_ocr,
        artifacts_path=resolve_artifacts_path(project_root),
    )

    converted_count = 0
    for pdf_path in pdf_files:
        output_path = config.output_dir / f"{pdf_path.stem}.md"

        if args.skip_existing and output_path.exists():
            print(f"Skipping existing file: {output_path.name}")
            continue

        print(f"Converting: {pdf_path.name}")
        final_path = convert_pdf(converter, pdf_path, config.output_dir)
        print(f"Saved: {final_path}")
        converted_count += 1

    print(f"Completed {converted_count} conversion(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
