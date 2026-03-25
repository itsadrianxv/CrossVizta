from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "scripts" / "convert_pdfs_to_markdown.py"


def load_module():
    if not MODULE_PATH.exists():
        raise AssertionError(f"missing script: {MODULE_PATH}")

    spec = importlib.util.spec_from_file_location("convert_pdfs_to_markdown", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError(f"unable to load module from {MODULE_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ResolveDirectoriesTests(unittest.TestCase):
    def test_prefers_reference_directory_pair(self):
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp_dir:
            project_root = Path(tmp_dir)
            (project_root / "reference" / "pdf").mkdir(parents=True)

            config = module.resolve_directories(project_root)

            self.assertEqual(config.input_dir, project_root / "reference" / "pdf")
            self.assertEqual(config.output_dir, project_root / "reference" / "markdown")

    def test_falls_back_to_docs_directory_pair(self):
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp_dir:
            project_root = Path(tmp_dir)
            (project_root / "docs" / "pdf").mkdir(parents=True)

            config = module.resolve_directories(project_root)

            self.assertEqual(config.input_dir, project_root / "docs" / "pdf")
            self.assertEqual(config.output_dir, project_root / "docs" / "markdown")


class BuildMarkdownTests(unittest.TestCase):
    def test_appends_picture_analysis_section(self):
        module = load_module()

        base_markdown = "# Title\n\nBody text."
        picture_records = [
            module.PictureRecord(
                index=1,
                self_ref="#/pictures/0",
                asset_path=Path("paper_assets/paper-picture-1.png"),
                caption="Intersection heatmap",
            ),
            module.PictureRecord(
                index=2,
                self_ref="#/pictures/1",
                asset_path=Path("paper_assets/paper-picture-2.png"),
                caption="",
            ),
        ]

        final_markdown = module.build_markdown(base_markdown, picture_records)

        self.assertIn("## Image Analysis", final_markdown)
        self.assertIn("### Image 1", final_markdown)
        self.assertIn("![Image 1](paper_assets/paper-picture-1.png)", final_markdown)
        self.assertIn("**Caption:** Intersection heatmap", final_markdown)
        self.assertIn("**Docling ref:** `#/pictures/0`", final_markdown)
        self.assertIn("### Image 2", final_markdown)
        self.assertIn("No caption extracted.", final_markdown)
        self.assertNotIn("**Description:**", final_markdown)


class ParseArgsTests(unittest.TestCase):
    def test_rejects_enable_picture_description_flag(self):
        module = load_module()

        with patch.object(sys, "argv", ["convert_pdfs_to_markdown.py", "--enable-picture-description"]):
            with self.assertRaises(SystemExit) as error:
                module.parse_args()

        self.assertEqual(error.exception.code, 2)

    def test_rejects_picture_prompt_flag(self):
        module = load_module()

        with patch.object(sys, "argv", ["convert_pdfs_to_markdown.py", "--picture-prompt", "prompt"]):
            with self.assertRaises(SystemExit) as error:
                module.parse_args()

        self.assertEqual(error.exception.code, 2)


class WindowsRuntimeAliasTests(unittest.TestCase):
    def test_contains_non_ascii_detects_chinese_path(self):
        module = load_module()
        self.assertTrue(module.contains_non_ascii(Path("D:/学业/CrossVizta")))
        self.assertFalse(module.contains_non_ascii(Path("D:/CrossVizta")))

    def test_build_ascii_runtime_alias_root_stays_ascii(self):
        module = load_module()

        alias_root = module.build_ascii_runtime_alias_root(Path("D:/学业/CrossVizta"))

        self.assertEqual(alias_root.name[:10], "CrossVizta")
        self.assertFalse(module.contains_non_ascii(alias_root))


class RuntimeEnvironmentTests(unittest.TestCase):
    def test_build_windows_runtime_environment_defaults(self):
        module = load_module()

        runtime_root = Path("D:/CrossViztaEnv")
        defaults = module.build_windows_runtime_environment_defaults(runtime_root)

        self.assertEqual(defaults["HF_HOME"], runtime_root / "hf-cache")
        self.assertEqual(defaults["HF_HUB_CACHE"], runtime_root / "hf-cache" / "hub")
        self.assertEqual(
            defaults["DOCLING_ARTIFACTS_PATH"], runtime_root / "docling-models"
        )
        self.assertEqual(defaults["TEMP"], runtime_root / "tmp")
        self.assertEqual(defaults["TMP"], runtime_root / "tmp")
        self.assertEqual(
            defaults["TESSDATA_PREFIX"], runtime_root / "Tesseract" / "tessdata"
        )

    def test_apply_default_runtime_environment_sets_missing_values(self):
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp_dir:
            runtime_root = Path(tmp_dir)
            with patch.object(module.os, "name", "nt"):
                with patch.dict(os.environ, {}, clear=True):
                    applied = module.apply_default_runtime_environment(runtime_root)

                    self.assertEqual(
                        os.environ["HF_HOME"], str(runtime_root / "hf-cache")
                    )
                    self.assertEqual(
                        os.environ["DOCLING_ARTIFACTS_PATH"],
                        str(runtime_root / "docling-models"),
                    )
                    self.assertEqual(
                        os.environ["TESSDATA_PREFIX"],
                        str(runtime_root / "Tesseract" / "tessdata"),
                    )
                    self.assertEqual(os.environ["HF_ENDPOINT"], module.DEFAULT_HF_ENDPOINT)
                    self.assertEqual(os.environ["HF_HUB_DISABLE_XET"], "1")
                    self.assertIn("HF_HOME", applied)
                    self.assertTrue((runtime_root / "docling-models").exists())
                    self.assertTrue((runtime_root / "tmp").exists())

    def test_apply_default_runtime_environment_keeps_existing_values(self):
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp_dir:
            runtime_root = Path(tmp_dir)
            with patch.object(module.os, "name", "nt"):
                with patch.dict(
                    os.environ,
                    {
                        "HF_HOME": "E:/keep-hf-home",
                        "DOCLING_ARTIFACTS_PATH": "E:/keep-docling-models",
                        "HF_ENDPOINT": "https://example.com",
                    },
                    clear=True,
                ):
                    applied = module.apply_default_runtime_environment(runtime_root)

                    self.assertEqual(os.environ["HF_HOME"], "E:/keep-hf-home")
                    self.assertEqual(
                        os.environ["DOCLING_ARTIFACTS_PATH"],
                        "E:/keep-docling-models",
                    )
                    self.assertEqual(os.environ["HF_ENDPOINT"], "https://example.com")
                    self.assertNotIn("HF_HOME", applied)


if __name__ == "__main__":
    unittest.main()
