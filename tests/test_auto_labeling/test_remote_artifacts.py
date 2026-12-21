import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from time import perf_counter
from unittest.mock import Mock, patch

import cv2
import numpy as np

from anylabeling.services.auto_labeling.remote_server import RemoteServer
from anylabeling.services.auto_labeling.utils.generation_history import (
    GenerationHistory,
)


class TestRemoteArtifacts(unittest.TestCase):
    def test_fill_keeps_versions_and_reuses_only_the_selected_input(self):
        with patch(
            "anylabeling.services.auto_labeling.model.get_config",
            return_value={"remote_server_settings": {}},
        ):
            model = RemoteServer(
                {"type": "remote_server", "display_name": "Remote Server"},
                Mock(),
            )
        model.models_info["other_inpaint"] = {
            "capabilities": {"image_generation": True}
        }
        model.set_model_id("other_inpaint")
        model.set_auto_labeling_marks(
            [{"type": "rectangle", "label": 1, "data": [0, 0, 2, 2]}]
        )
        _, png = cv2.imencode(".png", np.zeros((2, 2, 3), np.uint8))
        content = base64.b64encode(png).decode()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "anylabeling.services.auto_labeling.remote_server.get_work_directory",
                return_value=folder,
            ),
            patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post"
            ) as post,
        ):
            source = Path(folder) / "dataset" / "input.jpg"
            source.parent.mkdir()
            source.write_bytes(b"source")
            post.return_value.json.return_value = {
                "data": {
                    "artifacts": [
                        {
                            "kind": "generated",
                            "png_base64": content,
                            "parameters": {"seed": 42},
                            "metrics": {"inference_time_ms": 10},
                        }
                    ]
                }
            }
            result = model.predict_shapes(object(), str(source), "A cup.")
            self.assertTrue(result.preview_only)
            self.assertFalse(result.replace)
            first = model.get_preview_path(str(source))
            model.generation_input = first
            model.predict_shapes(object(), str(source), "A vase.")
            payload = post.call_args.kwargs["json"]
            self.assertEqual(
                payload["image"], "data:image/png;base64," + content
            )
            self.assertEqual(payload["params"]["text_prompt"], "A vase.")
            self.assertEqual(payload["params"]["marks"], model.marks)
            history = model.get_generations(str(source))
            self.assertEqual(list(history.values()), ["A cup.", "A vase."])
            paths = list(history)
            self.assertEqual(len(set(paths)), 2)
            self.assertTrue(all(Path(path).is_file() for path in paths))
            self.assertEqual(list(source.parent.iterdir()), [source])
            output = Path(folder) / "generations" / "other_inpaint"
            self.assertEqual(
                set(output.glob("*/input/*.png")), set(map(Path, paths))
            )
            file = Path(first).parent / "history.json"
            record = json.loads(file.read_text(encoding="utf-8"))
            self.assertEqual(
                record["source"]["absolute_path"], str(source.resolve())
            )
            self.assertEqual(record["model"]["id"], "other_inpaint")
            initial, edit = record["results"]
            self.assertEqual(initial["filename"], "000001.png")
            self.assertIsNone(initial["parent_id"])
            self.assertEqual(edit["parent_id"], initial["id"])
            self.assertEqual(edit["marks"], model.marks)
            self.assertEqual(edit["prompt"], "A vase.")
            self.assertEqual(edit["parameters"]["seed"], 42)
            self.assertEqual(edit["metrics"]["inference_time_ms"], 10)
            self.assertGreater(edit["metrics"]["total_time_ms"], 0)
            self.assertEqual(record["updated_at"], edit["created_at"])
            with patch(
                "anylabeling.services.auto_labeling.model.get_config",
                return_value={"remote_server_settings": {}},
            ):
                reloaded = RemoteServer(
                    {"type": "remote_server", "display_name": "Remote Server"},
                    Mock(),
                )
            reloaded.models_info = model.models_info
            reloaded.set_model_id("other_inpaint")
            self.assertEqual(reloaded.get_generations(str(source)), history)
            self.assertEqual(reloaded.get_preview_path(str(source)), paths[-1])
            self.assertFalse(
                reloaded.get_generations(str(Path(folder) / source.name))
            )
            self.assertEqual(source.read_bytes(), b"source")
            self.assertFalse(
                model.get_generations(str(source.with_name("b.jpg")))
            )
            post.return_value.json.return_value = {"data": {}}
            with self.assertRaises(RuntimeError):
                model.predict_shapes(object(), str(source), "A cup.")
            self.assertEqual(model.get_preview_path(str(source)), paths[-1])
            Path(paths[1]).unlink()
            self.assertEqual(reloaded.get_preview_path(str(source)), first)
            file.write_text("invalid")
            self.assertFalse(reloaded.get_generations(str(source)))

    def test_generation_locations_and_safe_templates(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder).resolve()
            source = workspace / "ds" / "images" / "frame.jpg"
            info = {"generation": {"output_dir": "${dataset_dir}/${model_id}"}}
            history = GenerationHistory(folder, source, "test", info)
            self.assertEqual(
                history.directory, workspace / "ds" / "test" / "frame"
            )
            self.assertFalse(history.previews())
            self.assertFalse(history.directory.exists())
            info["generation"][
                "output_dir"
            ] = "${Workspace}/custom/${model_id}/${image_stem}"
            custom = GenerationHistory(folder, source, "test", info)
            self.assertEqual(
                custom.directory, workspace / "custom" / "test" / "frame"
            )
            for suggestion in (
                "../../escape",
                str(workspace / "bad"),
                "${Workspace}/../${model_id}",
                "${dataset_dir}/..\\bad/${model_id}",
            ):
                info["generation"]["output_dir"] = suggestion
                history = GenerationHistory(folder, source, "test", info)
                self.assertTrue(
                    history.directory.is_relative_to(
                        workspace / "generations" / "test"
                    )
                )
            with self.assertRaises(ValueError):
                GenerationHistory(folder, source, "../test", info)

    def test_history_preserves_branches_and_rolls_back_failed_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            history = GenerationHistory(
                folder, Path(folder) / "images" / "a.jpg", "custom", {}
            )

            def save(parent=None):
                return history.save(
                    b"test",
                    12,
                    10,
                    parent,
                    {"prompt": "A leaf.", "metrics": {}},
                    perf_counter(),
                )

            first = save()
            save(first)
            save(first)
            data = json.loads(history.file.read_text(encoding="utf-8"))
            self.assertEqual(
                [item["parent_id"] for item in data["results"]], [None, 1, 1]
            )
            with patch.object(
                history, "_commit", side_effect=OSError("disk full")
            ):
                with self.assertRaises(OSError):
                    save()
            self.assertEqual(
                json.loads(history.file.read_text(encoding="utf-8")), data
            )
            self.assertFalse((history.directory / "000004.png").exists())
            self.assertEqual(Path(save()).name, "000004.png")

    def test_legacy_history_migrates_once_and_keeps_parents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root / "images" / "abc.jpg"
            key = hashlib.sha256(
                os.fsencode(os.path.normcase(source))
            ).hexdigest()[:20]
            legacy = (
                root / "xanylabeling_data" / "generated" / "flux_fill" / key
            )
            legacy.mkdir(parents=True)
            parent = str(source)
            for i in range(2):
                path = legacy / f"{i}.png"
                path.write_bytes(b"existing")
                path.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "model": "flux_fill",
                            "output_image": path.name,
                            "source_image": str(source),
                            "input_image": parent,
                            "created_at": f"2026-12-2{i}",
                            "text_prompt": str(i),
                            "width": 2,
                            "height": 3,
                        }
                    )
                )
                parent = str(path)
            history = GenerationHistory(root, source, "flux_fill", {})
            self.assertEqual(list(history.previews().values()), ["0", "1"])
            self.assertEqual(len(history.previews()), 2)
            saved = json.loads(history.file.read_text(encoding="utf-8"))
            self.assertEqual(saved["results"][1]["parent_id"], 1)
            self.assertTrue(Path(parent).exists())

    def test_multiple_cutouts_preview_uses_maximum_alpha(self):
        first = np.array(
            [[[10, 20, 30, 200], [40, 50, 60, 0]]], dtype=np.uint8
        )
        second = np.array(
            [[[10, 20, 30, 100], [40, 50, 60, 170]]], dtype=np.uint8
        )
        artifacts = []
        for pixels in (first, second):
            _, encoded = cv2.imencode(".png", pixels)
            artifacts.append(
                {
                    "kind": "cutout",
                    "png_base64": base64.b64encode(encoded).decode(),
                }
            )
        with tempfile.TemporaryDirectory() as folder:
            output = RemoteServer._save_artifacts(
                artifacts, str(Path(folder) / "image.jpg")
            )
            preview = cv2.imread(
                str(output / "preview.png"), cv2.IMREAD_UNCHANGED
            )
            expected = first.copy()
            expected[0, 1] = second[0, 1]
            np.testing.assert_array_equal(preview, expected)

    def test_preview_is_scoped_to_image_model_and_task_and_cleared_on_empty_result(
        self,
    ):
        with patch(
            "anylabeling.services.auto_labeling.model.get_config",
            return_value={"remote_server_settings": {}},
        ):
            model = RemoteServer(
                {"type": "remote_server", "display_name": "Remote Server"},
                Mock(),
            )
        model.set_model_id("wevisone_vl")
        model.set_task("matting")
        _, encoded = cv2.imencode(
            ".png", np.full((2, 2, 4), 128, dtype=np.uint8)
        )
        response = Mock()
        response.json.return_value = {
            "data": {
                "shapes": [],
                "artifacts": [
                    {
                        "kind": "cutout",
                        "png_base64": base64.b64encode(encoded).decode(),
                    }
                ],
            }
        }
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "image.png"
            source.write_bytes(encoded.tobytes())
            with patch(
                "anylabeling.services.auto_labeling.remote_server.requests.post",
                return_value=response,
            ):
                model.predict_shapes(object(), str(source))
                self.assertTrue(
                    Path(model.get_preview_path(str(source))).is_file()
                )
                self.assertIsNone(
                    model.get_preview_path(str(source.with_name("other.png")))
                )
                model.set_task("detection")
                self.assertIsNone(model.get_preview_path(str(source)))
                model.set_task("matting")
                model.set_model_id("other_model")
                self.assertIsNone(model.get_preview_path(str(source)))
                model.set_model_id("wevisone_vl")
                response.json.return_value = {"data": {"shapes": []}}
                model.predict_shapes(object(), str(source))
                self.assertIsNone(model.get_preview_path(str(source)))

    def test_png_alpha_and_existing_exports_are_preserved(self):
        pixels = np.array(
            [[[10, 20, 30, 0], [30, 40, 50, 127]]], dtype=np.uint8
        )
        ok, encoded = cv2.imencode(".png", pixels)
        self.assertTrue(ok)
        artifact = {
            "kind": "cutout",
            "png_base64": base64.b64encode(encoded).decode(),
        }
        with tempfile.TemporaryDirectory() as folder:
            source = str(Path(folder) / "image.jpg")
            first = RemoteServer._save_artifacts([artifact], source)
            second = RemoteServer._save_artifacts([artifact], source)
            self.assertNotEqual(first, second)
            for output in (first, second):
                np.testing.assert_array_equal(
                    cv2.imread(
                        str(output / "000_cutout.png"), cv2.IMREAD_UNCHANGED
                    ),
                    pixels,
                )

    def test_invalid_artifacts_do_not_create_output(self):
        with tempfile.TemporaryDirectory() as folder:
            source = str(Path(folder) / "image.jpg")
            for artifact in (
                {"kind": "../outside", "png_base64": ""},
                {
                    "kind": "alpha",
                    "png_base64": base64.b64encode(b"invalid").decode(),
                },
            ):
                with self.assertRaises(ValueError):
                    RemoteServer._save_artifacts([artifact], source)
            self.assertEqual(list(Path(folder).iterdir()), [])
