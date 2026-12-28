import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets

from anylabeling.services.auto_labeling.types import AutoLabelingResult
from anylabeling.views.labeling.utils import _io, batch


def make_save_widget(output_dir=None):
    return SimpleNamespace(
        output_dir=output_dir,
        _config={"store_data": False},
    )


class QtTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )


class TestAtomicWriteJson(unittest.TestCase):
    def test_replaces_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "label.json")
            with open(path, "w", encoding="utf-8") as stream:
                stream.write('{"old": true}')
            _io.atomic_write_json(path, {"new": [1, 2, 3]})
            with open(path, encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), {"new": [1, 2, 3]})
            leftovers = [
                name
                for name in os.listdir(directory)
                if name.startswith(".xal_")
            ]
            self.assertEqual(leftovers, [])

    def test_failed_write_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "label.json")
            original = '{"keep": 1}\n'
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(original)

            def fail_after_partial_write(data, stream, **kwargs):
                stream.write('{"partial":')
                raise OSError("simulated write failure")

            with patch.object(
                _io.json, "dump", side_effect=fail_after_partial_write
            ):
                with self.assertRaises(OSError):
                    _io.atomic_write_json(path, {"shapes": []})

            with open(path, encoding="utf-8") as stream:
                self.assertEqual(stream.read(), original)
            leftovers = [
                name
                for name in os.listdir(directory)
                if name.startswith(".xal_")
            ]
            self.assertEqual(leftovers, [])


class TestSaveAutoLabelingResultFailures(unittest.TestCase):
    def test_invalid_results_raise_type_error(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = os.path.join(directory, "image.png")
            label_path = os.path.join(directory, "image.json")
            original = {"shapes": [{"label": "keep"}], "checked": True}
            with open(label_path, "w", encoding="utf-8") as stream:
                json.dump(original, stream)
            widget = make_save_widget()

            for result in (None, [], "bad"):
                with self.assertRaises(TypeError):
                    batch.save_auto_labeling_result(
                        widget, image_path, result
                    )

            with open(label_path, encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), original)

    def test_write_failure_keeps_existing_label_file(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = os.path.join(directory, "image.png")
            label_path = os.path.join(directory, "image.json")
            original = {"shapes": [{"label": "keep"}], "checked": True}
            with open(label_path, "w", encoding="utf-8") as stream:
                json.dump(original, stream)
            widget = make_save_widget()

            with patch.object(
                _io.json,
                "dump",
                side_effect=OSError("simulated write failure"),
            ):
                with self.assertRaises(OSError):
                    batch.save_auto_labeling_result(
                        widget, image_path, AutoLabelingResult([])
                    )

            with open(label_path, encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), original)

    def test_new_file_is_written_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = os.path.join(directory, "image.png")
            label_path = os.path.join(directory, "image.json")
            widget = make_save_widget()

            with patch.object(
                batch, "get_image_size", return_value=(12, 8)
            ):
                batch.save_auto_labeling_result(
                    widget,
                    image_path,
                    AutoLabelingResult([], replace=True),
                )

            with open(label_path, encoding="utf-8") as stream:
                data = json.load(stream)
            self.assertEqual(data["shapes"], [])
            self.assertEqual(data["imageWidth"], 12)
            self.assertEqual(data["imageHeight"], 8)
            leftovers = [
                name
                for name in os.listdir(directory)
                if name.startswith(".xal_")
            ]
            self.assertEqual(leftovers, [])


class TestBatchProcessingThreadFailures(unittest.TestCase):
    def make_app(self, manager, directory=None):
        return SimpleNamespace(
            image=object(),
            cancel_processing=False,
            image_index=0,
            output_dir=directory,
            _config={"store_data": False},
            auto_labeling_widget=SimpleNamespace(
                model_manager=manager,
                button_skip_detection=Mock(isChecked=lambda: False),
            ),
        )

    def test_continues_after_prediction_error(self):
        manager = Mock()
        manager.loaded_model_config = None
        manager.predict_shapes.side_effect = [
            AutoLabelingResult([]),
            RuntimeError("remote timeout"),
            AutoLabelingResult([]),
        ]
        app = self.make_app(manager)
        thread = batch.BatchProcessingThread(
            app,
            ["a.png", "b.png", "c.png"],
            0,
            "remote_server",
            "",
            False,
            False,
        )
        with patch.object(batch, "save_auto_labeling_result") as save:
            thread.run()

        self.assertEqual(
            [call.args[1] for call in save.call_args_list],
            ["a.png", "c.png"],
        )
        self.assertEqual(thread.failures, [("b.png", "remote timeout")])
        self.assertEqual(app.image_index, 3)

    def test_invalid_model_results_are_recorded_as_failures(self):
        manager = Mock()
        manager.loaded_model_config = None
        manager.predict_shapes.side_effect = [None, []]
        app = self.make_app(manager)
        thread = batch.BatchProcessingThread(
            app, ["a.png", "b.png"], 0, "yolo", "", False, False
        )
        thread.run()

        self.assertEqual(len(thread.failures), 2)
        self.assertIn("NoneType", thread.failures[0][1])
        self.assertIn("list", thread.failures[1][1])
        self.assertEqual(app.image_index, 2)

    def test_save_failure_is_isolated_per_image(self):
        with tempfile.TemporaryDirectory() as directory:
            images = [
                os.path.join(directory, name)
                for name in ("a.png", "b.png", "c.png")
            ]
            broken_label = os.path.splitext(images[1])[0] + ".json"
            with open(broken_label, "w", encoding="utf-8") as stream:
                stream.write("{broken")
            manager = Mock()
            manager.loaded_model_config = None
            manager.predict_shapes.return_value = AutoLabelingResult([])
            app = self.make_app(manager, directory=directory)
            thread = batch.BatchProcessingThread(
                app, images, 0, "yolo", "", False, False
            )
            with patch.object(
                batch, "get_image_size", return_value=(4, 4)
            ):
                thread.run()

            self.assertTrue(
                os.path.exists(os.path.splitext(images[0])[0] + ".json")
            )
            self.assertTrue(
                os.path.exists(os.path.splitext(images[2])[0] + ".json")
            )
            with open(broken_label, encoding="utf-8") as stream:
                self.assertEqual(stream.read(), "{broken")
            self.assertEqual(len(thread.failures), 1)
            self.assertEqual(thread.failures[0][0], images[1])
            self.assertTrue(thread.failures[0][1])


class TestVideoBatchLoopFailures(unittest.TestCase):
    def test_video_loop_isolates_prediction_errors(self):
        manager = Mock()
        manager.loaded_model_config = {
            "type": "segment_anything_2_video",
            "model": Mock(),
        }
        manager.predict_shapes.side_effect = [
            AutoLabelingResult([]),
            RuntimeError("frame failed"),
            AutoLabelingResult([]),
        ]
        widget = SimpleNamespace(
            image=object(),
            filename=None,
            image_list=["a.png", "b.png", "c.png"],
            image_index=0,
            cancel_processing=False,
            _batch_start_index=0,
            _batch_end_index=3,
            text_prompt="",
            run_tracker=True,
            load_file=Mock(),
            tr=lambda text: text,
            auto_labeling_widget=SimpleNamespace(
                model_manager=manager,
                button_skip_detection=Mock(isChecked=lambda: False),
            ),
        )
        progress_dialog = Mock()
        with patch.object(batch, "finish_processing") as finish:
            batch.process_next_image(widget, progress_dialog)

        self.assertEqual(manager.predict_shapes.call_count, 3)
        self.assertEqual(widget.image_index, 3)
        finish.assert_called_once()
        self.assertIs(finish.call_args.args[0], widget)
        self.assertEqual(
            finish.call_args.args[2], [("b.png", "frame failed")]
        )


class TestFinishProcessingSummary(unittest.TestCase):
    def make_widget(self, model_type="yolo"):
        return SimpleNamespace(
            _batch_processing_active=True,
            image_list=["/tmp/a.png", "/tmp/b.png"],
            current_index=0,
            fn_to_index={"/tmp/a.png": 0},
            _batch_image_list=["/tmp/a.png", "/tmp/b.png"],
            _batch_start_index=0,
            _batch_end_index=2,
            image_index=2,
            text_prompt="",
            run_tracker=False,
            import_image_folder=Mock(),
            file_list_widget=Mock(),
            load_file=Mock(),
            tr=lambda text: text,
            auto_labeling_widget=SimpleNamespace(
                model_manager=SimpleNamespace(
                    loaded_model_config={"type": model_type, "model": Mock()}
                )
            ),
        )

    def test_failures_show_summary_instead_of_success_popup(self):
        widget = self.make_widget()
        dialog = Mock(retry_requested=False)
        with (
            patch.object(
                batch, "BatchFailureDialog", return_value=dialog
            ) as dialog_cls,
            patch.object(batch, "Popup") as popup_cls,
        ):
            failures = [("/tmp/b.png", "boom")]
            batch.finish_processing(widget, Mock(), failures)

        dialog_cls.assert_called_once()
        self.assertEqual(dialog_cls.call_args.args[0], failures)
        self.assertEqual(dialog_cls.call_args.kwargs["succeeded_count"], 1)
        self.assertTrue(dialog_cls.call_args.kwargs["allow_retry"])
        dialog.exec.assert_called_once()
        popup_cls.assert_not_called()
        self.assertFalse(widget._batch_processing_active)
        widget.load_file.assert_called_once_with("/tmp/a.png")

    def test_no_failures_show_success_popup(self):
        widget = self.make_widget()
        with (
            patch.object(batch, "BatchFailureDialog") as dialog_cls,
            patch.object(batch, "Popup") as popup_cls,
            patch.object(batch, "new_icon_path", return_value="icon"),
        ):
            batch.finish_processing(widget, Mock(), None)

        dialog_cls.assert_not_called()
        popup_cls.assert_called_once()
        self.assertEqual(
            popup_cls.call_args.args[0],
            "Processing completed successfully!",
        )

    def test_retry_request_triggers_retry(self):
        widget = self.make_widget()
        dialog = Mock(retry_requested=True)
        failures = [("/tmp/b.png", "boom")]
        with (
            patch.object(batch, "BatchFailureDialog", return_value=dialog),
            patch.object(batch, "retry_failed_images") as retry,
        ):
            batch.finish_processing(widget, Mock(), failures)

        retry.assert_called_once_with(widget, failures)

    def test_video_model_disables_retry(self):
        widget = self.make_widget(
            model_type=batch._BATCH_PROCESSING_VIDEO_MODELS[0]
        )
        dialog = Mock(retry_requested=False)
        with patch.object(
            batch, "BatchFailureDialog", return_value=dialog
        ) as dialog_cls:
            batch.finish_processing(
                widget, Mock(), [("/tmp/b.png", "boom")]
            )

        self.assertFalse(dialog_cls.call_args.kwargs["allow_retry"])


class TestRetryFailedImages(unittest.TestCase):
    def test_retry_restores_state_and_uses_only_failed_images(self):
        widget = SimpleNamespace(
            _batch_retry_state={
                "text_prompt": "boat",
                "run_tracker": False,
                "current_index": 1,
            },
            text_prompt="",
            run_tracker=False,
        )
        failures = [("/tmp/b.png", "e1"), ("/tmp/c.png", "e2")]
        with patch.object(batch, "_start_batch_processing") as start:
            batch.retry_failed_images(widget, failures)

        self.assertEqual(
            widget._batch_image_list, ["/tmp/b.png", "/tmp/c.png"]
        )
        self.assertEqual(widget._batch_start_index, 0)
        self.assertEqual(widget._batch_end_index, 2)
        self.assertEqual(widget.image_index, 0)
        self.assertEqual(widget.current_index, 1)
        self.assertEqual(widget.text_prompt, "boat")
        self.assertFalse(widget.run_tracker)
        start.assert_called_once_with(widget)

    def test_retry_is_ignored_while_batch_is_active(self):
        widget = SimpleNamespace(_batch_processing_active=True)
        with patch.object(batch, "_start_batch_processing") as start:
            batch.retry_failed_images(widget, [("/tmp/b.png", "e1")])
        start.assert_not_called()


class TestBatchFailureDialog(QtTestCase):
    def test_dialog_lists_failures_and_requests_retry(self):
        dialog = batch.BatchFailureDialog(
            [("/tmp/a.png", "boom")], succeeded_count=2, allow_retry=True
        )
        self.addCleanup(dialog.close)
        details = dialog.findChild(QtWidgets.QPlainTextEdit)
        self.assertIsNotNone(details)
        self.assertIn("/tmp/a.png", details.toPlainText())
        self.assertIn("boom", details.toPlainText())
        self.assertFalse(dialog.retry_requested)

        dialog._request_retry()

        self.assertTrue(dialog.retry_requested)
        self.assertEqual(
            dialog.result(), QtWidgets.QDialog.DialogCode.Accepted
        )

    def test_dialog_hides_retry_button_by_default(self):
        dialog = batch.BatchFailureDialog(
            [("/tmp/a.png", "boom")], succeeded_count=2
        )
        self.addCleanup(dialog.close)
        texts = [
            button.text()
            for button in dialog.findChildren(QtWidgets.QPushButton)
        ]
        self.assertIn("Copy", texts)
        self.assertNotIn("Retry Failed", texts)


if __name__ == "__main__":
    unittest.main()
