import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from string import Template
from time import perf_counter

from PyQt6.QtCore import QLockFile

from anylabeling.views.labeling.logger import logger

DEFAULT_OUTPUT = "${Workspace}/generations/${model_id}"


def _path_key(path):
    return hashlib.sha256(os.fsencode(os.path.normcase(path))).hexdigest()


class GenerationHistory:
    def __init__(self, workspace, image_path, model_id, info):
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", model_id):
            raise ValueError("Invalid generation model ID")
        self.model_id = model_id
        self.display_name = info.get("display_name", model_id)
        self.source = Path(image_path).resolve()
        self.workspace = Path(workspace).resolve()
        self.directory = self._directory(
            info.get("generation", {}).get("output_dir")
        )
        self.file = self.directory / "history.json"

    def _directory(self, template):
        images = self.source.parent
        dataset = images.parent
        anchors = {
            "${Workspace}": self.workspace,
            "${dataset_dir}": dataset,
            "${image_dir}": images,
        }
        template = template or DEFAULT_OUTPUT
        parts = template.split("/")
        if (
            parts[0] not in anchors
            or "${model_id}" not in parts
            or any(
                part in ("", ".", "..") or "\\" in part or ":" in part
                for part in parts
            )
        ):
            logger.warning(
                f"Ignoring unsafe generation output template: {template}"
            )
            template = DEFAULT_OUTPUT
            parts = template.split("/")

        anchor = anchors[parts[0]]
        root = Path(
            Template(template).substitute(
                Workspace=self.workspace,
                model_id=self.model_id,
                image_dir=images,
                dataset_dir=dataset,
                image_stem=self.source.stem,
            )
        )
        if "${image_stem}" not in template:
            if parts[0] == "${Workspace}":
                root /= (
                    f"{dataset.name or images.name}_{_path_key(images)[:8]}"
                )
            root /= self.source.stem
        if not root.resolve().is_relative_to(anchor):
            raise ValueError("Invalid generation output directory")
        return root

    def _load(self):
        if not self.file.exists():
            return None
        history = json.loads(self.file.read_text(encoding="utf-8"))
        if (
            not isinstance(history, dict)
            or history.get("version") != "1.0"
            or history.get("model", {}).get("id") != self.model_id
            or history.get("source", {}).get("filename") != self.source.name
            or not isinstance(history.get("results"), list)
        ):
            raise ValueError(f"Incompatible generation history: {self.file}")
        return history

    def _new(self, width, height, created):
        return {
            "version": "1.0",
            "source": {
                "filename": self.source.name,
                "absolute_path": str(self.source),
                "width": width,
                "height": height,
            },
            "model": {"id": self.model_id, "display_name": self.display_name},
            "created_at": created,
            "updated_at": created,
            "results": [],
        }

    @contextmanager
    def _writing(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(self.directory / ".history.lock"))
        if not lock.tryLock(3000):
            raise OSError(f"Generation history is busy: {self.file}")
        written = []
        try:
            yield written
        except Exception:
            for path in written:
                path.unlink(missing_ok=True)
            raise
        finally:
            lock.unlock()

    def _commit(self, history):
        descriptor, temp = tempfile.mkstemp(dir=self.directory)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(history, stream, ensure_ascii=False, indent=2)
            os.replace(temp, self.file)
        finally:
            Path(temp).unlink(missing_ok=True)

    def _legacy(self):
        folder = (
            self.workspace
            / "xanylabeling_data"
            / "generated"
            / self.model_id
            / _path_key(self.source)[:20]
        )
        for sidecar in sorted(folder.glob("*.json")):
            png = sidecar.with_suffix(".png")
            try:
                record = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning(f"Cannot read {sidecar}: {exc}")
                continue
            if (
                isinstance(record, dict)
                and record.get("model") == self.model_id
                and record.get("output_image") == png.name
                and isinstance(record.get("source_image"), str)
                and os.path.normcase(record["source_image"])
                == os.path.normcase(self.source)
                and all(k in record for k in ("width", "height", "created_at"))
                and png.is_file()
                and not png.is_symlink()
            ):
                yield png, record

    def _migrate(self):
        records = list(self._legacy())
        if not records:
            return
        with self._writing() as written:
            if self.file.exists():
                return
            first = records[0][1]
            history = self._new(
                first["width"], first["height"], first["created_at"]
            )
            parents = {}
            for png, record in records:
                result = {
                    "created_at": record["created_at"],
                    "prompt": record.get("text_prompt", ""),
                    "marks": record.get("marks", []),
                    "parameters": record.get("settings", {}),
                    "metrics": {},
                    "legacy_file": str(png),
                    "parent_id": parents.get(record.get("input_image")),
                }
                self._append(history, written, png.read_bytes(), result)
                parents[str(png)] = result["id"]
            self._commit(history)

    def previews(self):
        if not self.file.exists():
            self._migrate()
        history = self._load()
        if not history:
            return {}
        previews = {}
        for item in history["results"]:
            filename = item["filename"]
            if not re.fullmatch(r"[0-9]+[.]png", filename):
                continue
            path = self.directory / filename
            if (
                path.is_file()
                and not path.is_symlink()
                and isinstance(item["prompt"], str)
            ):
                previews[str(path)] = item["prompt"]
        return previews

    def _append(self, history, written, content, result):
        results = history["results"]
        index = results[-1]["id"] + 1 if results else 1
        while (self.directory / f"{index:06d}.png").exists():
            index += 1
        path = self.directory / f"{index:06d}.png"
        with path.open("xb") as output:
            written.append(path)
            output.write(content)
        result.update(id=index, filename=path.name)
        results.append(result)
        history["updated_at"] = result["created_at"]
        return str(path)

    def save(self, content, width, height, parent, result, started):
        if not self.file.exists():
            self._migrate()
        with self._writing() as written:
            created = datetime.now(timezone.utc).isoformat()
            history = self._load() or self._new(width, height, created)
            source = history["source"]
            if (width, height) != (source["width"], source["height"]):
                raise ValueError("Generated image size does not match history")
            source["absolute_path"] = str(self.source)
            parent_id = None
            if parent:
                parent_id = next(
                    (
                        r["id"]
                        for r in history["results"]
                        if self.directory / r["filename"] == Path(parent)
                    ),
                    None,
                )
                if parent_id is None:
                    raise ValueError("Unknown generation parent")
            result.update(parent_id=parent_id, created_at=created)
            path = self._append(history, written, content, result)
            result["metrics"]["total_time_ms"] = round(
                (perf_counter() - started) * 1000, 2
            )
            self._commit(history)
            return path
