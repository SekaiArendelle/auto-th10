"""Envelope integrity tests; only memory CLI semantics import the training stack."""

import copy
from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock
import zlib

from training import trajectories
from training.trajectories import (
    DatasetInfo, DatasetWriter, LEGACY_RECORD_SCHEMA, MEMORY_RECORD_SCHEMA,
    dataset_fingerprint, iter_rows, main, open_dataset, open_trajectory_text,
)


def memory_row() -> dict[str, object]:
    """One complete terminal transition, usable by the real semantic CLI loader."""
    snapshot = {
        "player": {"x": 180.0, "y": 400.0}, "score": 0, "power": 40,
        "lives": 2, "game_over": False, "enemies": [],
        "enemy_bullets": [{
            "x": 30.0, "y": 40.0, "width": 6.0, "height": 6.0,
            "dx": -1.5, "dy": 2.0,
        }],
        "enemy_lasers": [], "resources": [],
    }
    following = copy.deepcopy(snapshot)
    following.update(score=100, lives=-1, game_over=True)
    return {
        "schema_version": 2, "episode": 0, "step": 0,
        "observation": snapshot, "action": 0, "reward": 0.0,
        "next_observation": following, "terminated": True, "frames": 1,
    }


def legacy_row() -> dict[str, object]:
    # The core deliberately does not fabricate a memory transition or validate
    # legacy waypoint semantics; the independent legacy loader owns that work.
    return {
        "schema": LEGACY_RECORD_SCHEMA, "schema_version": 1,
        "observed": {"player": [180, 400], "unknown_capture_field": {"a": True}},
    }


class TrajectoryTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.producer = {"kind": "script", "name": "test teacher", "extra": [1, True]}

    def package(
        self, name: str = "dataset", *, kind: str = "memory",
        rows: list[dict[str, object]] | None = None,
        metadata: dict[str, object] | None = None,
    ) -> Path:
        path = self.root / name
        if rows is None:
            rows = [memory_row() if kind == "memory" else legacy_row()]
        with DatasetWriter(path, kind=kind, producer=self.producer, metadata=metadata) as writer:
            for row in rows:
                writer.write(row)
        return path

    def manifest(self, path: Path) -> dict[str, object]:
        return json.loads((path / "manifest.json").read_text(encoding="utf-8"))

    def put_manifest(self, path: Path, manifest: dict[str, object]) -> None:
        (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def replace_payload(self, path: Path, text: str | bytes) -> None:
        data = text.encode("utf-8") if isinstance(text, str) else text
        payload = gzip.compress(data, mtime=0)
        (path / "records.jsonl.gz").write_bytes(payload)
        manifest = self.manifest(path)
        manifest["files"][0].update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        self.put_manifest(path, manifest)

    def cli(self, *arguments: str) -> tuple[int, str, str]:
        # The editable native import may pass stderr's descriptor to CMake.
        # Real files exercise that first-import path while still capturing JSON.
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as output:
            with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errors:
                with redirect_stdout(output), redirect_stderr(errors):
                    result = main(list(arguments))
                output.seek(0)
                errors.seek(0)
                return result, output.read(), errors.read()

    def test_both_kinds_round_trip_gzip_and_unknown_metadata(self) -> None:
        metadata = {
            "future_extension": {"nested": [1, False, None, "雪"]},
            "supervised_training": True, "labels": {"untrusted": "kept verbatim"},
        }
        for kind, row, schema in (
            ("memory", memory_row(), MEMORY_RECORD_SCHEMA),
            ("legacy", legacy_row(), LEGACY_RECORD_SCHEMA),
        ):
            with self.subTest(kind=kind):
                path = self.package(kind, kind=kind, rows=[row], metadata=metadata)
                info = open_dataset(path, expected_kind=kind)
                self.assertIsInstance(info, DatasetInfo)
                self.assertEqual(info.directory, path)
                self.assertEqual(info.kind, kind)
                self.assertEqual(info.records_path, path / "records.jsonl.gz")
                self.assertEqual(info.record_count, 1)
                self.assertEqual(info.manifest["metadata"], metadata)
                self.assertEqual(info.manifest["producer"], self.producer)
                self.assertEqual(info.manifest["record_schema"], {
                    "name": schema, "version": 2 if kind == "memory" else 1,
                })
                self.assertIs(info.manifest["capabilities"]["geometry"], True)
                for capability in ("executed_actions", "bullet_velocity", "game_frames", "supervised_training"):
                    self.assertIs(info.manifest["capabilities"][capability], kind == "memory")
                self.assertEqual(list(iter_rows(path, expected_kind=kind)), [row])
                self.assertTrue(info.records_path.read_bytes().startswith(b"\x1f\x8b"))
                with open_trajectory_text(path, expected_kind=kind) as stream:
                    self.assertEqual(json.loads(stream.read()), row)
                self.assertFalse(hasattr(info, "__dict__"))
                with self.assertRaises(FrozenInstanceError):
                    info.kind = "legacy"

    def test_writer_fast_gzip_round_trip_is_deterministic_and_hashes_exact_bytes(self) -> None:
        rows = [dict(memory_row(), episode=episode) for episode in range(3)]
        paths = [self.package(name, rows=rows) for name in ("first", "second")]
        payloads = []
        for path in paths:
            info = open_dataset(path, expected_kind="memory")
            payload = info.records_path.read_bytes()
            # Gzip XFL=4 identifies the fastest level (1); omit names and timestamps
            # so the same records keep producing the same compressed evidence.
            self.assertEqual(payload[8], 4)
            self.assertEqual(payload[3:8], bytes(5))
            self.assertEqual(list(iter_rows(path, expected_kind="memory")), rows)
            entry = info.manifest["files"][0]
            self.assertEqual(entry["records"], len(rows))
            self.assertEqual(entry["bytes"], len(payload))
            self.assertEqual(entry["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(
                dataset_fingerprint(path),
                hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest(),
            )
            payloads.append(payload)
        self.assertEqual(payloads[0], payloads[1])

        # A timestamp-only change still decodes identically and has the same size,
        # but the manifest must reject it because it hashes the exact gzip bytes.
        changed = bytearray(payloads[0])
        changed[4] = 1
        self.assertEqual(gzip.decompress(changed), gzip.decompress(payloads[0]))
        (paths[0] / "records.jsonl.gz").write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            dataset_fingerprint(paths[0])

    def test_manifest_and_file_fingerprints_use_exact_bytes(self) -> None:
        path = self.package()
        manifest = path / "manifest.json"
        first = manifest.read_bytes()
        self.assertEqual(dataset_fingerprint(path), hashlib.sha256(first).hexdigest())
        manifest.write_bytes(b" \n" + first)
        self.assertNotEqual(dataset_fingerprint(path), hashlib.sha256(first).hexdigest())
        raw = self.root / "source.jsonl"
        raw.write_bytes(b'{"schema_version":2}\r\n')
        self.assertEqual(dataset_fingerprint(raw), hashlib.sha256(raw.read_bytes()).hexdigest())

    def test_bare_jsonl_and_gzip_preserve_old_text_interface(self) -> None:
        for kind, row in (("memory", memory_row()), ("legacy", legacy_row())):
            text = json.dumps(row)  # A final newline is not required on input.
            for suffix in (".jsonl", ".jsonl.gz"):
                with self.subTest(kind=kind, suffix=suffix):
                    path = self.root / (kind + suffix)
                    if suffix.endswith(".gz"):
                        path.write_bytes(gzip.compress(text.encode("utf-8")))
                    else:
                        path.write_text(text, encoding="utf-8")
                    self.assertEqual(list(iter_rows(path, expected_kind=kind)), [row])
                    with open_trajectory_text(path, expected_kind=kind) as stream:
                        self.assertEqual(stream.read(), text)
                    self.assertEqual(dataset_fingerprint(path), hashlib.sha256(path.read_bytes()).hexdigest())
        path = self.root / "semantics.jsonl"
        path.write_text("caller validates this", encoding="utf-8")
        with open_trajectory_text(path, expected_kind="memory") as stream:
            self.assertEqual(stream.read(), "caller validates this")
        with self.assertRaises(ValueError):
            list(iter_rows(path, expected_kind="memory"))

    def test_directory_only_api_and_unknown_kinds_extensions_are_rejected(self) -> None:
        path = self.package()
        for operation in (
            lambda: open_dataset(path / "records.jsonl.gz"),
            lambda: open_dataset(path, expected_kind="legacy"),
            lambda: open_dataset(path, expected_kind="future"),
            lambda: list(iter_rows(path, expected_kind="future")),
            lambda: DatasetWriter(self.root / "other", kind="future", producer=self.producer),
        ):
            with self.subTest(operation=operation), self.assertRaises((ValueError, OSError)):
                operation()
        unknown = self.root / "source.txt"
        unknown.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            list(iter_rows(unknown, expected_kind="memory"))

    def test_unknown_major_versions_record_names_and_types_are_rejected(self) -> None:
        cases = (
            ("schema", "other"), ("schema_version", 2), ("schema_version", 0),
            ("schema_version", True), ("schema_version", 1.0), ("schema_version", "1"),
            ("kind", "future"), ("kind", []), ("dataset_id", "elsewhere"),
            ("record_schema", {"name": "other", "version": 2}),
            ("record_schema", {"name": MEMORY_RECORD_SCHEMA, "version": True}),
            ("record_schema", {"name": MEMORY_RECORD_SCHEMA, "version": 2.0}),
            ("record_schema", {"name": MEMORY_RECORD_SCHEMA, "version": 99}),
            ("record_schema", []), ("metadata", []), ("producer", {}),
            ("producer", {"kind": "future", "name": "x"}),
            ("producer", {"kind": "script", "name": " "}),
            ("created_at", "2026-01-01"), ("created_at", "2026-01-01T12:00:00+01:00"),
            ("created_at", "invalid"),
        )
        for index, (field, value) in enumerate(cases):
            with self.subTest(field=field, value=value):
                path = self.package(str(index))
                manifest = self.manifest(path)
                manifest[field] = value
                self.put_manifest(path, manifest)
                with self.assertRaises(ValueError):
                    open_dataset(path)

    def test_required_manifest_fields_cannot_be_omitted(self) -> None:
        for index, field in enumerate((
            "schema", "schema_version", "dataset_id", "kind", "record_schema",
            "capabilities", "producer", "metadata", "created_at", "files",
        )):
            with self.subTest(field=field):
                path = self.package(str(index))
                manifest = self.manifest(path)
                manifest.pop(field)
                self.put_manifest(path, manifest)
                with self.assertRaises(ValueError):
                    open_dataset(path)

    def test_capabilities_are_fixed_real_booleans_for_each_kind(self) -> None:
        for kind in ("memory", "legacy"):
            baseline = self.manifest(self.package(kind, kind=kind))["capabilities"]
            changes = [(name, value) for name in baseline for value in (not baseline[name], 0, 1, None)]
            changes.append(("imagined_action_labels", True))
            for index, (name, value) in enumerate(changes):
                with self.subTest(kind=kind, name=name, value=value):
                    path = self.package(f"{kind}-{index}", kind=kind)
                    manifest = self.manifest(path)
                    manifest["capabilities"][name] = value
                    self.put_manifest(path, manifest)
                    with self.assertRaisesRegex(ValueError, "capabilit"):
                        open_dataset(path)
        path = self.package("missing-capability")
        manifest = self.manifest(path)
        manifest["capabilities"].pop("geometry")
        self.put_manifest(path, manifest)
        with self.assertRaisesRegex(ValueError, "capability"):
            open_dataset(path)

    def test_unknown_metadata_and_envelope_extensions_are_preserved(self) -> None:
        path = self.package()
        manifest = self.manifest(path)
        manifest["future_envelope_metadata"] = {"revision": 3}
        manifest["record_schema"]["description"] = "not a new schema version"
        manifest["files"][0]["extension"] = {"unknown": True}
        manifest.pop("record_count")  # The records member is the required count.
        self.put_manifest(path, manifest)
        self.assertEqual(open_dataset(path).manifest, manifest)

    def test_manifest_json_duplicates_constants_overflow_and_non_objects_fail(self) -> None:
        texts = (
            "[]", "null", "{", '{"schema":1,"schema":2}',
            '{"nested":{"a":1,"a":2}}', '{"metadata":NaN}',
            '{"metadata":Infinity}', '{"metadata":-Infinity}', '{"metadata":1e9999}',
        )
        for index, text in enumerate(texts):
            with self.subTest(text=text):
                path = self.package(str(index))
                (path / "manifest.json").write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    open_dataset(path)

    def test_file_entries_and_integer_counts_are_strict(self) -> None:
        cases = (
            ("bytes", True), ("bytes", 1.0), ("bytes", -1), ("bytes", 0),
            ("records", True), ("records", 1.0), ("records", "1"),
            ("records", 0), ("records", -1), ("records", 2),
            ("sha256", "not-a-hash"), ("sha256", "0" * 64),
            ("sha256", True), ("role", ""), ("role", 1),
        )
        for index, (field, value) in enumerate(cases):
            with self.subTest(field=field, value=value):
                path = self.package(str(index))
                manifest = self.manifest(path)
                manifest["files"][0][field] = value
                self.put_manifest(path, manifest)
                with self.assertRaises(ValueError):
                    open_dataset(path)
        for index, value in enumerate((True, 1.0, 0, -1, 2)):
            path = self.package(f"top-count-{index}")
            manifest = self.manifest(path)
            manifest["record_count"] = value
            self.put_manifest(path, manifest)
            with self.assertRaises(ValueError):
                open_dataset(path)
        for index, value in enumerate(([], {}, [1], None)):
            path = self.package(f"files-{index}")
            manifest = self.manifest(path)
            manifest["files"] = value
            self.put_manifest(path, manifest)
            with self.assertRaises(ValueError):
                open_dataset(path)

    def test_count_mismatch_is_checked_against_actual_payload_lines(self) -> None:
        path = self.package()
        self.replace_payload(path, json.dumps(memory_row()) + "\n" + json.dumps(memory_row()) + "\n")
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            open_dataset(path)
        manifest = self.manifest(path)
        manifest["record_count"] = 2
        manifest["files"][0]["records"] = 2
        self.put_manifest(path, manifest)
        self.assertEqual(open_dataset(path).record_count, 2)

    def test_missing_records_member_and_duplicate_file_names_are_rejected(self) -> None:
        for index, duplicate in enumerate(("records.jsonl.gz", "RECORDS.JSONL.GZ")):
            path = self.package(str(index))
            manifest = self.manifest(path)
            repeated = dict(manifest["files"][0], path=duplicate)
            manifest["files"].append(repeated)
            self.put_manifest(path, manifest)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                open_dataset(path)
        path = self.package("missing")
        (path / "attachment.bin").write_bytes(b"attachment")
        manifest = self.manifest(path)
        manifest["files"] = [{
            "path": "attachment.bin", "role": "audit", "bytes": 10,
            "sha256": hashlib.sha256(b"attachment").hexdigest(),
        }]
        self.put_manifest(path, manifest)
        with self.assertRaisesRegex(ValueError, "missing.*records"):
            open_dataset(path)

    def test_absolute_traversal_windows_aliases_and_reserved_names_are_rejected(self) -> None:
        names = (
            "../escape", "/absolute", "C:/escape", "C:escape", "//server/share/a",
            "\\\\server\\share\\a", "dir/../escape", "dir//a", "./a", "a/",
            "a\\b", "a:stream", "file.", "file ", "NUL", "CON.txt", "COM1",
            "a/../../b", "", "manifest.json", "MANIFEST.JSON", "records.jsonl.gz/child",
        )
        for index, name in enumerate(names):
            with self.subTest(name=name):
                path = self.package(str(index))
                manifest = self.manifest(path)
                manifest["files"][0]["path"] = name
                self.put_manifest(path, manifest)
                with self.assertRaises(ValueError):
                    open_dataset(path)

    def test_declared_members_must_exist_and_be_regular_files(self) -> None:
        path = self.package()
        (path / "records.jsonl.gz").unlink()
        with self.assertRaises(OSError):
            open_dataset(path)
        (path / "records.jsonl.gz").mkdir()
        with self.assertRaises(ValueError):
            open_dataset(path)

    def make_symlink(self, target: Path, link: Path, *, directory: bool = False) -> None:
        try:
            link.symlink_to(target, target_is_directory=directory)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                self.skipTest("Windows account lacks symbolic-link privilege")
            raise

    def test_symbolic_link_payload_manifest_parent_and_dataset_are_rejected(self) -> None:
        path = self.package()
        external = self.root / "external.gz"
        external.write_bytes((path / "records.jsonl.gz").read_bytes())
        (path / "records.jsonl.gz").unlink()
        self.make_symlink(external, path / "records.jsonl.gz")
        with self.assertRaisesRegex(ValueError, "symbolic"):
            open_dataset(path)
        path = self.package("manifest-link")
        external_manifest = self.root / "manifest-copy.json"
        external_manifest.write_bytes((path / "manifest.json").read_bytes())
        (path / "manifest.json").unlink()
        self.make_symlink(external_manifest, path / "manifest.json")
        with self.assertRaisesRegex(ValueError, "symbolic"):
            open_dataset(path)
        path = self.package("parent-link")
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "attachment.bin").write_bytes(b"audit")
        self.make_symlink(outside, path / "linked", directory=True)
        manifest = self.manifest(path)
        manifest["files"].append({
            "path": "linked/attachment.bin", "role": "audit", "bytes": 5,
            "sha256": hashlib.sha256(b"audit").hexdigest(),
        })
        self.put_manifest(path, manifest)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            open_dataset(path)
        link = self.root / "dataset-link"
        self.make_symlink(self.package("real-directory"), link, directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            open_dataset(link)

    def test_payload_tampering_bad_gzip_and_truncation_fail(self) -> None:
        path = self.package()
        payload = path / "records.jsonl.gz"
        data = bytearray(payload.read_bytes())
        data[-1] ^= 1
        payload.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            open_dataset(path)
        complete = gzip.compress((json.dumps(memory_row()) + "\n").encode("utf-8"))
        for index, bad in enumerate((b"not gzip", complete[:-5])):
            path = self.package(str(index))
            (path / "records.jsonl.gz").write_bytes(bad)
            manifest = self.manifest(path)
            manifest["files"][0].update(bytes=len(bad), sha256=hashlib.sha256(bad).hexdigest())
            self.put_manifest(path, manifest)
            with self.assertRaises(ValueError):
                open_dataset(path)

    def test_consumption_rechecks_payload_replaced_after_validation(self) -> None:
        original = b'{"schema_version":2,"value":1}\n'
        replacements = (
            (gzip.compress(original.replace(b":1", b":3"), mtime=0), "SHA256"),
            (gzip.compress(original * 2, mtime=0), "size mismatch|SHA256|count mismatch"),
        )
        validate = trajectories.open_dataset
        for index, (payload, message) in enumerate(replacements):
            for mode in ("rows", "read", "readline", "readlines", "partial", "unread"):
                with self.subTest(replacement=index, mode=mode):
                    path = self.package(f"{index}-{mode}", rows=[{"schema_version": 2}])
                    self.replace_payload(path, original)
                    manifest = (path / "manifest.json").read_bytes()
                    if index == 0:
                        self.assertEqual(len(payload), (path / "records.jsonl.gz").stat().st_size)

                    def replace_after_validation(
                        source: Path, *, expected_kind: str,
                    ) -> DatasetInfo:
                        info = validate(source, expected_kind=expected_kind)
                        (source / "records.jsonl.gz").write_bytes(payload)
                        return info

                    with mock.patch.object(trajectories, "open_dataset", side_effect=replace_after_validation):
                        with self.assertRaisesRegex(ValueError, message):
                            if mode == "rows":
                                list(iter_rows(path, expected_kind="memory"))
                            else:
                                with open_trajectory_text(path, expected_kind="memory") as stream:
                                    if mode == "partial":
                                        stream.read(1)
                                    elif mode != "unread":
                                        getattr(stream, mode)()
                    self.assertEqual((path / "manifest.json").read_bytes(), manifest)

    def test_inspection_rechecks_hash_on_the_stream_used_to_count_rows(self) -> None:
        path = self.package(rows=[{"schema_version": 2}])
        original = b'{"schema_version":2,"value":1}\n'
        self.replace_payload(path, original)
        payload = gzip.compress(original.replace(b":1", b":3"), mtime=0)
        manifest = (path / "manifest.json").read_bytes()
        hash_file = trajectories._hash_file

        def replace_after_hash(member: Path) -> tuple[str, int]:
            result = hash_file(member)
            if member.name == "records.jsonl.gz":
                member.write_bytes(payload)
            return result

        with mock.patch.object(trajectories, "_hash_file", side_effect=replace_after_hash):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                open_dataset(path)
        self.assertEqual((path / "manifest.json").read_bytes(), manifest)

    def test_consumption_hashes_open_handle_bytes_even_with_restored_stat(self) -> None:
        path = self.package(rows=[{"schema_version": 2}])
        original = b'{"schema_version":2,"value":1}\n'
        self.replace_payload(path, original)
        info = open_dataset(path)
        member = path / "records.jsonl.gz"
        before = member.stat()
        payload = gzip.compress(original.replace(b":1", b":3"), mtime=0)
        self.assertEqual(len(payload), before.st_size)
        with mock.patch.object(trajectories, "open_dataset", return_value=info):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                with open_trajectory_text(path, expected_kind="memory") as stream:
                    member.write_bytes(payload)
                    os.utime(member, ns=(before.st_atime_ns, before.st_mtime_ns))
                    self.assertEqual(trajectories._signature(member.stat()), trajectories._signature(before))
                    self.assertEqual(json.loads(stream.read())["value"], 3)

    def test_replaced_payload_read_errors_are_clear_value_errors(self) -> None:
        complete = gzip.compress(b'{"schema_version":2}\n', mtime=0)
        bad_deflate = complete[:10] + b"\xff" + complete[11:]
        cases = (
            (b"not gzip", gzip.BadGzipFile),
            (gzip.compress(b"\xff\n", mtime=0), UnicodeDecodeError),
            (complete[:-5], EOFError),
            (bad_deflate, zlib.error),
        )
        for index, (payload, cause) in enumerate(cases):
            for mode in ("rows", "read", "readline", "readlines", "unread"):
                with self.subTest(payload=index, mode=mode):
                    path = self.package(f"{index}-{mode}")
                    info = open_dataset(path)
                    manifest = (path / "manifest.json").read_bytes()
                    (path / "records.jsonl.gz").write_bytes(payload)
                    with mock.patch.object(trajectories, "open_dataset", return_value=info):
                        with self.assertRaisesRegex(ValueError, "records.jsonl.gz: cannot read trajectory") as caught:
                            if mode == "rows":
                                list(iter_rows(path, expected_kind="memory"))
                            else:
                                with open_trajectory_text(path, expected_kind="memory") as stream:
                                    if mode != "unread":
                                        getattr(stream, mode)()
                    self.assertIsInstance(caught.exception.__cause__, cause)
                    self.assertEqual((path / "manifest.json").read_bytes(), manifest)

    def test_record_count_handles_partial_reads_and_universal_newlines(self) -> None:
        row = '{"schema_version":2}'
        for index, separator in enumerate(("\n", "\r", "\r\n")):
            for final in (False, True):
                for mode in ("read", "readline", "readlines", "mixed"):
                    with self.subTest(separator=separator, final=final, mode=mode):
                        path = self.package(f"{index}-{final}-{mode}", rows=[{"schema_version": 2}] * 2)
                        text = row + separator + row + (separator if final else "")
                        self.replace_payload(path, text)
                        with open_trajectory_text(path, expected_kind="memory") as stream:
                            if mode == "mixed":
                                actual = stream.read(1) + stream.readline(1) + "".join(stream)
                            elif mode == "readlines":
                                actual = "".join(stream.readlines(1)) + "".join(stream.readlines())
                            else:
                                parts = []
                                while part := getattr(stream, mode)(1):
                                    parts.append(part)
                                actual = "".join(parts)
                            self.assertEqual(actual, text)
                        self.assertTrue(stream.closed)
        with open_trajectory_text(path, expected_kind="memory") as stream:
            stream.read(0)  # A normal unread/partial exit drains without a false count mismatch.
        self.assertTrue(stream.closed)
        with open_trajectory_text(path, expected_kind="memory") as stream:
            stream.readline(1)
        self.assertTrue(stream.closed)

    def test_consumer_exceptions_skip_tail_verification_and_preserve_original_error(self) -> None:
        path = self.package()
        info = open_dataset(path)
        (path / "records.jsonl.gz").write_bytes(b"unread corrupt tail")
        for error in (
            RuntimeError("consumer failed"), OSError("consumer I/O failed"),
            EOFError("consumer EOF"), UnicodeError("consumer decode failed"),
            zlib.error("consumer compression failed"), KeyboardInterrupt(),
        ):
            with self.subTest(error=type(error).__name__):
                with mock.patch.object(trajectories, "open_dataset", return_value=info):
                    with mock.patch.object(
                        trajectories._RecordsText, "read",
                        side_effect=AssertionError("unexpected drain during consumer failure"),
                    ) as read:
                        with self.assertRaises(type(error)) as caught:
                            with open_trajectory_text(path, expected_kind="memory") as stream:
                                raise error
                        read.assert_not_called()
                self.assertIs(caught.exception, error)
                self.assertTrue(stream.closed)

    def test_normal_partial_exit_drains_in_bounded_reads(self) -> None:
        path = self.package(rows=[{"schema_version": 2}] * 1000)
        read = trajectories._RecordsText.read
        sizes: list[int] = []

        def bounded_read(stream: trajectories._RecordsText, size: int = -1) -> str:
            self.assertGreater(size, 0)
            self.assertLessEqual(size, 1024 * 1024)
            sizes.append(size)
            return read(stream, size)

        with mock.patch.object(trajectories._RecordsText, "read", bounded_read):
            with open_trajectory_text(path, expected_kind="memory") as stream:
                stream.readline(1)
        self.assertTrue(sizes)
        self.assertTrue(stream.closed)

    def test_closing_partial_row_iterator_does_not_drain_or_raise_count_mismatch(self) -> None:
        path = self.package(rows=[memory_row(), memory_row()])
        rows = iter_rows(path, expected_kind="memory")
        self.assertEqual(next(rows), memory_row())
        with mock.patch.object(
            trajectories._RecordsText, "read",
            side_effect=AssertionError("unexpected drain during generator cancellation"),
        ) as read:
            rows.close()
            read.assert_not_called()

    def test_payload_strict_json_is_checked_even_when_hashes_match(self) -> None:
        texts = (
            "\n", "[]\n", "null\n", "1\n", "{\n",
            '{"schema_version":2,"schema_version":2}\n',
            '{"schema_version":2,"extra":{"a":1,"a":2}}\n',
            '{"schema_version":2,"extra":NaN}\n',
            '{"schema_version":2,"extra":Infinity}\n',
            '{"schema_version":2,"extra":-Infinity}\n',
            '{"schema_version":2,"extra":1e9999}\n',
        )
        for index, text in enumerate(texts):
            with self.subTest(text=text):
                path = self.package(str(index))
                self.replace_payload(path, text)
                with self.assertRaises(ValueError):
                    open_dataset(path)
                raw = self.root / f"raw-{index}.jsonl"
                raw.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    list(iter_rows(raw, expected_kind="memory"))
        path = self.package("invalid-utf8")
        self.replace_payload(path, b'\xff\n')
        with self.assertRaises(ValueError):
            open_dataset(path)

    def test_row_schemas_match_kind_in_packages_and_bare_files(self) -> None:
        cases = (
            ("memory", {"schema_version": True}),
            ("memory", {"schema_version": 2.0}),
            ("memory", {"schema_version": 1}),
            ("memory", {"schema_version": 3}),
            ("memory", {"schema_version": 2, "schema": LEGACY_RECORD_SCHEMA}),
            ("legacy", {"schema_version": 1}),
            ("legacy", {"schema_version": True, "schema": LEGACY_RECORD_SCHEMA}),
            ("legacy", {"schema_version": 2, "schema": LEGACY_RECORD_SCHEMA}),
            ("legacy", {"schema_version": 1, "schema": "unknown"}),
        )
        for index, (kind, row) in enumerate(cases):
            with self.subTest(kind=kind, row=row):
                path = self.package(str(index), kind=kind)
                text = json.dumps(row) + "\n"
                self.replace_payload(path, text)
                with self.assertRaises(ValueError):
                    open_dataset(path)
                raw = self.root / f"raw-{index}.jsonl"
                raw.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    list(iter_rows(raw, expected_kind=kind))

    def test_core_does_not_claim_to_validate_memory_snapshot_semantics(self) -> None:
        path = self.package(rows=[{"schema_version": 2, "observation": "loader validates this"}])
        self.assertEqual(open_dataset(path).record_count, 1)

    def test_empty_and_incomplete_packages_are_unreadable(self) -> None:
        path = self.root / "empty-directory"
        path.mkdir()
        with self.assertRaises(OSError):
            open_dataset(path)
        path = self.root / "aborted"
        with self.assertRaisesRegex(ValueError, "empty"):
            with DatasetWriter(path, kind="memory", producer=self.producer):
                pass
        self.assertFalse(path.exists())
        path = self.package("empty-payload")
        self.replace_payload(path, b"")
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            open_dataset(path)
        path = self.root / "in-progress"
        with DatasetWriter(path, kind="memory", producer=self.producer) as writer:
            self.assertEqual(writer.staging_path, path)
            writer.write(memory_row())
            with self.assertRaises(OSError):
                open_dataset(path)
        self.assertEqual(open_dataset(path).record_count, 1)

    def test_writer_never_overwrites_existing_file_or_empty_or_populated_directory(self) -> None:
        for mode in ("file", "empty", "populated"):
            with self.subTest(mode=mode):
                path = self.root / mode
                if mode == "file":
                    path.write_bytes(b"user baseline")
                else:
                    path.mkdir()
                    if mode == "populated":
                        (path / "keep.bin").write_bytes(b"user baseline")
                identity = path.stat().st_ino
                with self.assertRaises(FileExistsError):
                    with DatasetWriter(path, kind="memory", producer=self.producer):
                        self.fail("existing target must not be entered")
                self.assertEqual(path.stat().st_ino, identity)
                if mode == "file":
                    self.assertEqual(path.read_bytes(), b"user baseline")
                elif mode == "empty":
                    self.assertEqual(list(path.iterdir()), [])
                else:
                    self.assertEqual((path / "keep.bin").read_bytes(), b"user baseline")

    def test_concurrent_writer_cannot_take_reserved_destination(self) -> None:
        path = self.root / "dataset"
        with DatasetWriter(path, kind="memory", producer=self.producer) as first:
            first.write(memory_row())
            with self.assertRaises(FileExistsError):
                with DatasetWriter(path, kind="memory", producer=self.producer):
                    pass
            first.write(memory_row())
        self.assertEqual(open_dataset(path).record_count, 2)

    def test_exception_cleans_owned_payload_attachments_and_directory(self) -> None:
        path = self.root / "dataset"
        with self.assertRaisesRegex(RuntimeError, "producer failed"):
            with DatasetWriter(path, kind="legacy", producer=self.producer) as writer:
                writer.write(legacy_row())
                (writer.staging_path / "audit").mkdir()
                (writer.staging_path / "audit" / "labels.zip").write_bytes(b"opaque archive")
                writer.add_attachment("audit/labels.zip", role="source_labels")
                raise RuntimeError("producer failed")
        self.assertFalse(path.exists())

    def test_failure_retains_unregistered_foreign_files_and_manifest(self) -> None:
        for name in ("foreign.bin", "manifest.json"):
            with self.subTest(name=name):
                path = self.root / name.replace(".", "-")
                with self.assertRaisesRegex(ValueError, "unregistered"):
                    with DatasetWriter(path, kind="memory", producer=self.producer) as writer:
                        writer.write(memory_row())
                        (path / name).write_bytes(b"belongs to someone else")
                self.assertEqual((path / name).read_bytes(), b"belongs to someone else")
                self.assertFalse((path / "records.jsonl.gz").exists())
                with self.assertRaises((ValueError, OSError)):
                    open_dataset(path)

    def test_failure_after_manifest_write_removes_published_manifest(self) -> None:
        path = self.root / "dataset"
        writer = DatasetWriter(path, kind="memory", producer=self.producer)
        finish = writer._finish

        def fail_after_manifest() -> None:
            finish()
            raise OSError("simulated final verification failure")

        with mock.patch.object(writer, "_finish", side_effect=fail_after_manifest):
            with self.assertRaisesRegex(OSError, "simulated"):
                with writer:
                    writer.write(memory_row())
        self.assertFalse(path.exists())

    def test_replaced_owned_file_is_not_published_or_deleted(self) -> None:
        path = self.root / "dataset"
        writer = DatasetWriter(path, kind="memory", producer=self.producer)
        finish = writer._finish
        foreign = self.root / "foreign.gz"
        foreign_data = gzip.compress((json.dumps(memory_row()) + "\n").encode("utf-8"))
        foreign.write_bytes(foreign_data)

        def replace_before_finish() -> None:
            os.replace(foreign, path / "records.jsonl.gz")
            finish()

        with mock.patch.object(writer, "_finish", side_effect=replace_before_finish):
            with self.assertRaisesRegex(ValueError, "ownership"):
                with writer:
                    writer.write(memory_row())
        self.assertEqual((path / "records.jsonl.gz").read_bytes(), foreign_data)
        self.assertFalse((path / "manifest.json").exists())

    def test_writer_rejects_bad_records_and_nonfinite_nonserializable_metadata(self) -> None:
        bad_rows = (
            [], {"schema_version": True}, {"schema_version": 1},
            {"schema_version": 2, "extra": float("nan")},
            {"schema_version": 2, "extra": float("inf")},
            {"schema_version": 2, "extra": {1, 2}},
            {"schema_version": 2, "extra": {1: "a", "1": "b"}},
        )
        for index, row in enumerate(bad_rows):
            path = self.root / str(index)
            with self.subTest(row=row), self.assertRaises(ValueError):
                with DatasetWriter(path, kind="memory", producer=self.producer) as writer:
                    writer.write(row)
            self.assertFalse(path.exists())
        for value in ([], {"bad": float("nan")}, {"bad": object()}):
            with self.subTest(metadata=value), self.assertRaises(ValueError):
                DatasetWriter(self.root / "invalid", kind="memory", producer=self.producer, metadata=value)
        self.assertFalse((self.root / "invalid").exists())

    def test_caught_write_error_still_prevents_partial_package_publication(self) -> None:
        path = self.root / "dataset"
        with self.assertRaisesRegex(ValueError, "failed record write"):
            with DatasetWriter(path, kind="memory", producer=self.producer) as writer:
                writer.write(memory_row())
                with self.assertRaises(ValueError):
                    writer.write({"schema_version": 1})
        self.assertFalse(path.exists())

    def test_writer_lifecycle_and_reused_mutable_rows(self) -> None:
        path = self.root / "dataset"
        writer = DatasetWriter(path, kind="memory", producer=self.producer)
        with self.assertRaises(RuntimeError):
            writer.write(memory_row())
        row = {"schema_version": 2, "sequence": 0}
        with writer:
            for number in range(2000):
                row["sequence"] = number
                writer.write(row)
        self.assertEqual(open_dataset(path).record_count, 2000)
        self.assertEqual([row["sequence"] for row in iter_rows(path, expected_kind="memory")], list(range(2000)))
        with self.assertRaises(RuntimeError):
            writer.write(memory_row())
        with self.assertRaises(RuntimeError):
            writer.add_attachment("x", role="audit")
        with self.assertRaises(RuntimeError):
            writer.__enter__()

    def test_writer_copies_metadata_and_producer_instead_of_late_mutation(self) -> None:
        path = self.root / "dataset"
        metadata = {"nested": {"revision": 1}}
        producer = {"kind": "human", "name": "operator", "nested": [1]}
        writer = DatasetWriter(path, kind="legacy", producer=producer, metadata=metadata)
        metadata["nested"]["revision"] = 99
        producer["nested"].append(2)
        with writer:
            writer.write(legacy_row())
        info = open_dataset(path)
        self.assertEqual(info.manifest["metadata"], {"nested": {"revision": 1}})
        self.assertEqual(info.manifest["producer"]["nested"], [1])

    def test_attachments_are_registered_hashed_and_checked_for_tampering(self) -> None:
        path = self.root / "dataset"
        data = b"opaque ZIP member validation belongs to the legacy loader"
        with DatasetWriter(path, kind="legacy", producer=self.producer) as writer:
            writer.write(legacy_row())
            (writer.staging_path / "audit").mkdir()
            (writer.staging_path / "audit" / "labels.zip").write_bytes(data)
            writer.add_attachment("audit/labels.zip", role="source_labels")
        entry = open_dataset(path).manifest["files"][1]
        self.assertEqual(entry, {
            "path": "audit/labels.zip", "role": "source_labels",
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
        })
        (path / "audit" / "labels.zip").write_bytes(b"X" * len(data))
        with self.assertRaisesRegex(ValueError, "SHA256"):
            open_dataset(path)
        with self.assertRaises(ValueError):
            dataset_fingerprint(path)

    def test_attachment_changed_after_registration_aborts_package(self) -> None:
        path = self.root / "dataset"
        with self.assertRaisesRegex(ValueError, "attachment changed"):
            with DatasetWriter(path, kind="legacy", producer=self.producer) as writer:
                writer.write(legacy_row())
                (path / "labels.zip").write_bytes(b"old")
                writer.add_attachment("labels.zip", role="source_labels")
                (path / "labels.zip").write_bytes(b"new")
        self.assertFalse(path.exists())

    def test_attachment_registration_rejects_duplicates_reserved_roles_and_paths(self) -> None:
        path = self.root / "dataset"
        with DatasetWriter(path, kind="legacy", producer=self.producer) as writer:
            writer.write(legacy_row())
            (path / "labels.zip").write_bytes(b"data")
            writer.add_attachment("labels.zip", role="source_labels")
            for name, role in (
                ("labels.zip", "audit"), ("LABELS.ZIP", "audit"),
                ("manifest.json", "audit"), ("records.jsonl.gz", "audit"),
                ("../other", "audit"), ("labels.zip/child", "audit"),
                ("extra", "records"), ("extra", ""),
            ):
                with self.subTest(name=name, role=role), self.assertRaises(ValueError):
                    writer.add_attachment(name, role=role)
        self.assertEqual(len(open_dataset(path).manifest["files"]), 2)

    def test_module_help_and_core_work_without_site_packages_or_native(self) -> None:
        repository = Path(__file__).resolve().parents[2]
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        help_result = subprocess.run(
            [sys.executable, "-S", "-m", "training.trajectories", "--help"],
            cwd=repository, env=environment, capture_output=True, text=True, check=False,
        )
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("import-legacy", help_result.stdout)
        path = self.package(kind="legacy")
        code = (
            "import sys; from pathlib import Path; "
            "from training.trajectories import open_dataset, dataset_fingerprint; "
            "info = open_dataset(Path(sys.argv[1])); "
            "assert info.kind == 'legacy'; "
            "assert len(dataset_fingerprint(info.directory)) == 64; "
            "assert not any(x in sys.modules for x in ('auto_th10','torch','numpy')); "
            "print(info.record_count)"
        )
        result = subprocess.run(
            [sys.executable, "-S", "-c", code, str(path)], cwd=repository,
            env=environment, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "1")

    def test_cli_verify_dispatches_after_integrity_validation(self) -> None:
        legacy_module = ModuleType("training.legacy")
        legacy_module.load_legacy_trajectory = mock.Mock()
        for kind in ("memory", "legacy"):
            path = self.package(kind, kind=kind)
            with mock.patch.object(trajectories, "_validate_memory") as memory_loader:
                with mock.patch.dict(sys.modules, {"training.legacy": legacy_module}):
                    result, output, errors = self.cli("verify", str(path))
                self.assertEqual(result, 0, errors)
                report = json.loads(output)
                self.assertEqual(report, {"kind": kind, "count": 1, "hash": dataset_fingerprint(path)})
                if kind == "memory":
                    memory_loader.assert_called_once_with(path)
                else:
                    memory_loader.assert_not_called()
                    legacy_module.load_legacy_trajectory.assert_called_once_with(path)
        (path / "records.jsonl.gz").write_bytes(b"tampered")
        legacy_module.load_legacy_trajectory.reset_mock()
        with mock.patch.dict(sys.modules, {"training.legacy": legacy_module}):
            result, output, errors = self.cli("verify", str(path))
        self.assertEqual(result, 1)
        self.assertEqual(output, "")
        self.assertIn("mismatch", errors)
        legacy_module.load_legacy_trajectory.assert_not_called()

    def test_memory_semantic_boundary_uses_capacity_one_and_default_feature_spec(self) -> None:
        demonstrations = ModuleType("training.demonstrations")
        demonstrations.load_demonstrations_with_summary = mock.Mock()
        features = ModuleType("training.rl.features")
        spec = object()
        features.FeatureSpec = mock.Mock(return_value=spec)
        source = self.root / "source.jsonl"
        with mock.patch.dict(sys.modules, {
            "training.demonstrations": demonstrations, "training.rl.features": features,
        }):
            trajectories._validate_memory(source)
        features.FeatureSpec.assert_called_once_with()
        demonstrations.load_demonstrations_with_summary.assert_called_once_with(
            source, feature_spec=spec, capacity=1,
        )

    def test_cli_import_memory_uses_real_semantic_validation_and_source_provenance(self) -> None:
        source = self.root / "teacher.jsonl"
        row = memory_row()
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        metadata = self.root / "metadata.json"
        metadata.write_text(json.dumps({
            "unknown": {"kept": True}, "source_path": "spoof", "source_sha256": "spoof",
        }), encoding="utf-8")
        path = self.root / "package"
        result, output, errors = self.cli(
            "import-memory", "--source", str(source), "--out", str(path),
            "--producer", "teacher", "--producer-kind", "human", "--metadata", str(metadata),
        )
        self.assertEqual(result, 0, errors)
        report = json.loads(output)
        self.assertEqual(report["kind"], "memory")
        self.assertEqual(report["count"], 1)
        info = open_dataset(path)
        self.assertEqual(info.manifest["producer"], {"kind": "human", "name": "teacher"})
        self.assertEqual(info.manifest["metadata"], {
            "unknown": {"kept": True}, "source_path": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        })
        self.assertEqual(list(iter_rows(path, expected_kind="memory")), [row])
        self.assertEqual(report["hash"], dataset_fingerprint(path))
        result, verified, errors = self.cli("verify", str(path))
        self.assertEqual(result, 0, errors)
        self.assertEqual(json.loads(verified), report)

    def test_cli_import_memory_gzip_source_uses_real_semantic_loader(self) -> None:
        source = self.root / "teacher.jsonl.gz"
        row = memory_row()
        source.write_bytes(gzip.compress((json.dumps(row) + "\n").encode("utf-8")))
        path = self.root / "package"
        result, output, errors = self.cli(
            "import-memory", "--source", str(source), "--out", str(path), "--producer", "test",
        )
        self.assertEqual(result, 0, errors)
        self.assertEqual(json.loads(output)["count"], 1)
        self.assertEqual(list(iter_rows(path, expected_kind="memory")), [row])
        self.assertEqual(open_dataset(path).manifest["metadata"]["source_sha256"], dataset_fingerprint(source))

    def test_cli_legacy_real_import_and_verify_without_site_packages(self) -> None:
        source = self.root / "original" / "label"
        source.mkdir(parents=True)
        for index in range(3):
            scene = {
                "player": [10 + index, 400], "enemies": [], "enemy_bullets": [],
                "enemy_laser": [], "resources": [], "unknown": {"capture": index},
            }
            file = source / f"capture_{index}.json"
            file.write_text(json.dumps(scene), encoding="utf-8")
            timestamp_ns = 1_700_000_000_000_000_000 + index * 100_000_000
            os.utime(file, ns=(timestamp_ns, timestamp_ns))
        path = self.root / "package"
        repository = Path(__file__).resolve().parents[2]
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        for arguments in (
            ["import-legacy", "--source", str(source.parent), "--out", str(path), "--producer", "archive"],
            ["verify", str(path)],
        ):
            with self.subTest(command=arguments[0]):
                result = subprocess.run(
                    [sys.executable, "-S", "-m", "training.trajectories", *arguments],
                    cwd=repository, env=environment, capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), {
                    "kind": "legacy", "count": 3, "hash": dataset_fingerprint(path),
                })
        info = open_dataset(path)
        self.assertIs(info.manifest["capabilities"]["supervised_training"], False)
        rows = list(iter_rows(path, expected_kind="legacy"))
        self.assertEqual([row["source_id"] for row in rows], [0, 1, 2])
        self.assertEqual(rows[2]["observed"]["unknown"], {"capture": 2})
        self.assertIn("source_labels", [entry["role"] for entry in info.manifest["files"]])

    def test_cli_import_memory_rejects_bad_semantics_before_creating_target(self) -> None:
        row = memory_row()
        row["frames"] = -1
        source = self.root / "bad.jsonl"
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        path = self.root / "package"
        result, output, errors = self.cli(
            "import-memory", "--source", str(source), "--out", str(path), "--producer", "test",
        )
        self.assertEqual(result, 1)
        self.assertEqual(output, "")
        self.assertIn("frames", errors)
        self.assertFalse(path.exists())

    def test_cli_import_legacy_uses_exact_adapter_contract(self) -> None:
        source = self.root / "source"
        source.mkdir()
        path = self.root / "package"
        metadata = self.root / "metadata.json"
        metadata.write_text('{"future":{"note":"preserve"}}', encoding="utf-8")
        legacy_module = ModuleType("training.legacy")

        def import_legacy_dataset(
            source_path: Path, output: Path, *, producer: dict[str, object],
            metadata: dict[str, object] | None = None,
        ) -> DatasetInfo:
            self.assertEqual(source_path, source)
            with DatasetWriter(output, kind="legacy", producer=producer, metadata=metadata) as writer:
                writer.write(legacy_row())
            return open_dataset(output)

        legacy_module.import_legacy_dataset = mock.Mock(side_effect=import_legacy_dataset)
        with mock.patch.dict(sys.modules, {"training.legacy": legacy_module}):
            result, output, errors = self.cli(
                "import-legacy", "--source", str(source), "--out", str(path),
                "--producer", "archive", "--metadata", str(metadata),
            )
        self.assertEqual(result, 0, errors)
        legacy_module.import_legacy_dataset.assert_called_once_with(
            source, path, producer={"kind": "legacy", "name": "archive"},
            metadata={"future": {"note": "preserve"}},
        )
        self.assertEqual(json.loads(output)["kind"], "legacy")
        self.assertIs(open_dataset(path).manifest["capabilities"]["supervised_training"], False)

    def test_cli_failures_return_one_and_do_not_print_success(self) -> None:
        for arguments in ((), ("unknown",), ("verify", str(self.root / "missing"))):
            with self.subTest(arguments=arguments):
                result, output, errors = self.cli(*arguments)
                self.assertEqual(result, 1)
                self.assertEqual(output, "")
                self.assertTrue(errors)
        result, output, errors = self.cli("--help")
        self.assertEqual(result, 0)
        self.assertIn("verify", output)
        self.assertEqual(errors, "")

    def test_cli_rejects_invalid_metadata_and_source_mutation_without_publication(self) -> None:
        source = self.root / "source.jsonl"
        source.write_text(json.dumps(memory_row()) + "\n", encoding="utf-8")
        metadata = self.root / "metadata.json"
        for index, text in enumerate(("[]", '{"a":1,"a":2}', '{"a":NaN}')):
            metadata.write_text(text, encoding="utf-8")
            path = self.root / str(index)
            with mock.patch.object(trajectories, "_validate_memory"):
                result, output, errors = self.cli(
                    "import-memory", "--source", str(source), "--out", str(path),
                    "--producer", "test", "--metadata", str(metadata),
                )
            self.assertEqual(result, 1)
            self.assertFalse(path.exists())
        path = self.root / "changed-source"

        def mutate_source(path: Path, *, expected_kind: str) -> Iterator[dict[str, object]]:
            yield memory_row()
            source.write_text("changed after validation", encoding="utf-8")

        with mock.patch.object(trajectories, "_validate_memory"):
            with mock.patch.object(trajectories, "iter_rows", side_effect=mutate_source):
                result, output, errors = self.cli(
                    "import-memory", "--source", str(source), "--out", str(path), "--producer", "test",
                )
        self.assertEqual(result, 1)
        self.assertIn("source changed", errors)
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
