"""Small, standard-library trajectory packages with explicit evidence boundaries.

A package is ``data/trajectories/<id>/{manifest.json,records.jsonl.gz}`` plus
registered attachments. Memory records keep their existing ``schema_version=2``;
legacy records keep ``auto_th10.legacy_trajectory`` version 1. The manifest names
the former ``auto_th10.memory_transition`` without adding fields to its rows.
Capabilities describe these formats, never arbitrary producer/metadata claims.

DatasetWriter reserves its destination with an exclusive mkdir. Its public
``staging_path`` is therefore the destination itself, not a renamed sibling.
Until the final manifest is written, readers reject the incomplete directory.
Rollback removes only identifiable files owned or explicitly registered by this
writer; unexpected files are retained, along with their containing directory.
No game, native extension, NumPy or Torch is imported by the package core.
"""

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import re
import stat
import sys
import zlib
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PureWindowsPath
from typing import BinaryIO, TextIO

DATASET_SCHEMA = "auto_th10.trajectory_dataset"
DATASET_SCHEMA_VERSION = 1
MEMORY_RECORD_SCHEMA = "auto_th10.memory_transition"
LEGACY_RECORD_SCHEMA = "auto_th10.legacy_trajectory"
_RECORDS_NAME = "records.jsonl.gz"
_MANIFEST_NAME = "manifest.json"
_RECORD_SCHEMAS = {
    "memory": {"name": MEMORY_RECORD_SCHEMA, "version": 2},
    "legacy": {"name": LEGACY_RECORD_SCHEMA, "version": 1},
}
_CAPABILITIES = {
    "memory": {
        "geometry": True, "executed_actions": True, "bullet_velocity": True,
        "game_frames": True, "supervised_training": True,
    },
    "legacy": {
        "geometry": True, "executed_actions": False, "bullet_velocity": False,
        "game_frames": False, "supervised_training": False,
    },
}
_PRODUCER_KINDS = frozenset(("script", "model", "human", "legacy", "unknown"))
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_UNSAFE_MEMBER = re.compile(r'[<>:"|?*\x00-\x1f]')
_WINDOWS_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    directory: Path
    manifest: dict[str, object]
    kind: str
    records_path: Path
    record_count: int


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {value}")
    return number


def _json_object(text: str | bytes, location: str) -> dict[str, object]:
    try:
        value = json.loads(
            text, object_pairs_hook=_unique_object,
            parse_constant=_reject_constant, parse_float=_finite_float,
        )
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ValueError(f"{location}: {error}") from error


def _json_text(value: dict[str, object], location: str) -> str:
    if not isinstance(value, dict):
        raise ValueError(f"{location}: expected an object")
    try:
        text = json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError(f"{location}: not finite JSON: {error}") from error
    # JSON permits coerced dictionary keys, but the resulting object must still
    # have unique keys (e.g. 1 and "1" must not silently collapse on reload).
    _json_object(text, location)
    return text


def _integer(value: object, name: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (not bool)")
    return value


def _kind(value: object) -> str:
    if not isinstance(value, str) or value not in _RECORD_SCHEMAS:
        raise ValueError(f"unknown trajectory kind {value!r}")
    return value


def _nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _producer(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("producer must be an object")
    kind = value.get("kind")
    if not isinstance(kind, str) or kind not in _PRODUCER_KINDS:
        raise ValueError(f"unknown producer kind {kind!r}")
    _nonempty_string(value.get("name"), "producer.name")
    return value


def _validate_row(row: dict[str, object], kind: str) -> None:
    version = _integer(row.get("schema_version"), "record schema_version", minimum=1)
    expected = _RECORD_SCHEMAS[kind]
    if version != expected["version"]:
        raise ValueError(f"{kind} records require schema_version={expected['version']}")
    if kind == "legacy" or "schema" in row:
        if row.get("schema") != expected["name"]:
            raise ValueError(f"{kind} record schema must be {expected['name']!r}")


def _member_name(name: object) -> str:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"invalid relative member path {name!r}")
    windows = PureWindowsPath(name)
    parts = name.split("/")
    if windows.drive or windows.root or any(
        part in ("", ".", "..") or part.endswith((".", " "))
        or _UNSAFE_MEMBER.search(part) or _WINDOWS_DEVICE.fullmatch(part)
        for part in parts
    ):
        raise ValueError(f"invalid relative member path {name!r}")
    return name


def _is_link(info: os.stat_result) -> bool:
    # Reparse points include Windows junctions, which is_symlink alone misses.
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _directory(path: Path) -> os.stat_result:
    info = path.lstat()
    if _is_link(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"{path}: expected a directory without symbolic links/junctions")
    return info


def _member_path(directory: Path, name: str) -> Path:
    _member_name(name)
    _directory(directory)
    current = directory
    parts = name.split("/")
    for index, part in enumerate(parts):
        current = current / part
        info = current.lstat()
        if _is_link(info):
            raise ValueError(f"{current}: symbolic links/junctions are forbidden")
        required = stat.S_ISREG if index == len(parts) - 1 else stat.S_ISDIR
        if not required(info.st_mode):
            raise ValueError(f"{current}: expected a regular member file/directory")
    return current


def _identity(info: os.stat_result) -> tuple[int, int] | None:
    return (info.st_dev, info.st_ino) if info.st_ino else None


def _signature(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _hash_file(path: Path) -> tuple[str, int]:
    before_path = path.lstat()
    if _is_link(before_path) or not stat.S_ISREG(before_path.st_mode):
        raise ValueError(f"{path}: expected a regular file without symbolic links")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while block := stream.read(1024 * 1024):
            digest.update(block)
            size += len(block)
        after = os.fstat(stream.fileno())
    current = path.lstat()
    if (
        _is_link(current) or _signature(before_path) != _signature(before)
        or _signature(before) != _signature(after)
        or _signature(after) != _signature(current) or size != after.st_size
    ):
        raise ValueError(f"{path}: file changed while hashing")
    return digest.hexdigest(), size


def _check_collision(name: str, registered: set[str]) -> None:
    folded = name.casefold()
    for previous in registered:
        other = previous.casefold()
        if folded == other or folded.startswith(other + "/") or other.startswith(folded + "/"):
            raise ValueError(f"duplicate/conflicting member path {name!r} and {previous!r}")


class _HashedReader:
    """Hash the compressed bytes actually supplied to the gzip decoder."""

    def __init__(self, raw: BinaryIO) -> None:
        self.raw = raw
        self.digest = hashlib.sha256()
        self.size = 0

    def read(self, size: int = -1) -> bytes:
        block = self.raw.read(size)
        self.digest.update(block)
        self.size += len(block)
        return block


class _RecordsText(io.TextIOWrapper):
    """Count universal-newline records through each supported text read path."""

    def __init__(self, compressed: gzip.GzipFile, path: Path) -> None:
        super().__init__(compressed, encoding="utf-8", newline="")
        self._path = path
        self._breaks = 0
        self._last = ""

    @property
    def record_count(self) -> int:
        return self._breaks + int(bool(self._last) and self._last not in "\r\n")

    def _count(self, text: str) -> str:
        if text:
            self._breaks += text.count("\r") + text.count("\n") - text.count("\r\n")
            if self._last == "\r" and text.startswith("\n"):
                self._breaks -= 1
            self._last = text[-1]
        return text

    def read(self, size: int | None = -1) -> str:
        try:
            return self._count(super().read(size))
        except (OSError, EOFError, UnicodeError, zlib.error) as error:
            raise ValueError(f"{self._path}: cannot read trajectory: {error}") from error

    def readline(self, size: int = -1) -> str:
        try:
            return self._count(super().readline(size))
        except (OSError, EOFError, UnicodeError, zlib.error) as error:
            raise ValueError(f"{self._path}: cannot read trajectory: {error}") from error

    def __next__(self) -> str:
        line = self.readline()
        if not line:
            raise StopIteration
        return line

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        raise io.UnsupportedOperation("verified trajectory records are forward-only")

    def seekable(self) -> bool:
        return False


@contextmanager
def _open_records_text(path: Path, entry: dict[str, object]) -> Iterator[TextIO]:
    before_path = _member_path(path.parent, path.name).lstat()
    with path.open("rb") as raw:
        before = os.fstat(raw.fileno())
        if _signature(before_path) != _signature(before):
            raise ValueError(f"{path}: file changed while opening trajectory")
        hashed = _HashedReader(raw)
        with gzip.GzipFile(fileobj=hashed, mode="rb") as compressed:
            with _RecordsText(compressed, path) as stream:
                yield stream
                # A normal early return still verifies the entire stream in bounded
                # chunks. Exceptions/GeneratorExit skip this, preserving the caller's
                # original error and avoiding further reads during cancellation.
                while stream.read(1024 * 1024):
                    pass
                count = stream.record_count
        after = os.fstat(raw.fileno())
    current = _member_path(path.parent, path.name).lstat()
    if _signature(before) != _signature(after) or _signature(after) != _signature(current):
        raise ValueError(f"{path}: file changed while reading trajectory")
    if hashed.size != entry["bytes"]:
        raise ValueError(f"{path}: bytes size mismatch")
    if hashed.digest.hexdigest() != entry["sha256"].lower():
        raise ValueError(f"{path}: SHA256 mismatch")
    if count != entry["records"]:
        raise ValueError(f"records count mismatch: declared {entry['records']}, read {count}")


def _stream_rows(stream: TextIO, kind: str, path: Path) -> Iterator[dict[str, object]]:
    try:
        for number, line in enumerate(stream, start=1):
            row = _json_object(line, f"{path}:{number}")
            try:
                _validate_row(row, kind)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            yield row
    except (OSError, EOFError, UnicodeError, zlib.error) as error:
        raise ValueError(f"{path}: cannot read trajectory: {error}") from error


def _inspect_dataset(path: Path, expected_kind: str | None) -> tuple[DatasetInfo, bytes]:
    if expected_kind is not None:
        _kind(expected_kind)
    directory = Path(os.path.abspath(path))
    _directory(directory)
    manifest_path = _member_path(directory, _MANIFEST_NAME)
    raw = manifest_path.read_bytes()
    manifest = _json_object(raw, str(manifest_path))
    if manifest.get("schema") != DATASET_SCHEMA:
        raise ValueError("unknown dataset manifest schema")
    version = _integer(manifest.get("schema_version"), "manifest schema_version", minimum=1)
    if version != DATASET_SCHEMA_VERSION:
        raise ValueError(f"unsupported dataset manifest schema_version={version}")
    if manifest.get("dataset_id") != directory.name:
        raise ValueError("manifest dataset_id must match its directory name")
    kind = _kind(manifest.get("kind"))
    if expected_kind is not None and kind != expected_kind:
        raise ValueError(f"expected {expected_kind} dataset, found {kind}")
    schema = manifest.get("record_schema")
    expected_schema = _RECORD_SCHEMAS[kind]
    if not isinstance(schema, dict) or schema.get("name") != expected_schema["name"]:
        raise ValueError(f"{kind} record_schema name must be {expected_schema['name']!r}")
    if _integer(schema.get("version"), "record_schema.version", minimum=1) != expected_schema["version"]:
        raise ValueError(f"unsupported {kind} record_schema version")
    capabilities = manifest.get("capabilities")
    if not isinstance(capabilities, dict):
        raise ValueError("capabilities must be an object")
    for name, expected in _CAPABILITIES[kind].items():
        if type(capabilities.get(name)) is not bool or capabilities[name] is not expected:
            raise ValueError(f"{kind} capability {name} must be {expected}")
    for name, enabled in capabilities.items():
        if type(enabled) is not bool or name not in _CAPABILITIES[kind]:
            raise ValueError(f"unknown/invalid capability {name!r}")
    _producer(manifest.get("producer"))
    if not isinstance(manifest.get("metadata"), dict):
        raise ValueError("metadata must be an object")
    created_at = _nonempty_string(manifest.get("created_at"), "created_at")
    try:
        created = datetime.fromisoformat(created_at)
    except ValueError as error:
        raise ValueError("created_at must be a UTC ISO timestamp") from error
    if created.tzinfo is None or created.utcoffset() != timedelta(0):
        raise ValueError("created_at must be a UTC ISO timestamp")

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("manifest files must be a nonempty array")
    registered = {_MANIFEST_NAME}
    records_path: Path | None = None
    records_entry: dict[str, object] | None = None
    count: int | None = None
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("manifest file entry must be an object")
        name = _member_name(entry.get("path"))
        _check_collision(name, registered)
        registered.add(name)
        role = _nonempty_string(entry.get("role"), "file role")
        size = _integer(entry.get("bytes"), f"{name}.bytes", minimum=0)
        expected_hash = entry.get("sha256")
        if not isinstance(expected_hash, str) or _SHA256.fullmatch(expected_hash) is None:
            raise ValueError(f"{name}: sha256 must contain 64 hexadecimal characters")
        member = _member_path(directory, name)
        actual_hash, actual_size = _hash_file(member)
        if size != actual_size:
            raise ValueError(f"{name}: bytes size mismatch")
        if expected_hash.lower() != actual_hash:
            raise ValueError(f"{name}: SHA256 mismatch")
        if role == "records":
            if records_path is not None or name != _RECORDS_NAME:
                raise ValueError(f"exactly one records member named {_RECORDS_NAME} is required")
            records_path = member
            records_entry = entry
            count = _integer(entry.get("records"), "records count", minimum=1)
        elif name.casefold() == _RECORDS_NAME.casefold() or "records" in entry:
            raise ValueError("only the records member may declare a records count")
    if records_path is None or records_entry is None or count is None:
        raise ValueError("manifest is missing its records member")
    if "record_count" in manifest:
        if _integer(manifest["record_count"], "record_count", minimum=1) != count:
            raise ValueError("record_count disagrees with records member count")
    with _open_records_text(records_path, records_entry) as stream:
        for _ in _stream_rows(stream, kind, records_path):
            pass
    # The fingerprint must describe the same manifest whose members were checked.
    if _member_path(directory, _MANIFEST_NAME).read_bytes() != raw:
        raise ValueError("manifest changed during dataset validation")
    return DatasetInfo(directory, manifest, kind, records_path, count), raw


def open_dataset(path: Path, *, expected_kind: str | None = None) -> DatasetInfo:
    """Validate a completed directory, hashing members and streaming every row.

    This verifies the envelope/schema only; loaders validate snapshot/legacy
    semantics. Unknown metadata is preserved and conveys no training authority.
    """
    return _inspect_dataset(path, expected_kind)[0]


@contextmanager
def open_trajectory_text(path: Path, *, expected_kind: str) -> Iterator[TextIO]:
    """Open package records or a backwards-compatible JSONL/GZ file.

    Package reads are forward-only and checked against the validated manifest on
    normal exit, draining an unread tail in bounded chunks. Consumer exceptions
    (including generator cancellation) propagate without draining or rechecking.
    """
    _kind(expected_kind)
    path = Path(path)
    if path.is_dir():
        info = open_dataset(path, expected_kind=expected_kind)
        entry = next(item for item in info.manifest["files"] if item["role"] == "records")
        with _open_records_text(info.records_path, entry) as stream:
            yield stream
        return
    name = path.name.lower()
    if name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            yield stream
    elif name.endswith(".jsonl"):
        with path.open("r", encoding="utf-8", newline="") as stream:
            yield stream
    else:
        raise ValueError(f"{path}: expected a dataset directory, .jsonl or .jsonl.gz")


def iter_rows(path: Path, *, expected_kind: str) -> Iterator[dict[str, object]]:
    """Yield strict JSON objects, rejecting incompatible bare-file schemas too."""
    with open_trajectory_text(path, expected_kind=expected_kind) as stream:
        yield from _stream_rows(stream, expected_kind, Path(path))


def dataset_fingerprint(path: Path) -> str:
    """Hash verified manifest bytes for a package, or exact bytes for a file."""
    path = Path(path)
    if path.is_dir():
        _, raw = _inspect_dataset(path, None)
        return hashlib.sha256(raw).hexdigest()
    return _hash_file(path)[0]


class DatasetWriter:
    """Stream records into an exclusively reserved directory; publish manifest last.

    Attachments are written by adapters under ``staging_path`` and explicitly
    adopted with add_attachment. Registered files must remain unchanged. An
    existing destination, including an empty directory, is always refused.
    """

    def __init__(
        self, path: Path, *, kind: str, producer: dict[str, object],
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.staging_path = Path(os.path.abspath(path))
        self._kind = _kind(kind)
        self._producer = _producer(_json_object(_json_text(producer, "producer"), "producer"))
        self._metadata = _json_object(
            _json_text({} if metadata is None else metadata, "metadata"), "metadata"
        )
        self._stack = ExitStack()
        self._stream: TextIO | None = None
        self._entered = False
        self._closed = False
        self._failed = False
        self._directory_identity: tuple[int, int] | None = None
        self._owns_directory = False
        self._owned_files: dict[str, tuple[int, int] | None] = {}
        self._owned_directories: dict[str, tuple[int, int] | None] = {}
        self._attachments: list[dict[str, object]] = []
        self._record_count = 0

    def __enter__(self) -> DatasetWriter:
        if self._entered:
            raise RuntimeError("DatasetWriter cannot be entered twice")
        self._entered = True
        path = self.staging_path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.mkdir()  # No exist_ok: an existing empty directory is not ours.
            self._owns_directory = True
            self._directory_identity = _identity(_directory(path))
            raw = self._stack.enter_context((path / _RECORDS_NAME).open("xb"))
            self._owned_files[_RECORDS_NAME] = _identity(os.fstat(raw.fileno()))
            # Live collection writes between steps while the game keeps running;
            # compression CPU time can widen the frame interval before the next action.
            compressed = self._stack.enter_context(gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0,
            ))
            self._stream = self._stack.enter_context(io.TextIOWrapper(
                compressed, encoding="utf-8", newline="\n",
            ))
            return self
        except BaseException as error:
            self._abort(error)
            raise

    def _require_active(self) -> None:
        if self._stream is None or self._closed:
            raise RuntimeError("DatasetWriter is not open")
        self._require_owned_directory()

    def _require_owned_directory(self) -> None:
        info = _directory(self.staging_path)
        if self._directory_identity is None or _identity(info) != self._directory_identity:
            raise ValueError("dataset staging directory ownership changed/cannot be confirmed")

    def write(self, row: dict[str, object]) -> None:
        """Validate one row before writing one strict JSONL line, without buffering rows."""
        self._require_active()
        try:
            if not isinstance(row, dict):
                raise ValueError("record must be an object")
            _validate_row(row, self._kind)
            text = _json_text(row, "record")
            self._stream.write(text + "\n")
            self._record_count += 1
        except BaseException:
            self._failed = True
            raise

    def add_attachment(self, name: str, *, role: str) -> None:
        """Adopt an existing regular staging file and snapshot its hash and size."""
        self._require_active()
        name = _member_name(name)
        role = _nonempty_string(role, "attachment role")
        if role == "records":
            raise ValueError("attachment role cannot be records")
        registered = {_MANIFEST_NAME, _RECORDS_NAME}
        registered.update(entry["path"] for entry in self._attachments)
        _check_collision(name, registered)
        path = _member_path(self.staging_path, name)
        digest, size = _hash_file(path)
        self._attachments.append({"path": name, "role": role, "sha256": digest, "bytes": size})
        self._owned_files[name] = _identity(path.lstat())
        for parent in path.parents:
            if parent == self.staging_path:
                break
            relative = parent.relative_to(self.staging_path).as_posix()
            self._owned_directories[relative] = _identity(_directory(parent))

    def _check_contents(self) -> None:
        expected_files = set(self._owned_files)
        expected_directories = set(self._owned_directories)

        def walk_error(error: OSError) -> None:
            raise error

        for root, directories, files in os.walk(
            self.staging_path, followlinks=False, onerror=walk_error,
        ):
            for name in directories + files:
                path = Path(root) / name
                relative = path.relative_to(self.staging_path).as_posix()
                info = path.lstat()
                if _is_link(info):
                    raise ValueError(f"{path}: symbolic links/junctions are forbidden")
                if stat.S_ISDIR(info.st_mode):
                    if relative not in expected_directories:
                        raise ValueError(f"unregistered staging directory {relative!r}")
                    identity = self._owned_directories[relative]
                else:
                    if not stat.S_ISREG(info.st_mode) or relative not in expected_files:
                        raise ValueError(f"unregistered staging file {relative!r}")
                    identity = self._owned_files[relative]
                if identity is None or _identity(info) != identity:
                    raise ValueError(f"{path}: staging member ownership changed/cannot be confirmed")

    def _finish(self) -> None:
        self._require_owned_directory()
        if self._failed:
            raise ValueError("a failed record write prevents dataset publication")
        if not self._record_count:
            raise ValueError("cannot publish an empty trajectory dataset")
        self._check_contents()
        records = _member_path(self.staging_path, _RECORDS_NAME)
        digest, size = _hash_file(records)
        for entry in self._attachments:
            path = _member_path(self.staging_path, entry["path"])
            if _hash_file(path) != (entry["sha256"], entry["bytes"]):
                raise ValueError(f"{entry['path']}: attachment changed after registration")
        manifest = {
            "schema": DATASET_SCHEMA,
            "schema_version": DATASET_SCHEMA_VERSION,
            "dataset_id": self.staging_path.name,
            "kind": self._kind,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "record_schema": dict(_RECORD_SCHEMAS[self._kind]),
            "capabilities": dict(_CAPABILITIES[self._kind]),
            "producer": self._producer,
            "metadata": self._metadata,
            "record_count": self._record_count,
            "files": [{
                "path": _RECORDS_NAME, "role": "records", "sha256": digest,
                "bytes": size, "records": self._record_count,
            }, *self._attachments],
        }
        content = (_json_text(manifest, "manifest") + "\n").encode("utf-8")
        path = self.staging_path / _MANIFEST_NAME
        with path.open("xb") as stream:
            self._owned_files[_MANIFEST_NAME] = _identity(os.fstat(stream.fileno()))
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        open_dataset(self.staging_path, expected_kind=self._kind)

    def _cleanup(self, error: BaseException) -> None:
        if not self._owns_directory:
            return
        try:
            self._require_owned_directory()
        except (OSError, ValueError) as ownership_error:
            error.add_note(f"staging retained: {ownership_error}")
            return
        # Remove a possibly complete manifest first, before deleting any payload.
        names = sorted(self._owned_files, key=lambda name: name != _MANIFEST_NAME)
        for name in names:
            path = self.staging_path / name
            try:
                _member_path(self.staging_path, name)
                identity = self._owned_files[name]
                if identity is None or _identity(path.lstat()) != identity:
                    error.add_note(f"{path}: retained; file ownership changed/cannot be confirmed")
                    continue
                path.unlink()
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as cleanup_error:
                error.add_note(f"{path}: cleanup failed: {cleanup_error}")
        directories = sorted(self._owned_directories, key=lambda name: name.count("/"), reverse=True)
        for name in directories:
            path = self.staging_path / name
            try:
                info = _directory(path)
                identity = self._owned_directories[name]
                if identity is not None and _identity(info) == identity:
                    path.rmdir()
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as cleanup_error:
                error.add_note(f"{path}: directory retained: {cleanup_error}")
        try:
            self._require_owned_directory()
            self.staging_path.rmdir()
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as cleanup_error:
            error.add_note(f"{self.staging_path}: staging retained: {cleanup_error}")

    def _abort(self, error: BaseException) -> None:
        try:
            self._stack.close()
        except BaseException as close_error:
            error.add_note(f"closing trajectory failed: {close_error}")
        self._closed = True
        self._stream = None
        self._cleanup(error)

    def __exit__(
        self, exc_type: type[BaseException] | None,
        exc_value: BaseException | None, traceback: object,
    ) -> bool:
        if exc_value is not None:
            self._abort(exc_value)
            return False
        try:
            self._stack.close()
            self._stream = None
            self._finish()
        except BaseException as error:
            self._abort(error)
            raise
        self._closed = True
        return False


def _validate_memory(path: Path) -> None:
    # Editable native imports may print build diagnostics. Keep CLI stdout a
    # single JSON result, including when the first semantic validation fails.
    with redirect_stdout(sys.stderr):
        from .demonstrations import load_demonstrations_with_summary
        from .rl.features import FeatureSpec

        load_demonstrations_with_summary(path, feature_spec=FeatureSpec(), capacity=1)


def _metadata_file(path: Path | None) -> dict[str, object]:
    if path is None:
        return {}
    return _json_object(path.read_bytes(), str(path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.trajectories",
        description="Import and verify versioned trajectory datasets without opening the game.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    memory = commands.add_parser("import-memory", help="package complete schema-2 memory JSONL")
    memory.add_argument("--source", required=True, type=Path)
    memory.add_argument("--out", required=True, type=Path)
    memory.add_argument("--producer", required=True)
    memory.add_argument("--producer-kind", choices=("script", "model", "human", "unknown"), default="unknown")
    memory.add_argument("--metadata", type=Path)
    legacy = commands.add_parser("import-legacy", help="preserve sparse legacy geometry and attachments")
    legacy.add_argument("--source", required=True, type=Path)
    legacy.add_argument("--out", required=True, type=Path)
    legacy.add_argument("--producer", required=True)
    legacy.add_argument("--metadata", type=Path)
    verify = commands.add_parser("verify", help="check hashes, schemas and kind-specific semantics")
    verify.add_argument("dataset", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        return 0 if error.code == 0 else 1
    try:
        if args.command == "import-memory":
            if not args.source.is_file():
                raise ValueError("import-memory --source must be a file")
            source_hash = dataset_fingerprint(args.source)
            _validate_memory(args.source)
            metadata = _metadata_file(args.metadata)
            metadata.update(source_path=str(args.source), source_sha256=source_hash)
            with DatasetWriter(
                args.out, kind="memory",
                producer={"kind": args.producer_kind, "name": args.producer}, metadata=metadata,
            ) as writer:
                for row in iter_rows(args.source, expected_kind="memory"):
                    writer.write(row)
                if dataset_fingerprint(args.source) != source_hash:
                    raise ValueError("source changed during memory import")
            info = open_dataset(args.out, expected_kind="memory")
        elif args.command == "import-legacy":
            from .legacy import import_legacy_dataset

            info = import_legacy_dataset(
                args.source, args.out, producer={"kind": "legacy", "name": args.producer},
                metadata=_metadata_file(args.metadata),
            )
        else:
            info = open_dataset(args.dataset)
            if info.kind == "memory":
                _validate_memory(info.directory)
            else:
                from .legacy import load_legacy_trajectory

                load_legacy_trajectory(info.directory)
        print(json.dumps({
            "kind": info.kind, "count": info.record_count,
            "hash": dataset_fingerprint(info.directory),
        }, allow_nan=False))
        return 0
    except (OSError, EOFError, ValueError, TypeError, ImportError, RuntimeError, RecursionError) as error:
        print(f"trajectory error: {error}", file=sys.stderr)
        for note in getattr(error, "__notes__", ()):
            print(note, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
