"""Build a standalone, importable OCI layout tarball for the published tag.

The download must be a faithful snapshot of the release that was current when
the request was accepted:

* The release is captured once, under a shared lock.  Packaging then runs
  without holding that lock, so a concurrent publish only adds blobs (the
  store is append-only) and cannot change what this download contains.
* ``index.json`` in the tar carries the tag as an
  ``org.opencontainers.image.ref.name`` annotation on the descriptor that
  points at the published image index.  Without that annotation offline
  importers have no tag to import.
* Every object that goes into the tar -- the published index, each manifest,
  each config and each layer -- is checked against the size and digest that
  reference it *while it is copied*.  A missing or corrupt object aborts the
  download and is reported by digest; no archive is returned.
* Shared blobs (a layer or config used by more than one manifest) are written
  exactly once.
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterable

from .oci import (
    INDEX_MEDIA_TYPE,
    MANIFEST_MEDIA_TYPE,
    blob_file,
    load_json_bytes,
    parse_digest,
)
from .store import (
    TAG_ANNOTATION,
    VERSION_ANNOTATION,
    Store,
)
from .util import json_bytes

_LAYOUT_MARKER = json_bytes({"imageLayoutVersion": "1.0.0"})


@dataclass(frozen=True)
class BundleProblem:
    """One object that prevents a trustworthy archive from being produced."""

    digest: str
    kind: str
    reason: str


class BundleError(Exception):
    """Raised when the archive cannot be produced; nothing is returned."""

    def __init__(self, problems: Iterable[BundleProblem]):
        self.problems = list(problems)
        text = "；".join(
            f"{problem.digest}（{problem.kind}）：{problem.reason}"
            for problem in self.problems
        )
        super().__init__(text or "无法生成完整布局")


@dataclass(frozen=True)
class ReleaseSnapshot:
    """The release captured when the download request was accepted."""

    tag: str
    version: str
    index_digest: str
    index_size: int
    index_bytes: bytes
    index_document: dict[str, Any]


def _blob_file(store: Store, digest: str) -> Path:
    return blob_file(store.root, digest)


def _check_bytes(
    digest: str, kind: str, data: bytes, expected_size: int | None
) -> BundleProblem | None:
    parsed = parse_digest(digest)
    if parsed is None:
        return BundleProblem(digest, kind, "摘要非法")
    algorithm, hexdigest = parsed
    if expected_size is not None and len(data) != expected_size:
        return BundleProblem(
            digest,
            kind,
            f"大小不符：引用记录 {expected_size} 字节，实际 {len(data)} 字节",
        )
    if hashlib.new(algorithm, data).hexdigest() != hexdigest:
        return BundleProblem(digest, kind, "内容 SHA-256 与引用摘要不符")
    return None


def snapshot_current(store: Store) -> ReleaseSnapshot | None:
    """Capture the currently published release exactly once.

    Reading the bookkeeping state and the distribution ``index.json`` under a
    shared lock guarantees the returned version, index digest and index bytes
    all describe the same release, even if a publish commits immediately
    afterwards.
    """

    tag = store.cfg.tag
    with store.lock(exclusive=False):
        state = store.read_state()
        current = state.get("current")
        if not current:
            return None
        version = current.get("version")
        digest = current.get("indexDigest")
        size = current.get("indexSize")
        index = store.read_index()
        descriptor = store.tag_descriptors(index).get(tag)

        problems: list[BundleProblem] = []
        if descriptor is None:
            problems.append(
                BundleProblem("-", "index.json", f"标签 {tag} 未指向任何索引")
            )
        else:
            annotations = descriptor.get("annotations") or {}
            if not isinstance(annotations, dict):
                annotations = {}
            described_version = annotations.get(VERSION_ANNOTATION)
            if descriptor.get("digest") != digest:
                problems.append(
                    BundleProblem(
                        str(digest),
                        "index.json",
                        f"布局索引摘要 {descriptor.get('digest')} 与发布状态不一致",
                    )
                )
            if descriptor.get("size") != size:
                problems.append(
                    BundleProblem(
                        str(digest),
                        "index.json",
                        f"布局索引大小 {descriptor.get('size')} 与发布状态 {size} 不一致",
                    )
                )
            if (
                isinstance(described_version, str)
                and isinstance(version, str)
                and described_version != version
            ):
                problems.append(
                    BundleProblem(
                        str(digest),
                        "index.json",
                        f"布局索引标注版本 {described_version} 与发布状态 {version} 不一致",
                    )
                )
        if not isinstance(version, str) or not version:
            problems.append(
                BundleProblem(str(digest), "index.json", "发布状态缺少版本号")
            )
        if not isinstance(digest, str) or parse_digest(digest) is None:
            problems.append(BundleProblem(str(digest), "index.json", "索引摘要非法"))
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            problems.append(BundleProblem(str(digest), "index.json", "索引大小非法"))
        if problems:
            raise BundleError(problems)

        parsed = parse_digest(digest)
        assert parsed is not None
        path = _blob_file(store, digest)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise BundleError(
                [BundleProblem(digest, "index", "对象缺失：已发布索引不在对象库中")]
            )
        except OSError as exc:
            raise BundleError(
                [BundleProblem(digest, "index", f"无法读取：{exc}")]
            )
        problem = _check_bytes(digest, "index", data, size)
        if problem is not None:
            raise BundleError([problem])
        try:
            document = load_json_bytes(data)
        except ValueError as exc:
            raise BundleError(
                [BundleProblem(digest, "index", f"不是有效 JSON：{exc}")]
            )
        if not isinstance(document, dict):
            raise BundleError(
                [BundleProblem(digest, "index", "索引不是 JSON 对象")]
            )
        document_annotations = document.get("annotations")
        if not isinstance(document_annotations, dict):
            document_annotations = {}
        document_version = document_annotations.get(VERSION_ANNOTATION)
        if (
            isinstance(document_version, str)
            and document_version != version
        ):
            raise BundleError(
                [
                    BundleProblem(
                        digest,
                        "index",
                        f"索引内标注版本 {document_version} 与发布状态 {version} 不一致",
                    )
                ]
            )
        return ReleaseSnapshot(
            tag=tag,
            version=version,
            index_digest=digest,
            index_size=size,
            index_bytes=data,
            index_document=document,
        )


class _Branch:
    """Collects the blob graph, de-duplicating shared objects."""

    def __init__(self, store: Store):
        self.store = store
        self.problems: list[BundleProblem] = []
        self.entries: dict[str, dict[str, Any]] = {}

    def _add_json(
        self, descriptor: Any, kind: str, referrer: str
    ) -> dict[str, Any] | None:
        digest, size, problem = _descriptor_fields(descriptor, kind, referrer)
        if problem is not None:
            self.problems.append(problem)
            return None
        assert digest is not None and size is not None
        existing = self.entries.get(digest)
        if existing is not None:
            if existing["size"] != size:
                self.problems.append(
                    BundleProblem(
                        digest,
                        kind,
                        f"同一摘要被引用为不同大小（{existing['size']} / {size}）",
                    )
                )
            return existing.get("document")
        try:
            path = _blob_file(self.store, digest)
            with path.open("rb") as handle:
                data = handle.read(self.store.cfg.max_json_bytes + 1)
        except FileNotFoundError:
            self.problems.append(
                BundleProblem(digest, kind, f"对象缺失（被 {referrer} 引用）")
            )
            return None
        except OSError as exc:
            self.problems.append(
                BundleProblem(digest, kind, f"无法读取：{exc}")
            )
            return None
        if len(data) > self.store.cfg.max_json_bytes:
            self.problems.append(
                BundleProblem(digest, kind, "超过 JSON 解析上限")
            )
            return None
        problem = _check_bytes(digest, kind, data, size)
        if problem is not None:
            self.problems.append(problem)
            return None
        try:
            document = load_json_bytes(data)
        except ValueError as exc:
            self.problems.append(
                BundleProblem(digest, kind, f"不是有效 JSON：{exc}")
            )
            return None
        self.entries[digest] = {
            "digest": digest,
            "kind": kind,
            "size": len(data),
            "data": data,
            "document": document,
            "path": None,
        }
        return document

    def _add_layer(self, descriptor: Any, referrer: str) -> None:
        digest, size, problem = _descriptor_fields(descriptor, "layer", referrer)
        if problem is not None:
            self.problems.append(problem)
            return
        assert digest is not None and size is not None
        existing = self.entries.get(digest)
        if existing is not None:
            if existing["size"] != size:
                self.problems.append(
                    BundleProblem(
                        digest,
                        "layer",
                        f"同一摘要被引用为不同大小（{existing['size']} / {size}）",
                    )
                )
            return
        path = _blob_file(self.store, digest)
        try:
            actual = path.stat().st_size
        except FileNotFoundError:
            self.problems.append(
                BundleProblem(digest, "layer", f"对象缺失（被 {referrer} 引用）")
            )
            return
        except OSError as exc:
            self.problems.append(
                BundleProblem(digest, "layer", f"无法读取：{exc}")
            )
            return
        if actual != size:
            self.problems.append(
                BundleProblem(
                    digest,
                    "layer",
                    f"大小不符：引用记录 {size} 字节，实际 {actual} 字节",
                )
            )
            return
        self.entries[digest] = {
            "digest": digest,
            "kind": "layer",
            "size": size,
            "data": None,
            "document": None,
            "path": path,
        }

    def visit_index(self, document: Any, referrer: str) -> None:
        manifests = document.get("manifests") if isinstance(document, dict) else None
        if not isinstance(manifests, list):
            self.problems.append(
                BundleProblem(referrer, "index", "索引缺少 manifests 数组")
            )
            return
        for position, descriptor in enumerate(manifests):
            if not isinstance(descriptor, dict):
                self.problems.append(
                    BundleProblem(referrer, "index", f"manifests[{position}] 不是对象")
                )
                continue
            media_type = descriptor.get("mediaType")
            child_referrer = f"index:{descriptor.get('digest')}"
            if media_type == INDEX_MEDIA_TYPE:
                nested = self._add_json(descriptor, "index", referrer)
                if nested is not None:
                    self.visit_index(nested, child_referrer)
            elif media_type == MANIFEST_MEDIA_TYPE:
                manifest = self._add_json(descriptor, "manifest", referrer)
                if manifest is not None:
                    self._visit_manifest(manifest, child_referrer)
            else:
                self.problems.append(
                    BundleProblem(
                        str(descriptor.get("digest")),
                        "index",
                        f"不支持的媒体类型 {media_type!r}",
                    )
                )

    def _visit_manifest(self, document: Any, referrer: str) -> None:
        if not isinstance(document, dict):
            self.problems.append(
                BundleProblem(referrer, "manifest", "清单不是 JSON 对象")
            )
            return
        self._add_json(document.get("config"), "config", referrer)
        layers = document.get("layers")
        if not isinstance(layers, list):
            self.problems.append(
                BundleProblem(referrer, "manifest", "清单缺少 layers 数组")
            )
            return
        for position, layer in enumerate(layers):
            self._add_layer(layer, f"{referrer} layers[{position}]")


def _descriptor_fields(
    descriptor: Any, kind: str, referrer: str
) -> tuple[str | None, int | None, BundleProblem | None]:
    if not isinstance(descriptor, dict):
        return None, None, BundleProblem(referrer, kind, "descriptor 不是对象")
    digest = descriptor.get("digest")
    size = descriptor.get("size")
    if parse_digest(digest) is None:
        return digest if isinstance(digest, str) else "-", None, BundleProblem(
            digest if isinstance(digest, str) else "-",
            kind,
            "摘要非法",
        )
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        return digest, None, BundleProblem(digest, kind, "大小非法")
    if not isinstance(descriptor.get("mediaType"), str) or not descriptor.get(
        "mediaType"
    ):
        return digest, size, BundleProblem(digest, kind, "缺少 mediaType")
    return digest, size, None


class _VerifiedReader:
    """File wrapper that hashes exactly the bytes handed to ``tarfile``."""

    def __init__(self, handle: BinaryIO, algorithm: str, size: int, digest: str):
        self.handle = handle
        self.algorithm = algorithm
        self.digest = digest
        self.remaining = size
        self.hasher = hashlib.new(algorithm)
        self.too_long = False

    def read(self, amount: int = -1) -> bytes:
        if amount is None or amount < 0 or amount > self.remaining:
            amount = self.remaining
        if amount == 0:
            # tarfile stops at ``size``; an extra byte means the object is
            # larger than the reference says.
            if self.handle.read(1):
                self.too_long = True
            return b""
        chunk = self.handle.read(amount)
        if not chunk:
            raise BundleError(
                [
                    BundleProblem(
                        self.digest,
                        "blob",
                        f"对象被截断：引用记录 {self.remaining} 字节尚未读完",
                    )
                ]
            )
        self.remaining -= len(chunk)
        self.hasher.update(chunk)
        return chunk

    def verify(self) -> None:
        if self.too_long or self.remaining != 0:
            raise BundleError(
                [
                    BundleProblem(
                        self.digest,
                        "blob",
                        "大小与引用记录不一致",
                    )
                ]
            )
        if self.hasher.hexdigest() != self.digest.split(":", 1)[1]:
            raise BundleError(
                [
                    BundleProblem(
                        self.digest,
                        "blob",
                        "内容 SHA-256 与引用摘要不符",
                    )
                ]
            )


def _arcname(digest: str) -> str:
    algorithm, hexdigest = digest.split(":", 1)
    return f"blobs/{algorithm}/{hexdigest}"


def _add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(data))


def build_top_index(snapshot: ReleaseSnapshot) -> dict[str, Any]:
    """A standalone top-level index that names the tag and points at the image.

    The tag lives in the descriptor annotation, which is what ``skopeo``,
    ``crane`` and ``oras`` read.  Annotations on the index document itself do
    not carry a tag.
    """

    return {
        "schemaVersion": 2,
        "mediaType": INDEX_MEDIA_TYPE,
        "manifests": [
            {
                "mediaType": INDEX_MEDIA_TYPE,
                "digest": snapshot.index_digest,
                "size": snapshot.index_size,
                "annotations": {
                    TAG_ANNOTATION: snapshot.tag,
                    VERSION_ANNOTATION: snapshot.version,
                },
            }
        ],
        "annotations": {VERSION_ANNOTATION: snapshot.version},
    }


def write_bundle(
    store: Store, snapshot: ReleaseSnapshot, archive: tarfile.TarFile
) -> None:
    """Write a verified, importable layout to ``archive``.

    Raises :class:`BundleError` (with every problem found) before, or while,
    writing; callers discard the spooled archive in that case.
    """

    top_index = build_top_index(snapshot)
    branch = _Branch(store)
    # The published image index was already verified when snapshotting.
    branch.entries[snapshot.index_digest] = {
        "digest": snapshot.index_digest,
        "kind": "index",
        "size": snapshot.index_size,
        "data": snapshot.index_bytes,
        "document": snapshot.index_document,
        "path": None,
    }
    branch.visit_index(snapshot.index_document, f"index:{snapshot.index_digest}")
    if branch.problems:
        raise BundleError(branch.problems)

    _add_bytes(archive, "oci-layout", _LAYOUT_MARKER)
    _add_bytes(archive, "index.json", json_bytes(top_index))
    for entry in branch.entries.values():
        digest = entry["digest"]
        name = _arcname(digest)
        if entry["data"] is not None:
            _add_bytes(archive, name, entry["data"])
            continue
        parsed = parse_digest(digest)
        assert parsed is not None
        algorithm, _ = parsed
        path = entry["path"]
        try:
            with path.open("rb") as handle:
                reader = _VerifiedReader(handle, algorithm, entry["size"], digest)
                info = tarfile.TarInfo(name)
                info.size = entry["size"]
                info.mode = 0o644
                archive.addfile(info, reader)
                reader.verify()
        except BundleError:
            raise
        except OSError as exc:
            raise BundleError(
                [BundleProblem(digest, entry["kind"], f"无法读取：{exc}")]
            )
