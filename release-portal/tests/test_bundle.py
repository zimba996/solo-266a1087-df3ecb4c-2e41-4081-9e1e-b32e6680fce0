import io
import json
import tarfile

import pytest

from app.bundle import (
    ReleaseSnapshot,
    build_top_index,
    snapshot_current,
    write_bundle,
)
from app.oci import INDEX_MEDIA_TYPE, verify_layout
from app.store import TAG_ANNOTATION, VERSION_ANNOTATION
from app.versions import classify_name

from conftest import blob_path, make_layout

EXPORT = "/exports/current.oci"


def publish(app, tmp_path, version="1.0.0", tag="latest", shared=None):
    """Publish both architectures through the normal submit path."""

    manager = app.extensions["release_manager"]
    layouts = {}
    for arch in ("amd64", "arm64"):
        root = tmp_path / f"{tag}-{version}-{arch}"
        layout = make_layout(
            root,
            arch,
            version,
            layer_payloads=shared
            if shared is not None
            else [
                f"layer {i} of {arch} {version}".encode()
                for i in range(2)
            ],
        )
        layouts[arch] = layout
        manager.submit(layout["root"], classify_name(f"app-{version}-{arch}"), "x")
    return layouts


def fetch_tar(client):
    response = client.get(EXPORT)
    assert response.status_code == 200, response.get_data(as_text=True)
    assert not response.mimetype.startswith("text/html")
    return response, tarfile.open(fileobj=io.BytesIO(response.get_data()), mode="r")


def test_bundle_has_tag_on_descriptor(app, tmp_path):
    """The descriptor in index.json must carry the tag for offline import."""

    publish(app, tmp_path, "1.0.0")
    response, archive = fetch_tar(app.test_client())
    assert response.headers["Content-Disposition"] == (
        'attachment; filename="latest-1.0.0.oci.tar"'
    )
    document = json.loads(archive.extractfile("index.json").read())
    archived = {member.name: archive.extractfile(member).read()
                for member in archive.getmembers() if member.isfile()}
    archive.close()
    assert document["schemaVersion"] == 2
    assert document["mediaType"] == INDEX_MEDIA_TYPE
    (descriptor,) = document["manifests"]
    assert descriptor["annotations"][TAG_ANNOTATION] == "latest"
    assert descriptor["annotations"][VERSION_ANNOTATION] == "1.0.0"
    # The descriptor points at the published image index, not at a manifest.
    assert descriptor["digest"].split(":", 1)[1] in {
        name.split("/")[-1] for name in archived if name.startswith("blobs/")
    }
    assert "oci-layout" in archived
    assert json.loads(archived["oci-layout"])["imageLayoutVersion"] == "1.0.0"


def test_bundle_verifies_and_covers_every_referenced_object(app, tmp_path):
    import tempfile
    from pathlib import Path

    layouts = publish(app, tmp_path, "2.0.0")
    response, archive = fetch_tar(app.test_client())
    extract = Path(tempfile.mkdtemp())
    archive.extractall(extract)
    archive.close()

    report = verify_layout(extract, 10**9, 10**6)
    assert all(obj.status == "ok" for obj in report.objects), report.errors
    extracted = {path.name for path in (extract / "blobs" / "sha256").iterdir()}
    for layout in layouts.values():
        for digest in [layout["manifest"], layout["config"], *layout["layers"]]:
            assert digest.split(":", 1)[1] in extracted
    # The top-level index.json is a freshly built standalone index whose
    # descriptor matches the announced digest and the archived index blob.
    index_bytes = (extract / "index.json").read_bytes()
    document = json.loads(index_bytes)
    (descriptor,) = document["manifests"]
    assert descriptor["digest"] == response.headers["X-OCI-Index-Digest"]
    assert descriptor["size"] == len(
        (extract / "blobs" / "sha256" / descriptor["digest"].split(":", 1)[1]).read_bytes()
    )


def test_bundle_writes_shared_blobs_once(app, tmp_path):
    """A layer reused by both manifests must appear exactly once in the tar."""

    import hashlib

    shared = [b"shared base layer", b"shared second layer"]
    publish(app, tmp_path, "3.0.0", shared=shared)
    _, archive = fetch_tar(app.test_client())
    names = [member.name for member in archive.getmembers() if member.isfile()]
    archive.close()
    blobs = [name for name in names if name.startswith("blobs/")]
    assert len(blobs) == len(set(blobs))
    # The two shared layers appear once even though both architectures use them.
    for payload in shared:
        digest = hashlib.sha256(payload).hexdigest()
        assert blobs.count(f"blobs/sha256/{digest}") == 1


def test_snapshot_is_fixed_at_acceptance_while_publish_races(app, tmp_path, monkeypatch):
    """Packaging must keep serving the release that was current at accept time."""

    publish(app, tmp_path, "1.0.0")
    store = app.extensions["store"]
    snapshot = snapshot_current(store)
    assert snapshot.version == "1.0.0"

    # Publish a newer release while the first snapshot is being packaged.
    publish(app, tmp_path / "v2", "2.0.0")
    assert store.read_state()["current"]["version"] == "2.0.0"

    # The old snapshot still produces a coherent 1.0.0 archive.
    spool = io.BytesIO()
    with tarfile.open(fileobj=spool, mode="w") as archive:
        write_bundle(store, snapshot, archive)
    spool.seek(0)
    with tarfile.open(fileobj=spool, mode="r") as archive:
        document = json.loads(archive.extractfile("index.json").read())
        archived = {
            member.name: archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }
    (descriptor,) = document["manifests"]
    assert descriptor["annotations"][VERSION_ANNOTATION] == "1.0.0"
    assert descriptor["digest"] == snapshot.index_digest
    assert f"blobs/sha256/{snapshot.index_digest.split(':', 1)[1]}" in archived

    # A fresh request now serves the new version, and its filename matches.
    response, fresh = fetch_tar(app.test_client())
    fresh_doc = json.loads(fresh.extractfile("index.json").read())
    fresh.close()
    fresh_descriptor = fresh_doc["manifests"][0]
    assert fresh_descriptor["annotations"][VERSION_ANNOTATION] == "2.0.0"
    assert response.headers["Content-Disposition"].endswith('latest-2.0.0.oci.tar"')


@pytest.mark.parametrize("target", ["layer", "manifest", "config", "index"])
def test_bundle_refuses_when_object_missing(app, tmp_path, target):
    layouts = publish(app, tmp_path, "4.0.0")
    store = app.extensions["store"]
    if target == "layer":
        digest = layouts["amd64"]["layers"][0]
        blob_path(store.root, digest).unlink()
    elif target == "manifest":
        digest = layouts["arm64"]["manifest"]
        blob_path(store.root, digest).unlink()
    elif target == "config":
        digest = layouts["amd64"]["config"]
        blob_path(store.root, digest).unlink()
    else:
        digest = store.read_state()["current"]["indexDigest"]
        blob_path(store.root, digest).unlink()

    response = app.test_client().get(EXPORT)
    assert response.status_code == 409
    assert not response.mimetype.startswith("application/x-tar")
    body = response.get_data(as_text=True)
    assert digest in body
    assert "对象缺失" in body
    # No archive bytes leak into the error response.
    assert "application/x-tar" not in response.headers.get("Content-Type", "")


def test_bundle_refuses_corrupt_layer(app, tmp_path):
    layouts = publish(app, tmp_path, "5.0.0")
    store = app.extensions["store"]
    digest = layouts["arm64"]["layers"][0]
    path = blob_path(store.root, digest)
    data = bytearray(path.read_bytes())
    data[0] ^= 0xFF
    path.write_bytes(bytes(data))

    response = app.test_client().get(EXPORT)
    assert response.status_code == 409
    body = response.get_data(as_text=True)
    assert digest in body
    assert "SHA-256" in body or "摘要" in body


def test_bundle_refuses_truncated_layer(app, tmp_path):
    layouts = publish(app, tmp_path, "6.0.0")
    store = app.extensions["store"]
    digest = layouts["amd64"]["layers"][1]
    path = blob_path(store.root, digest)
    path.write_bytes(path.read_bytes()[:-1])

    response = app.test_client().get(EXPORT)
    assert response.status_code == 409
    assert digest in response.get_data(as_text=True)
    assert "大小不符" in response.get_data(as_text=True)


def test_bundle_refuses_oversized_layer(app, tmp_path):
    """A blob larger than its descriptor must be caught while copying."""

    layouts = publish(app, tmp_path, "6.1.0")
    store = app.extensions["store"]
    digest = layouts["arm64"]["layers"][1]
    path = blob_path(store.root, digest)
    path.write_bytes(path.read_bytes() + b"trailing-garbage")

    response = app.test_client().get(EXPORT)
    assert response.status_code == 409
    body = response.get_data(as_text=True)
    assert digest in body
    assert "大小" in body
    assert not response.mimetype.startswith("application/x-tar")


def test_bundle_inconsistent_bookkeeping_is_refused(app, tmp_path):
    """State and distribution index disagreeing must not yield a mixed file."""

    publish(app, tmp_path, "7.0.0")
    store = app.extensions["store"]
    with store.lock():
        state = store.read_state()
        state["current"]["version"] = "9.9.9"  # bookkeeping lies
        store.write_state(state)
    response = app.test_client().get(EXPORT)
    assert response.status_code == 409
    assert "版本" in response.get_data(as_text=True)


def test_bundle_without_publish_is_404(app):
    response = app.test_client().get(EXPORT)
    assert response.status_code == 404


def test_build_top_index_names_tag_and_version():
    snapshot = ReleaseSnapshot(
        tag="stable",
        version="10.0.0",
        index_digest="sha256:" + "a" * 64,
        index_size=42,
        index_bytes=b"{}",
        index_document={},
    )
    document = build_top_index(snapshot)
    (descriptor,) = document["manifests"]
    assert descriptor["annotations"][TAG_ANNOTATION] == "stable"
    assert descriptor["annotations"][VERSION_ANNOTATION] == "10.0.0"
    assert descriptor["digest"] == snapshot.index_digest
    assert descriptor["size"] == 42


def test_snapshot_current_reads_one_release(app, tmp_path):
    publish(app, tmp_path, "8.0.0")
    store = app.extensions["store"]
    snapshot = snapshot_current(store)
    current = store.read_state()["current"]
    assert snapshot is not None
    assert snapshot.version == current["version"]
    assert snapshot.index_digest == current["indexDigest"]
    assert snapshot.index_size == len(snapshot.index_bytes)


def test_snapshot_current_none_before_publish(app):
    assert snapshot_current(app.extensions["store"]) is None
