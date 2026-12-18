"""Tests for Plumber Core platform resolution and binary bootstrapping."""
from __future__ import annotations

import io
import tarfile

import pytest

from vaiibu.plumber._version import CORE_VERSION
from vaiibu.plumber.core import (
    CoreBinaryError,
    _asset_name,
    _detect_linux_libc,
    _parse_checksum_manifest,
    _with_default_config,
    get_core_binary,
    get_platform_target,
)


@pytest.mark.parametrize(
    ("system", "machine", "libc", "expected"),
    [
        ("Linux", "x86_64", "glibc", "x86_64-unknown-linux-gnu"),
        ("Linux", "AMD64", "glibc", "x86_64-unknown-linux-gnu"),
        ("Linux", "aarch64", "glibc", "aarch64-unknown-linux-gnu"),
        ("Darwin", "x86_64", None, "x86_64-apple-darwin"),
        ("Windows", "AMD64", None, "x86_64-pc-windows-msvc"),
    ],
)
def test_platform_target_mapping(system, machine, libc, expected):
    assert get_platform_target(system, machine, libc) == expected


def test_apple_silicon_is_rejected_without_a_prebuilt_binary():
    with pytest.raises(CoreBinaryError, match="macOS Apple Silicon"):
        get_platform_target("Darwin", "arm64")


def test_musl_linux_is_rejected_with_actionable_message():
    with pytest.raises(CoreBinaryError, match="musl"):
        get_platform_target("Linux", "x86_64", "musl")


def test_unknown_platform_is_rejected():
    with pytest.raises(CoreBinaryError, match="Unsupported"):
        get_platform_target("Plan9", "sparc")


def test_unknown_linux_libc_is_not_assumed_to_be_glibc():
    with pytest.raises(CoreBinaryError, match="will not guess"):
        get_platform_target("Linux", "x86_64", "unknown")


def test_linux_libc_detection_falls_back_to_system_markers(tmp_path, monkeypatch):
    monkeypatch.setattr("vaiibu.plumber.core.platform.libc_ver", lambda: ("", ""))
    alpine = tmp_path / "alpine"
    (alpine / "etc").mkdir(parents=True)
    (alpine / "etc" / "alpine-release").write_text("3.21", encoding="utf-8")
    assert _detect_linux_libc(alpine) == "musl"

    glibc = tmp_path / "glibc"
    marker = glibc / "lib" / "x86_64-linux-gnu" / "libc.so.6"
    marker.parent.mkdir(parents=True)
    marker.write_text("", encoding="utf-8")
    assert _detect_linux_libc(glibc) == "glibc"

    unknown = tmp_path / "unknown"
    unknown.mkdir()
    assert _detect_linux_libc(unknown) == "unknown"


def test_release_asset_names_are_platform_specific():
    assert _asset_name("x86_64-unknown-linux-gnu").endswith(".tar.gz")
    assert _asset_name("x86_64-pc-windows-msvc").endswith(".zip")


def test_checksum_manifest_parses_sha256sum_format():
    digest = "a" * 64
    parsed = _parse_checksum_manifest(f"{digest}  plumber-core-x86_64.tar.gz\n")
    assert parsed["plumber-core-x86_64.tar.gz"] == digest


@pytest.mark.parametrize(
    "manifest",
    [
        "not a checksum entry",
        "b" * 64 + "  ../plumber-core.tar.gz",
        "c" * 64 + "  binary.tar.gz\n" + "d" * 64 + "  binary.tar.gz",
    ],
)
def test_checksum_manifest_rejects_invalid_or_ambiguous_entries(manifest):
    with pytest.raises(CoreBinaryError):
        _parse_checksum_manifest(manifest)


def test_override_binary_path_is_respected(tmp_path, monkeypatch):
    custom = tmp_path / "plumber-core"
    custom.write_text("external executable", encoding="utf-8")
    monkeypatch.setenv("VAIIBU_PLUMBER_CORE_PATH", str(custom))
    assert get_core_binary() == custom.resolve()


def test_missing_override_path_fails_clearly(monkeypatch):
    monkeypatch.setenv("VAIIBU_PLUMBER_CORE_PATH", "/path/that/does/not/exist")
    with pytest.raises(CoreBinaryError, match="not a file"):
        get_core_binary()


def test_default_config_is_added_only_when_not_supplied():
    args = _with_default_config(["--listen", "127.0.0.1:8081"])
    assert args[0] == "--config"
    assert args[1].endswith("vaiibu/plumber/configs/default.yaml")
    custom = _with_default_config(["--config", "custom.yaml"])
    assert custom == ["--config", "custom.yaml"]


def test_package_core_version_is_explicit():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    python_version = re.search(
        r'(?m)^version = "([^"]+)"',
        (root / "pyproject.toml").read_text(encoding="utf-8"),
    ).group(1)
    rust_version = re.search(
        r'(?m)^version = "([^"]+)"',
        (root / "plumber-rust" / "Cargo.toml").read_text(encoding="utf-8"),
    ).group(1)
    assert CORE_VERSION == python_version == rust_version


def test_rust_tar_extraction_never_extracts_unrelated_files(tmp_path):
    from vaiibu.plumber.core import _extract_executable

    archive_path = tmp_path / "bad.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        data = b"not the executable"
        info = tarfile.TarInfo("../outside")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    destination = tmp_path / "plumber-core"
    with pytest.raises(CoreBinaryError):
        _extract_executable(archive_path, "x86_64-unknown-linux-gnu", destination)
    assert not destination.exists()



def test_core_cli_forwards_flags_without_separator(monkeypatch):
    from vaiibu.plumber import cli

    captured = {}

    class Result:
        returncode = 0

    def fake_run_core(arguments):
        captured["arguments"] = list(arguments)
        return Result()

    monkeypatch.setattr(cli, "run_core", fake_run_core)
    assert cli.main(["core", "--listen", "127.0.0.1:8090", "--upstream", "http://localhost:9001"]) == 0
    assert captured["arguments"] == [
        "--listen", "127.0.0.1:8090", "--upstream", "http://localhost:9001"
    ]


def test_core_cli_accepts_explicit_separator(monkeypatch):
    from vaiibu.plumber import cli

    class Result:
        returncode = 0

    captured = {}

    def fake_run_core(arguments):
        captured["arguments"] = list(arguments)
        return Result()

    monkeypatch.setattr(cli, "run_core", fake_run_core)
    assert cli.main(["core", "--", "--listen", "127.0.0.1:8091"]) == 0
    assert captured["arguments"] == ["--listen", "127.0.0.1:8091"]



def _make_core_tarball(executable_bytes: bytes) -> bytes:
    import io
    import tarfile

    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        info = tarfile.TarInfo("plumber-core")
        info.size = len(executable_bytes)
        info.mode = 0o755
        archive.addfile(info, io.BytesIO(executable_bytes))
    return output.getvalue()


def test_first_use_download_verifies_and_installs_core(tmp_path, monkeypatch):
    import hashlib
    from vaiibu.plumber import core

    target = "x86_64-unknown-linux-gnu"
    asset = _asset_name(target)
    executable_bytes = b"test plumber core binary"
    archive_bytes = _make_core_tarball(executable_bytes)
    archive_digest = hashlib.sha256(archive_bytes).hexdigest()

    def fake_download(url, destination, max_bytes):
        if url.endswith("SHA256SUMS"):
            manifest = f"{archive_digest}  {asset}\n"
            destination.write_text(manifest, encoding="utf-8")
            return hashlib.sha256(manifest.encode()).hexdigest()
        destination.write_bytes(archive_bytes)
        return archive_digest

    monkeypatch.setattr(core, "_download_file", fake_download)
    monkeypatch.setattr(core, "_verify_binary_version", lambda path: None)

    cache = tmp_path / "managed-cache"
    installed = core._download_and_install(target, cache)

    assert installed == cache / "plumber-core"
    assert installed.read_bytes() == executable_bytes
    assert installed.stat().st_mode & 0o111


def test_first_use_download_rejects_checksum_mismatch(tmp_path, monkeypatch):
    import hashlib
    from vaiibu.plumber import core

    target = "x86_64-unknown-linux-gnu"
    asset = _asset_name(target)
    archive_bytes = _make_core_tarball(b"untrusted core binary")

    def fake_download(url, destination, max_bytes):
        if url.endswith("SHA256SUMS"):
            manifest = f"{'0' * 64}  {asset}\n"
            destination.write_text(manifest, encoding="utf-8")
            return hashlib.sha256(manifest.encode()).hexdigest()
        destination.write_bytes(archive_bytes)
        return hashlib.sha256(archive_bytes).hexdigest()

    monkeypatch.setattr(core, "_download_file", fake_download)

    cache = tmp_path / "managed-cache"
    with pytest.raises(CoreBinaryError, match="SHA-256 verification failed"):
        core._download_and_install(target, cache)
    assert not (cache / "plumber-core").exists()
