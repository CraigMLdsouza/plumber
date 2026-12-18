"""Download, cache, and launch the matching Plumber Core executable.

The Rust executable is downloaded on first use, not during pip install.
Pip's supported build/install model does not provide a dependable post-install
hook, and installing a package should not unexpectedly execute a network
installer. The first CLI/API operation that needs Core performs the download.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Sequence

from ._version import CORE_VERSION

GITHUB_REPOSITORY = "CraigMLdsouza/plumber"
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_MANIFEST_BYTES = 128 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 60


class CoreBinaryError(RuntimeError):
    """Raised when Plumber Core cannot be found, downloaded, or verified."""


def _detect_linux_libc(root: Path | None = None) -> str:
    """Detect musl/glibc conservatively when platform.libc_ver is inconclusive."""
    detected = platform.libc_ver()[0].lower()
    if detected:
        return detected

    root = root or Path("/")
    if (root / "etc" / "alpine-release").is_file():
        return "musl"
    for directory in (root / "lib", root / "usr" / "lib"):
        if directory.exists() and any(directory.glob("ld-musl-*.so.1")):
            return "musl"

    glibc_markers = (
        "lib/x86_64-linux-gnu/libc.so.6",
        "usr/lib/x86_64-linux-gnu/libc.so.6",
        "lib/aarch64-linux-gnu/libc.so.6",
        "usr/lib/aarch64-linux-gnu/libc.so.6",
        "lib64/libc.so.6",
        "usr/lib64/libc.so.6",
    )
    if any((root / marker).exists() for marker in glibc_markers):
        return "glibc"
    return "unknown"


def get_platform_target(
    system: str | None = None,
    machine: str | None = None,
    libc: str | None = None,
) -> str:
    """Map the current or supplied platform to a published Rust target."""
    system_name = (system or platform.system()).lower()
    machine_name = (machine or platform.machine()).lower()
    machine_name = {"amd64": "x86_64", "x64": "x86_64"}.get(
        machine_name, machine_name
    )

    if system_name == "linux":
        libc_name = (libc or _detect_linux_libc()).lower()
        if "musl" in libc_name:
            raise CoreBinaryError(
                "This Plumber release does not include a musl Linux binary. "
                "Use a glibc-based distribution or build plumber-core from source."
            )
        if libc_name not in ("glibc", "gnu", "libc"):
            raise CoreBinaryError(
                f"Unsupported or undetected Linux C library '{libc_name}'. "
                "Plumber will not guess between glibc and musl. "
                "Use a supported glibc distribution or build plumber-core from source."
            )
        if machine_name in ("x86_64", "aarch64"):
            return f"{machine_name}-unknown-linux-gnu"

    elif system_name == "darwin":
        if machine_name == "arm64":
            raise CoreBinaryError(
                "Plumber Core does not currently publish a prebuilt macOS Apple Silicon "
                "binary. Build plumber-core from source or set VAIIBU_PLUMBER_CORE_PATH."
            )
        if machine_name == "x86_64":
            return "x86_64-apple-darwin"

    elif system_name == "windows":
        if machine_name == "x86_64":
            return "x86_64-pc-windows-msvc"

    raise CoreBinaryError(
        f"Unsupported Plumber Core platform: {system or platform.system()} / "
        f"{machine or platform.machine()}. "
        "Supported targets: Linux x86_64/aarch64 (glibc), macOS x86_64, "
        "and Windows x86_64. Set VAIIBU_PLUMBER_CORE_PATH to use your own build."
    )


def _asset_name(target: str) -> str:
    extension = ".zip" if target.endswith("-windows-msvc") else ".tar.gz"
    return f"plumber-core-{target}{extension}"


def _release_asset_url(filename: str) -> str:
    return (
        f"https://github.com/{GITHUB_REPOSITORY}/releases/download/"
        f"v{CORE_VERSION}/{filename}"
    )


def _cache_directory(target: str) -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "vaiibu" / "plumber" / CORE_VERSION / target


def _parse_checksum_manifest(content: str) -> dict[str, str]:
    """Parse sha256sum-style entries, rejecting malformed or duplicate names."""
    checksums: dict[str, str] = {}
    for line_number, line in enumerate(content.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?([^/\\]+)", line)
        if not match:
            raise CoreBinaryError(
                f"Invalid SHA256SUMS entry on line {line_number}."
            )
        digest, filename = match.groups()
        if filename in checksums:
            raise CoreBinaryError(
                f"Duplicate checksum entry for '{filename}'."
            )
        checksums[filename] = digest.lower()
    if not checksums:
        raise CoreBinaryError("The Core release checksum manifest is empty.")
    return checksums


def _download_file(url: str, destination: Path, max_bytes: int) -> str:
    """Stream a fixed HTTPS release asset to disk and return its SHA-256."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": f"vaiibu-plumber/{CORE_VERSION}"},
    )
    digest = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(
            request, timeout=DOWNLOAD_TIMEOUT_SECONDS
        ) as response, destination.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise CoreBinaryError(
                        f"Release asset exceeded the {max_bytes:,}-byte download limit."
                    )
                digest.update(chunk)
                output.write(chunk)
    except CoreBinaryError:
        destination.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        destination.unlink(missing_ok=True)
        raise CoreBinaryError(
            f"Unable to download Plumber Core release asset from {url}: {exc}"
        ) from exc

    if total == 0:
        destination.unlink(missing_ok=True)
        raise CoreBinaryError(f"Downloaded an empty release asset from {url}.")
    return digest.hexdigest()


def _extract_executable(archive_path: Path, target: str, destination: Path) -> None:
    """Extract only the expected regular-file member; never extract arbitrary paths."""
    is_windows = target.endswith("-windows-msvc")
    expected_name = "plumber-core.exe" if is_windows else "plumber-core"

    try:
        if is_windows:
            with zipfile.ZipFile(archive_path) as archive:
                try:
                    member = archive.getinfo(expected_name)
                except KeyError as exc:
                    raise CoreBinaryError(
                        f"Windows Core archive does not contain {expected_name}."
                    ) from exc
                if member.is_dir() or member.file_size > MAX_ARCHIVE_BYTES:
                    raise CoreBinaryError("Invalid Windows Core executable entry.")
                with archive.open(member) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
        else:
            with tarfile.open(archive_path, mode="r:gz") as archive:
                try:
                    member = archive.getmember(expected_name)
                except KeyError as exc:
                    raise CoreBinaryError(
                        f"Core archive does not contain {expected_name}."
                    ) from exc
                if not member.isfile() or member.size > MAX_ARCHIVE_BYTES:
                    raise CoreBinaryError("Invalid Core executable archive entry.")
                source = archive.extractfile(member)
                if source is None:
                    raise CoreBinaryError("Unable to read Core executable from archive.")
                with source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
    except (tarfile.TarError, zipfile.BadZipFile, OSError) as exc:
        raise CoreBinaryError(f"Unable to unpack Plumber Core archive: {exc}") from exc

    if not destination.is_file() or destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        raise CoreBinaryError("The extracted Plumber Core executable is empty.")
    if not is_windows:
        destination.chmod(0o755)


def _verify_binary_version(binary: Path) -> None:
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CoreBinaryError(
            f"Downloaded Core binary could not be executed: {exc}"
        ) from exc
    reported = (result.stdout or "") + (result.stderr or "")
    if result.returncode != 0 or not re.search(
        rf"\b{re.escape(CORE_VERSION)}\b", reported
    ):
        raise CoreBinaryError(
            f"Core binary version check failed. Expected {CORE_VERSION}; "
            f"binary reported {reported.strip()!r}."
        )


def _download_and_install(target: str, cache_dir: Path) -> Path:
    asset = _asset_name(target)
    manifest_url = _release_asset_url("SHA256SUMS")
    asset_url = _release_asset_url(asset)
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        cache_dir.chmod(0o700)
    except OSError:
        pass

    executable_name = "plumber-core.exe" if target.endswith("-windows-msvc") else "plumber-core"
    installed = cache_dir / executable_name

    with tempfile.TemporaryDirectory(prefix=".core-download-", dir=cache_dir) as temp_name:
        temp_dir = Path(temp_name)
        manifest_path = temp_dir / "SHA256SUMS"
        _download_file(manifest_url, manifest_path, MAX_MANIFEST_BYTES)
        checksums = _parse_checksum_manifest(
            manifest_path.read_text(encoding="utf-8")
        )
        expected = checksums.get(asset)
        if expected is None:
            raise CoreBinaryError(
                f"SHA256SUMS for Plumber Core {CORE_VERSION} has no entry for {asset}."
            )

        archive_path = temp_dir / asset
        actual = _download_file(asset_url, archive_path, MAX_ARCHIVE_BYTES)
        if actual != expected:
            raise CoreBinaryError(
                f"SHA-256 verification failed for {asset}. "
                f"Expected {expected}, received {actual}."
            )

        extracted = temp_dir / executable_name
        _extract_executable(archive_path, target, extracted)
        _verify_binary_version(extracted)
        if not target.endswith("-windows-msvc"):
            extracted.chmod(0o755)
        os.replace(extracted, installed)

    return installed


def get_core_binary(*, auto_download: bool = True) -> Path:
    """Return the matching Core binary, downloading and verifying it when needed.

    Set VAIIBU_PLUMBER_CORE_PATH (or PLUMBER_CORE_PATH) to use an externally
    managed executable instead of the managed per-user download cache.
    """
    override = os.environ.get("VAIIBU_PLUMBER_CORE_PATH") or os.environ.get(
        "PLUMBER_CORE_PATH"
    )
    if override:
        binary = Path(override).expanduser()
        if not binary.is_file():
            raise CoreBinaryError(
                f"Configured VAIIBU_PLUMBER_CORE_PATH is not a file: {binary}"
            )
        return binary.resolve()

    target = get_platform_target()
    cache_dir = _cache_directory(target)
    executable_name = "plumber-core.exe" if target.endswith("-windows-msvc") else "plumber-core"
    cached = cache_dir / executable_name

    if cached.is_file():
        try:
            _verify_binary_version(cached)
            return cached
        except CoreBinaryError:
            cached.unlink(missing_ok=True)

    if not auto_download:
        raise CoreBinaryError(
            f"Plumber Core {CORE_VERSION} is not installed. Run 'plumber install-core' "
            "or allow the first Core command to download it."
        )

    return _download_and_install(target, cache_dir)


def ensure_core_binary() -> Path:
    """Download Core if needed and return its verified executable path."""
    return get_core_binary(auto_download=True)


def _with_default_config(arguments: Sequence[str]) -> list[str]:
    args = [str(arg) for arg in arguments]
    has_config = any(
        arg == "--config" or arg.startswith("--config=")
        for arg in args
    )
    if not has_config:
        default_config = Path(__file__).parent / "configs" / "default.yaml"
        args = ["--config", str(default_config), *args]
    return args


def run_core(arguments: Sequence[str] = (), **kwargs) -> subprocess.CompletedProcess:
    """Run Plumber Core, automatically downloading the matching executable.

    Keyword arguments are passed to subprocess.run (for example check=True,
    capture_output=True, or timeout=30).
    """
    binary = get_core_binary()
    return subprocess.run(
        [str(binary), *_with_default_config(arguments)],
        **kwargs,
    )


def start_core(arguments: Sequence[str] = (), **kwargs) -> subprocess.Popen:
    """Start Plumber Core as a child process and return its Popen handle."""
    binary = get_core_binary()
    return subprocess.Popen(
        [str(binary), *_with_default_config(arguments)],
        **kwargs,
    )


__all__ = [
    "CORE_VERSION",
    "CoreBinaryError",
    "get_platform_target",
    "get_core_binary",
    "ensure_core_binary",
    "run_core",
    "start_core",
]
