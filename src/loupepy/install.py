"""
Setup, download, and verification of the platform-specific ``louper``
executable.

Corresponds to loupeR R/setup.R.

The louper binary is a closed-source executable from 10x Genomics that
converts HDF5 interchange files into ``.cloupe`` files.  It is
downloaded from GitHub Releases and cached in the user data directory.

Requires a GitHub token (``GITHUB_PAT`` or ``GITHUB_TOKEN``) for
authenticated downloads from private/restricted releases.
"""

from __future__ import annotations

import hashlib
import os
import stat

from loupepy.err import SUCCESS, err
from loupepy.eula import eula as _run_eula
from loupepy.util import get_system_os, get_user_data_dir, log_msg

# Set to "true" to skip EULA+executable checks (for CI / development).
# 对应环境变量: LOUPEPY_SKIP_SETUP
_SKIP_SETUP_ENV_VAR = "LOUPEPY_SKIP_SETUP"


# ---------------------------------------------------------------------------
# Artifact definitions (对应原R: artifacts list)
# ---------------------------------------------------------------------------

# TODO: Update these URLs and MD5 checksums when new versions are released.
_ARTIFACTS = {
    "linux": {
        "url": "https://github.com/10XGenomics/loupeR/releases/download/v1.1.5/louper-linux-x64",
        "md5": "65e10560f91fec85a762df2e8b529fa8",
    },
    "mac": {
        "url": "https://github.com/10XGenomics/loupeR/releases/download/v1.1.5/louper-macos-x64",
        "md5": "b54b72c20a5eadd087ad44550e8c66f9",
    },
    "windows": {
        "url": "https://github.com/10XGenomics/loupeR/releases/download/v1.1.5/louper-windows-x64.exe",
        "md5": "58b6b9fe3dadc3610580d95d07119fb3",
    },
}


# ---------------------------------------------------------------------------
# Public entry point (对应原R: setup)
# ---------------------------------------------------------------------------


def setup(executable_path: str | None = None) -> None:
    """Install the louper executable and present the EULA.

    对应原R包函数: setup <- function(executable_path = NULL)

    If no *executable_path* is given and the louper binary is not
    already installed, it will be downloaded from GitHub Releases.
    After installation (or if the binary already exists), the EULA
    prompt is shown.

    Args:
        executable_path: Optional explicit path to a louper binary.
                         If None, the default installed location is used.
    """
    if executable_path is None:
        executable_path = find_executable()
        if executable_path is None:
            print("\nInstalling Executable\n\n")
            install_executable()

    if not eula_have_agreed():
        print("\nEULA\n\n")
        _run_eula()


def needs_setup(executable_path: str | None = None) -> dict:
    """Check whether setup (executable + EULA) is needed.

    对应原R包函数: needs_setup <- function(executable_path = NULL)

    Set the environment variable ``LOUPEPY_SKIP_SETUP=true`` to bypass
    all checks (useful for CI or development without the real louper binary).

    Args:
        executable_path: Optional explicit path to check.

    Returns:
        dict with ``success`` (bool) and ``msg`` (str or None).
        ``success=True`` means the environment is ready.
    """
    from loupepy.eula import eula_have_agreed as _eula_agreed

    # Allow bypass via environment variable
    if _skip_setup_enabled():
        return SUCCESS

    needs_eula = not _eula_agreed()
    needs_executable = executable_path is None and find_executable() is None

    if needs_eula and needs_executable:
        return err(
            "Please call `loupepy.setup()` to install the Louper executable "
            "and to agree to the EULA before continuing"
        )
    if needs_eula:
        return err(
            "Please call `loupepy.setup()` to agree to the EULA before continuing"
        )
    if needs_executable:
        return err(
            "Please call `loupepy.setup()` to install the Louper executable"
        )

    return SUCCESS


# ---------------------------------------------------------------------------
# Download & install (对应原R: install_executable)
# ---------------------------------------------------------------------------


def install_executable(force: bool = False) -> bool:
    """Download and install the louper executable for the current platform.

    对应原R包函数: install_executable <- function(force = FALSE)

    Downloads from GitHub Releases, verifies the MD5 checksum, copies
    to the user data directory, and makes the file executable.

    Args:
        force: If True, re-download even if the executable already exists.

    Returns:
        ``True`` on success, ``False`` on failure.
    """
    log_msg("Downloading executable")

    artifact = get_artifact()
    destfile = os.path.join(
        get_user_data_dir(),
        f"louper_download_{os.getpid()}",
    )

    # --- Resolve GitHub token (对应原R: GITHUB_PAT / GITHUB_TOKEN) ---
    headers = {}
    for envname in ("GITHUB_PAT", "GITHUB_TOKEN"):
        token = os.environ.get(envname, "")
        if token:
            headers["Authorization"] = f"token {token}"
            headers["Accept"] = "application/octet-stream"
            break

    # --- Download ---
    try:
        import requests

        resp = requests.get(artifact["url"], headers=headers, allow_redirects=True)
        if resp.status_code != 200:
            log_msg(f"Download failed: HTTP {resp.status_code}")
            return False
        with open(destfile, "wb") as f:
            f.write(resp.content)
    except ImportError:
        # Fallback to urllib
        import urllib.request

        req = urllib.request.Request(artifact["url"], headers=headers)
        try:
            with urllib.request.urlopen(req) as resp:
                with open(destfile, "wb") as f:
                    f.write(resp.read())
        except Exception as exc:
            log_msg(f"Download failed: {exc}")
            return False
    except Exception as exc:
        log_msg(f"Download failed: {exc}")
        return False

    # --- Install to user data directory ---
    executable_path = default_executable_path()

    os.makedirs(os.path.dirname(executable_path), exist_ok=True)

    # Copy
    import shutil

    shutil.copyfile(destfile, executable_path)

    # Clean up temp download
    try:
        os.remove(destfile)
    except OSError:
        pass

    # --- chmod +x (对应原R: Sys.chmod(executable_path, mode = "0755")) ---
    try:
        st = os.stat(executable_path)
        os.chmod(executable_path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError as exc:
        log_msg(f"Failed to update executable file permissions: {exc}")
        return False

    # --- Verify ---
    v = verify_executable(executable_path)
    if not v["success"]:
        log_msg("Verification of executable failed:", v["msg"])
        return False

    return True


# ---------------------------------------------------------------------------
# Find / verify executable (对应原R: find_executable, verify_executable)
# ---------------------------------------------------------------------------


def find_executable() -> str | None:
    """Locate the first valid louper executable on the system.

    对应原R包函数: find_executable <- function()

    Searches the default install path first, then the bundled path
    (for when loupeR was installed from a pre-bundled tar.gz).

    Returns:
        Absolute path to the executable, or ``None`` if not found.
    """
    for p in (default_executable_path(), bundled_executable_path()):
        res = verify_executable(p)
        if res["success"]:
            return p
    return None


def verify_executable(executable_path: str) -> dict:
    """Verify that a louper executable exists and has the correct checksum.

    对应原R包函数: verify_executable <- function(executable_path)

    Args:
        executable_path: Path to the executable.

    Returns:
        dict with ``success`` (bool) and ``msg`` (str or None).
    """
    if not os.path.isfile(executable_path):
        return err("executable not found")

    artifact = get_artifact()
    digest = _md5_file(executable_path)
    if digest != artifact["md5"]:
        return err(f"executable digest does not match (expected {artifact['md5']}, got {digest})")

    return SUCCESS


# ---------------------------------------------------------------------------
# Path helpers (对应原R: default_executable_path, bundled_executable_path, executable_basename)
# ---------------------------------------------------------------------------


def default_executable_path() -> str:
    """Return the default path where the louper executable is installed.

    对应原R包函数: default_executable_path <- function()
    """
    basedir = get_user_data_dir()
    return os.path.abspath(os.path.join(basedir, executable_basename()))


def bundled_executable_path() -> str:
    """Return the path where a pre-bundled louper executable would be.

    对应原R包函数: bundled_executable_path <- function()

    This corresponds to the ``exec/`` directory inside the R package
    installation.  In the Python package this would be a ``bin/``
    directory relative to the package.
    """
    import loupepy

    pkg_dir = os.path.dirname(os.path.abspath(loupepy.__file__))
    return os.path.join(pkg_dir, "bin", executable_basename())


def executable_basename() -> str:
    """Return the platform-specific executable filename.

    对应原R包函数: executable_basename <- function()
    """
    os_name = get_system_os()
    if os_name == "windows":
        return "louper.exe"
    return "louper"


# ---------------------------------------------------------------------------
# Artifact resolution (对应原R: get_artifact)
# ---------------------------------------------------------------------------


def get_artifact() -> dict:
    """Return the download URL and expected MD5 for the current platform.

    对应原R包函数: get_artifact <- function()

    Returns:
        dict with keys ``url`` and ``md5``.
    """
    os_name = get_system_os()

    # Map "unix" to "linux" (对应原R: else → artifacts$linux)
    if os_name == "windows":
        return _ARTIFACTS["windows"]
    elif os_name == "mac":
        return _ARTIFACTS["mac"]
    else:
        return _ARTIFACTS["linux"]


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _md5_file(filepath: str) -> str:
    """Compute the MD5 hex digest of a file.

    对应原R: tools::md5sum(executable_path)
    """
    md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


def _skip_setup_enabled() -> bool:
    """Check whether LOUPEPY_SKIP_SETUP is set to a truthy value."""
    value = os.environ.get(_SKIP_SETUP_ENV_VAR, "false").strip().lower()
    return value in ("t", "true", "y", "yes", "1")
