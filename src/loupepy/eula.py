"""
End-User License Agreement management.

Corresponds to loupeR R/eula.R.

The louper executable is subject to the 10x End User Software License
(https://10xgen.com/EULA).  This module handles interactive EULA
acceptance and persistent agreement tracking via a lock file.

Set the environment variable ``AUTO_ACCEPT_EULA=true`` to skip the
interactive prompt (e.g. in CI / headless environments).
"""

from __future__ import annotations

import os

from loupepy.util import get_user_data_dir

# 对应原R常量: AUTO_ACCEPT_ENV_VAR
AUTO_ACCEPT_ENV_VAR = "AUTO_ACCEPT_EULA"


# ---------------------------------------------------------------------------
# Core EULA functions (对应原R: eula, eula_create, eula_reset, eula_have_agreed)
# ---------------------------------------------------------------------------


def eula() -> bool:
    """Present the EULA and record agreement.

    对应原R包函数: eula <- function()

    If ``AUTO_ACCEPT_EULA`` is set to a truthy value (``true``,
    ``t``, ``yes``, ``y``, ``1``), the EULA is automatically accepted
    without prompting.  Otherwise the user is asked interactively.

    Returns:
        ``True`` if the EULA was accepted, ``False`` if the user declined.
    """
    if eula_have_agreed():
        return True

    prompt_begin = (
        "The LoupeR executable is subject to the 10x End User Software License,"
        " available at:\nhttps://10xgen.com/EULA \n\n"
    )

    if auto_accepted_eula():
        print(
            prompt_begin
            + f"You have automatically accepted the EULA by setting the `"
            f"{AUTO_ACCEPT_ENV_VAR}` environment variable"
        )
        eula_create()
        return True

    # Interactive prompt
    resp = ""
    while resp not in ("y", "yes", "n", "no"):
        prompt = (
            prompt_begin
            + "Do you accept the End-User License Agreement\n(y/yes or n/no): "
        )
        try:
            resp = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False

    if resp in ("n", "no"):
        return False

    eula_create()
    return True


def eula_create() -> None:
    """Create the EULA agreement lock file.

    对应原R包函数: eula_create <- function()
    """
    os.makedirs(eula_data_dir(), exist_ok=True)
    # Create empty lock file (touch)
    lock_path = eula_lock_file()
    with open(lock_path, "a"):
        pass


def eula_reset() -> None:
    """Reset EULA agreement by removing the lock file.

    对应原R包函数: eula_reset <- function()
    """
    if eula_have_agreed():
        os.remove(eula_lock_file())


# ---------------------------------------------------------------------------
# State queries
# ---------------------------------------------------------------------------


def eula_have_agreed() -> bool:
    """Check whether the user has already agreed to the EULA.

    对应原R包函数: eula_have_agreed <- function()

    Returns:
        ``True`` if the lock file exists.
    """
    return os.path.exists(eula_lock_file())


def eula_data_dir() -> str:
    """Return the directory that holds the EULA agreement lock file.

    对应原R包函数: eula_data_dir <- function()
    """
    return get_user_data_dir()


def eula_lock_file() -> str:
    """Return the path to the EULA agreement lock file.

    对应原R包函数: eula_lock_file <- function()
    """
    return os.path.join(eula_data_dir(), "eula_agreement")


def auto_accepted_eula() -> bool:
    """Check whether the EULA has been auto-accepted via environment variable.

    对应原R包函数: auto_accepted_eula <- function()

    Returns:
        ``True`` if ``AUTO_ACCEPT_EULA`` is set to a truthy value.
    """
    value = os.environ.get(AUTO_ACCEPT_ENV_VAR, "false").strip().lower()
    return value in ("t", "true", "y", "yes", "1")
