"""
Invoke the external ``louper`` executable to create a .cloupe file.

Corresponds to loupeR R/cmd.R.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess

from loupepy.err import SUCCESS, err
from loupepy.install import find_executable
from loupepy.util import log_msg


def louper_create_cloupe(
    h5path: str,
    output_dir: str | None = None,
    output_name: str | None = None,
    executable_path: str | None = None,
    force: bool = False,
) -> dict:
    """Create a Loupe file by invoking the external louper executable.

    对应原R包函数: louper_create_cloupe <- function(h5path, output_dir = NULL,
                                                     output_name = NULL,
                                                     executable_path = NULL,
                                                     force = FALSE)

    Args:
        h5path: Path to the HDF5 interchange file (.h5).
        output_dir: Optional directory where the .cloupe file will be written.
        output_name: Optional base name (without extension) of the output file.
                     Defaults to ``"converted"``.
        executable_path: Optional path to the louper executable.  If None,
                         uses :func:`find_executable` to locate it.
        force: If True, overwrite an existing .cloupe file.

    Returns:
        dict with ``success`` (bool) and ``msg`` (str or None).
    """
    # --- Resolve output path ---
    if output_name is None:
        output_name = "converted"

    if output_dir is None:
        loupe_path = f"{output_name}.cloupe"
    else:
        loupe_path = os.path.join(output_dir, f"{output_name}.cloupe")

    h5path = os.path.normpath(os.path.expanduser(os.path.abspath(h5path)))
    loupe_path = os.path.normpath(os.path.expanduser(os.path.abspath(loupe_path)))

    # --- Build CLI args (对应原R: c("create", input_flag, output_flag)) ---
    args = ["create", f"--input={h5path}", f"--output={loupe_path}"]

    # --- Check for existing file ---
    if os.path.exists(loupe_path) and not force:
        return err("Loupe file already exists. Set `force = True` to overwrite")

    if force:
        args.append("--force")

    # --- Locate executable ---
    if executable_path is None:
        executable_path = find_executable()
        if executable_path is None:
            return err(
                "Could not find a valid louper executable. "
                "Please run `loupepy.setup()`."
            )

    executable_path = os.path.normpath(os.path.expanduser(os.path.abspath(executable_path)))

    if not os.path.isfile(executable_path):
        return err(f"cannot find Louper executable at path: '{executable_path}'")

    # --- Log and run ---
    cmd_msg = f'running command: "{executable_path} {shlex.join(args)}"'
    log_msg(cmd_msg)

    try:
        result = subprocess.run(
            [executable_path] + args,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return err(f"Louper executable not found: {executable_path}")
    except PermissionError:
        return err(f"Louper executable is not executable: {executable_path}")

    if result.returncode == 0:
        # Print any stdout for diagnostics (matching mock louper behaviour)
        if result.stdout:
            log_msg(result.stdout.strip())
        return SUCCESS
    else:
        stderr_msg = result.stderr.strip() if result.stderr else ""
        return err(
            f"Louper executable failed: status code {result.returncode}"
            + (f"\n{stderr_msg}" if stderr_msg else "")
        )
