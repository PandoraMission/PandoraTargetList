# Standard library
import os
import subprocess
import sys
from pathlib import Path


def test_default_instrument_settings_without_optional_pandora_packages():
    script = """
import builtins

blocked = {
    "pandorasim",
    "pandorasat",
    "pandorapsf",
    "pandoraref",
    "exoscraper",
    "batman",
}
original_import = builtins.__import__


def import_without_optional_packages(name, *args, **kwargs):
    if name.split(".", 1)[0] in blocked:
        raise ModuleNotFoundError(f"{name} is unavailable")
    return original_import(name, *args, **kwargs)


builtins.__import__ = import_without_optional_packages

from pandoratargetlist import Target

target = Target.__new__(Target)
target.info = {}
target.get_instrument_settings()
assert target.info["VDA Setting"] == "coadd_50"
assert target.info["NIRDA Setting"] == "fowler_4"
"""
    project_root = Path(__file__).parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root / "src")

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        cwd=project_root,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr
