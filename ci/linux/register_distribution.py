#!/usr/bin/env python3
"""Make pip treat a package that did not come from pip as installed.

Used only by the Alpine spike.

    register_distribution.py onnxruntime
        Writes metadata for an importable module that has none.
    register_distribution.py sqlite-vec --library vec0.so --version 0.1.9
        Installs a self-built sqlite-vec library as the `sqlite_vec` package.
"""

import argparse
import importlib
import importlib.metadata
import shutil
import sysconfig
from pathlib import Path

SQLITE_VEC_MODULE = '''"""Minimal stand-in for the sqlite_vec package around a self-built library."""

from os import path
from struct import pack

__version__ = "{version}"


def loadable_path():
    return path.join(path.dirname(__file__), "vec0")


def load(conn):
    conn.load_extension(loadable_path())


def serialize_float32(vector):
    return pack("%sf" % len(vector), *vector)
'''


def write_metadata(site: Path, name: str, version: str) -> None:
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (info / "INSTALLER").write_text("motifai-linux-spike\n")
    (info / "RECORD").write_text("")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["onnxruntime", "sqlite-vec"])
    parser.add_argument("--library")
    parser.add_argument("--version")
    args = parser.parse_args()
    site = Path(sysconfig.get_paths()["purelib"])

    if args.name == "sqlite-vec":
        if not (args.library and args.version):
            parser.error("sqlite-vec needs --library and --version")
        package = site / "sqlite_vec"
        package.mkdir(parents=True, exist_ok=True)
        # SQLite adds the platform suffix itself when loading "vec0".
        shutil.copy(args.library, package / ("vec0" + Path(args.library).suffix))
        (package / "__init__.py").write_text(SQLITE_VEC_MODULE.format(version=args.version))
        write_metadata(site, "sqlite-vec", args.version)
        return

    module = importlib.import_module("onnxruntime")
    try:
        found = importlib.metadata.version("onnxruntime")
        print(f"onnxruntime {found} already has metadata")
    except importlib.metadata.PackageNotFoundError:
        write_metadata(site, "onnxruntime", module.__version__)
        print(f"registered onnxruntime {module.__version__}")


if __name__ == "__main__":
    main()
