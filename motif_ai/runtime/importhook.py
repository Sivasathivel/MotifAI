"""Loading the application through the S1 transformer (spec 9.2, FR-INF-01, FR-APP-03).

Only the launcher installs this (plain ``import motif_ai`` never touches ``sys.meta_path``,
T-APP-03), for every ``run``, ``replay`` and ``resume`` that records: the rewrite that records
``datetime.now()`` and its kind (``nondet_transform.py``, FR-RSM-04) is always on, the Tier S1
rewrite only with ``parallelism = "on"``.

* **What is transformed.** The entry script, always; and the modules it imports whose file is
  under the project root, leaving out the standard library, ``site-packages``/``dist-packages``,
  virtual environments (a folder with ``pyvenv.cfg``) and ``motif_ai`` itself.  ``include`` globs
  add files (an editable install outside the root, say); ``exclude`` globs always win.  Globs
  match the absolute path or the path relative to the root.
* **How.** A finder at the front of ``sys.meta_path`` finds the module with the normal path
  finder and, if it is application code, gives it a loader that compiles the *transformed*
  source.  That loader never reads or writes ``.pyc`` files, so a stale bytecode file cannot
  bring back untransformed code.  It keeps its own cache (key: source, path, transformer, Python
  version) in the data directory.
* **If anything fails** (the transformer, the compile, the cache) the module is loaded from its
  original source and one warning names it; the run goes on.  A module that calls ``now``,
  ``utcnow`` or ``today`` and could not be rewritten is a gap in the record: it is listed in
  ``summary()["gaps"]`` and the launcher marks the run as not exactly resumable.  An entry script that does not
  compile is run by ``runpy`` so Python's own error is shown.
"""

from __future__ import annotations

import fnmatch
import ast
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import marshal
import os
import runpy
import sys
import sysconfig
import types
from typing import Any, Dict, List, Optional, Sequence

from motif_ai.runtime import rt as _rt
from motif_ai.runtime import nondet_transform
from motif_ai.runtime.transform import RT_MODULE, TransformResult, transform_source

log = logging.getLogger("motif_ai.runtime")

TRANSFORM_VERSION = "3"                      # change when the rewrite changes: invalidates the cache


# -- which files are application code ---------------------------------------------------------
def _stdlib_dirs() -> List[str]:
    paths = sysconfig.get_paths()
    return [os.path.realpath(paths[k]) for k in ("stdlib", "platstdlib") if paths.get(k)]


class Selection:
    def __init__(self, root: str, entry: str, include: Sequence[str] = (),
                 exclude: Sequence[str] = ()) -> None:
        self.root = os.path.realpath(root)
        self.entry = os.path.realpath(entry)
        self.include, self.exclude = tuple(include), tuple(exclude)
        self._stdlib = _stdlib_dirs()
        self._package = os.path.dirname(os.path.dirname(os.path.realpath(_rt.__file__)))  # motif_ai/
        self._venv: Dict[str, bool] = {}

    def _glob(self, patterns: Sequence[str], path: str) -> bool:
        relative = os.path.relpath(path, self.root)
        return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(relative, p) for p in patterns)

    def _inside(self, path: str, folder: str) -> bool:
        return path == folder or path.startswith(folder + os.sep)

    def _in_venv(self, path: str) -> bool:
        folder = os.path.dirname(path)
        chain = []
        while folder and self._inside(folder, self.root):
            if folder in self._venv:
                found = self._venv[folder]
                break
            chain.append(folder)
            if os.path.exists(os.path.join(folder, "pyvenv.cfg")):
                found = True
                break
            parent = os.path.dirname(folder)
            if parent == folder:
                found = False
                break
            folder = parent
        else:
            found = False
        for visited in chain:
            self._venv[visited] = found
        return found

    def matches(self, filename: str) -> bool:
        path = os.path.realpath(filename)
        if path == self.entry:
            return not self._glob(self.exclude, path) if self.exclude else True
        if self._glob(self.exclude, path):
            return False
        if self._inside(path, self._package) or any(self._inside(path, d) for d in self._stdlib):
            return False
        parts = set(path.split(os.sep))
        if parts & {"site-packages", "dist-packages"}:
            return self._glob(self.include, path)       # only if listed
        if self._glob(self.include, path):
            return True
        return self._inside(path, self.root) and not self._in_venv(path)


# -- compiling with a cache -------------------------------------------------------------------
class Compiler:
    """Source to code object, transformed, with a cache and a count of what happened."""

    def __init__(self, cache_dir: Optional[str], rt_module: str = RT_MODULE, s1: bool = True,
                 nondet: bool = False) -> None:
        self.cache_dir = cache_dir
        self.rt_module = rt_module
        self.s1, self.nondet = s1, nondet
        self.on_gap: Optional[Any] = None             # called with (path, why) for a gap
        self.counts = {"transformed": 0, "unchanged": 0, "failed": 0, "cached": 0, "loop_modules": 0}
        self.failed: List[Dict[str, str]] = []
        self.modules: List[str] = []
        self._salt = "|".join((TRANSFORM_VERSION, rt_module, sys.version, str(sys.hexversion),
                               importlib.util.MAGIC_NUMBER.hex(), f"s1={s1}", f"nd={nondet}")).encode()

    def _key(self, path: str, data: bytes) -> str:
        digest = hashlib.sha256()
        digest.update(self._salt)
        digest.update(b"\0" + path.encode("utf-8", "surrogateescape") + b"\0")
        digest.update(data)
        return digest.hexdigest()

    def _read_cache(self, key: str):
        if not self.cache_dir:
            return None
        try:
            with open(os.path.join(self.cache_dir, key + ".bin"), "rb") as handle:
                tag, blob = handle.read(1), handle.read()
            return tag, marshal.loads(blob)
        except Exception:                               # noqa: BLE001 - a bad cache is a miss
            return None

    def _write_cache(self, key: str, tag: bytes, code) -> None:
        if not self.cache_dir:
            return
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            target = os.path.join(self.cache_dir, key + ".bin")
            temporary = f"{target}.{os.getpid()}.tmp"
            with open(temporary, "wb") as handle:
                handle.write(tag + marshal.dumps(code))
            os.replace(temporary, target)
        except Exception:                               # noqa: BLE001
            pass

    def code_for(self, path: str, data: bytes):
        """The code object to run for the file at ``path`` whose bytes are ``data``."""
        self.modules.append(path)
        key = self._key(path, data)
        hit = self._read_cache(key)
        if hit is not None:
            tag, code = hit
            self.counts["cached"] += 1
            self._count(tag)
            return code
        try:
            source = importlib.util.decode_source(data)
            result = transform_source(source, path, self.rt_module) if self.s1 \
                else TransformResult(path=path)
            if result.error:                            # does not parse: Python says why
                raise SyntaxError(result.error)
            for problem in result.loop_errors:           # a loop left as written, with the reason
                log.warning("%s: loop not overlapped, runs as written (%s)", path, problem)
            rewritten = 0
            if self.nondet and nondet_transform.CALLS.search(data):
                tree = result.tree if result.tree is not None else ast.parse(source, filename=path)
                result.tree = tree
                rewritten = nondet_transform.transform(tree, path)
            if result.changed or rewritten:
                code = result.compile()
                tag = b"L" if result.loops else (b"T" if result.changed else b"N")
            else:
                code, tag = compile(data, path, "exec", dont_inherit=True), b"U"
        except Exception as exc:                        # noqa: BLE001
            return self._original(path, data, exc)
        self._count(tag)
        self._write_cache(key, tag, code)
        return code

    def _count(self, tag: bytes) -> None:
        self.counts["transformed" if tag in (b"T", b"L", b"N") else "unchanged"] += 1
        if tag == b"L":
            self.counts["loop_modules"] += 1               # modules with a loop whose iterations may overlap

    def _original(self, path: str, data: bytes, exc: BaseException):
        self.counts["failed"] += 1
        if self.on_gap is not None and nondet_transform.CALLS.search(data) and self.nondet:
            self.on_gap(path, f"{type(exc).__name__}: {exc}")
        gap = bool(self.nondet and nondet_transform.CALLS.search(data))
        self.failed.append({"path": path, "reason": f"{type(exc).__name__}: {exc}", "gap": gap})
        log.warning("%s was not transformed (%s: %s); it runs as written", path,
                    type(exc).__name__, exc)
        return compile(data, path, "exec", dont_inherit=True)


class _Loader(importlib.machinery.SourceFileLoader):
    """Compiles the transformed source; never touches bytecode files."""

    compiler: Compiler

    def get_code(self, fullname: str):
        path = self.get_filename(fullname)
        return self.compiler.code_for(path, self.get_data(path))


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, selection: Selection, compiler: Compiler) -> None:
        self.selection, self.compiler = selection, compiler
        self._loader = type("_AppLoader", (_Loader,), {"compiler": compiler})

    def find_spec(self, fullname, path=None, target=None):
        top = fullname.partition(".")[0]
        if top in sys.stdlib_module_names or top in sys.builtin_module_names or top == "motif_ai":
            return None
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        except Exception:                               # noqa: BLE001
            return None
        if spec is None or not spec.origin or type(spec.loader) is not importlib.machinery.SourceFileLoader:
            return None
        if not self.selection.matches(spec.origin):
            return None
        spec.loader = self._loader(spec.loader.name, spec.loader.path)
        return spec


# -- the hook the launcher uses ---------------------------------------------------------------
class ApplicationHook:
    """Turns the transformer on for one run: ``install()`` / ``run_script()`` / ``uninstall()``."""

    def __init__(self, root: str, script: str, include: Sequence[str] = (),
                 exclude: Sequence[str] = (), cache_dir: Optional[str] = None,
                 rt_module: str = RT_MODULE, s1: bool = True, nondet: bool = False) -> None:
        self.script = script
        self.selection = Selection(root, script, include, exclude)
        self.compiler = Compiler(cache_dir, rt_module, s1, nondet)
        self._finder = _Finder(self.selection, self.compiler)
        self._installed = False

    def install(self) -> None:
        if not self._installed:
            sys.meta_path.insert(0, self._finder)
            self._installed = True

    def uninstall(self) -> None:
        if self._installed:
            try:
                sys.meta_path.remove(self._finder)
            except ValueError:
                pass
            self._installed = False

    def run_script(self, script: str, run_name: str = "__main__") -> Dict[str, Any]:
        """Run the entry script as ``run_name`` (``__main__``), as ``runpy.run_path`` does, but
        transformed; returns the script's namespace."""
        try:
            with open(script, "rb") as handle:
                data = handle.read()
        except OSError:
            return runpy.run_path(script, run_name=run_name)    # let Python report it
        if not self.selection.matches(script):
            return runpy.run_path(script, run_name=run_name)
        try:
            compile(data, script, "exec", dont_inherit=True)  # a script that does not compile
        except (SyntaxError, ValueError):                     # is Python's to report, unchanged
            return runpy.run_path(script, run_name=run_name)
        code = self.compiler.code_for(script, data)
        module = types.ModuleType(run_name)
        module.__dict__.update(__file__=script, __cached__=None, __doc__=None, __loader__=None,
                               __package__="", __spec__=None)
        saved = sys.modules.get(run_name)
        sys.modules[run_name] = module
        try:
            exec(code, module.__dict__)
        finally:
            if saved is not None:
                sys.modules[run_name] = saved
            else:
                sys.modules.pop(run_name, None)
        return module.__dict__

    def summary(self) -> Dict[str, Any]:
        return {**self.compiler.counts, "failed_modules": list(self.compiler.failed),
                "gaps": [f["path"] for f in self.compiler.failed if f.get("gap")],
                "modules": len(self.compiler.modules)}
