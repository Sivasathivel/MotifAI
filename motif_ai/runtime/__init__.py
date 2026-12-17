"""The MotifAI runtime: active only under ``motif-ai run`` (MOTIF-RUNTIME-SPEC-001).

Nothing in ``motif_ai/__init__.py`` imports this package, so a plain ``python app.py`` never
loads it (FR-APP-03).  This milestone (M1) holds configuration, resource discovery, identity,
the run store skeleton and the launcher.
"""
