import time
import uuid

from motif_ai.runtime.identity import application_id_for, make_identity, uuid7


def test_uuid7_shape_and_order():
    a = uuid7(now_ms=1_700_000_000_000)
    u = uuid.UUID(a)
    assert u.version == 7 and u.variant == uuid.RFC_4122
    assert int(u.hex[:12], 16) == 1_700_000_000_000
    assert uuid7(now_ms=1_700_000_000_001) > a
    assert abs(int(uuid.UUID(uuid7()).hex[:12], 16) - time.time() * 1000) < 5000


def test_application_id(tmp_path):
    script = tmp_path / "pkg" / "app.py"
    assert application_id_for("named", str(script), str(tmp_path)) == "named"
    assert application_id_for(None, str(script), str(tmp_path)) == "pkg/app.py"
    outside = application_id_for(None, "/elsewhere/app.py", str(tmp_path))
    assert outside == "/elsewhere/app.py"


def test_agentos_overrides(tmp_path):
    ident = make_identity(None, str(tmp_path / "a.py"), str(tmp_path),
                          {"MOTIF_AGENTOS_APPLICATION_ID": "aos-app",
                           "MOTIF_AGENTOS_RUN_ID": "aos-run"})
    assert (ident.application_id, ident.run_id) == ("aos-app", "aos-run")


def test_trace_is_run_id_or_inbound_traceparent(tmp_path):
    from motif_ai.runtime.identity import parse_traceparent
    ident = make_identity(None, str(tmp_path / "a.py"), str(tmp_path), {})
    assert ident.trace_id == uuid.UUID(ident.run_id).hex and ident.parent_span_id is None
    tp = "00-" + "ab" * 16 + "-" + "cd" * 8 + "-01"
    ident = make_identity(None, str(tmp_path / "a.py"), str(tmp_path), {"TRACEPARENT": tp})
    assert (ident.trace_id, ident.parent_span_id) == ("ab" * 16, "cd" * 8)
    assert ident.run_id != ident.trace_id
    for bad in (None, "", "garbage", "00-" + "0" * 32 + "-" + "cd" * 8 + "-01",
                "00-" + "ab" * 16 + "-" + "0" * 16 + "-01", "00-" + "ab" * 15 + "-" + "cd" * 8 + "-01"):
        assert parse_traceparent(bad) is None
    odd = make_identity(None, str(tmp_path / "a.py"), str(tmp_path), {"MOTIF_AGENTOS_RUN_ID": "run-7"})
    assert len(odd.trace_id) == 32
