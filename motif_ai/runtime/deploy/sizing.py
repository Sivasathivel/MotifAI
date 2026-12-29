"""How much CPU and memory a service asks for (MOTIF-DEPLOY-SPEC §10.1).

The runtime sizes its own workers, process pool and parallelism from the CPUs its container is given, so the descriptor's job
is to give it the right number.  The number comes from the run that is being promoted: every op of a run records its CPU
seconds and when it ran.

* *average* busy cores = CPU seconds of all ops / the time the ops spanned: the **request**;
* *peak* busy cores = the most CPU the overlapping ops asked for at one moment (each op at its own rate): the **limit**.

Memory is not measured by a run, so none is invented: the platform's minimum, or what the developer sets.  A developer's
``cpu`` and ``memory`` always win.  A run with too little CPU use to tell gets one CPU and the plan says so."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from motif_ai.runtime.deploy.errors import DeployError

MIN_CPU_S = 0.05                   # less CPU than this in a whole run says nothing about the next one
_CPU = re.compile(r"([0-9]+(?:\.[0-9]+)?)(m?)")
_MEM = re.compile(r"([0-9]+(?:\.[0-9]+)?)(Mi|Gi|M|G)")


def parse_cpu(text: str) -> float:
    m = _CPU.fullmatch(str(text).strip())
    if not m or float(m.group(1)) <= 0:
        raise DeployError(2, f"cpu {text!r} is not a number of CPUs", 'e.g. "2", "0.5" or "500m"')
    value = float(m.group(1)) / (1000.0 if m.group(2) else 1.0)
    if not 0.05 <= value <= 128:
        raise DeployError(2, f"cpu {text!r} is outside 50m to 128 CPUs")
    return value


def parse_memory_mib(text: str) -> float:
    m = _MEM.fullmatch(str(text).strip())
    if not m or float(m.group(1)) <= 0:
        raise DeployError(2, f"memory {text!r} is not a size", 'e.g. "512Mi" or "2Gi"')
    unit = {"Mi": 1.0, "Gi": 1024.0, "M": 1000.0 ** 2 / 2 ** 20, "G": 1000.0 ** 3 / 2 ** 20}[m.group(2)]
    mib = float(m.group(1)) * unit
    if not 16 <= mib <= 1024 * 1024:
        raise DeployError(2, f"memory {text!r} is outside 16Mi to 1Ti")
    return mib


def cpu_text(value: float) -> str:
    """``2``, ``0.5``: the shortest decimal."""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def millicores(value: float) -> str:
    return f"{int(round(value * 1000))}m"


@dataclass
class Sizing:
    cpu_limit: float
    cpu_request: Optional[float] = None
    memory: Optional[str] = None
    cpu_source: str = "estimate"            # estimate | set | default | platform
    memory_source: str = "unmeasured"       # set | platform | unmeasured
    basis: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"cpu_limit": self.cpu_limit, "cpu_request": self.cpu_request, "memory": self.memory,
                "cpu_source": self.cpu_source, "memory_source": self.memory_source, "basis": self.basis, "notes": self.notes}


def measure(rows: Sequence[Tuple[float, float, float]]) -> Optional[Dict[str, float]]:
    """Average and peak busy cores of a run from ``(started, ended, cpu_s)`` of its ops; None when there is too little."""
    ops = [(a, b, c) for a, b, c in rows if b > a and c > 0]
    total = sum(c for _, _, c in ops)
    if not ops or total < MIN_CPU_S:
        return None
    wall = max(b for _, b, _ in ops) - min(a for a, _, _ in ops)
    if wall <= 0:
        return None
    events: List[Tuple[float, float]] = []
    for a, b, c in ops:
        rate = c / (b - a)
        events += [(a, rate), (b, -rate)]
    events.sort(key=lambda e: (e[0], e[1]))              # an op that ends is counted out before one that starts
    now = peak = 0.0
    for _, delta in events:
        now += delta
        peak = max(peak, now)
    return {"ops": float(len(ops)), "cpu_s": round(total, 3), "wall_s": round(wall, 3), "avg": round(total / wall, 3),
            "peak": round(peak, 3)}


def derive(rows: Sequence[Tuple[float, float, float]], cpu: Optional[str] = None, memory: Optional[str] = None) -> Sizing:
    """The sizing before a platform fits it to its own steps."""
    got = measure(rows)
    if cpu:
        value = parse_cpu(cpu)
        size = Sizing(cpu_limit=value, cpu_request=value, cpu_source="set", basis=got or {})
    elif got:
        request = max(0.1, math.ceil(got["avg"] * 20) / 20)
        limit = max(1.0, float(math.ceil(got["peak"])), request)
        size = Sizing(cpu_limit=limit, cpu_request=request, cpu_source="estimate", basis=got)
    else:
        size = Sizing(cpu_limit=1.0, cpu_request=1.0, cpu_source="default",
                      notes=["the run used too little CPU to size from: one CPU; set cpu to choose"])
    if memory:
        parse_memory_mib(memory)
        size.memory, size.memory_source = memory, "set"
    else:
        size.notes.append("memory was not measured by the run: none is asked for; set memory to choose")
    return size
