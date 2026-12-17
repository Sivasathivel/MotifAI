import os

from motif_ai.runtime.resources import cpu_permits, discover


def _fs(root, files):
    for rel, text in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as handle:
            handle.write(text)


def _linux(tmp_path, files, **kw):
    _fs(str(tmp_path), files)
    return discover(str(tmp_path), system="linux", cpu_count=16, allowed=kw.pop("allowed", 16))


def test_cgroup_v2_quota_and_memory(tmp_path):
    r = _linux(tmp_path, {"sys/fs/cgroup/cpu.max": "250000 100000\n",
                          "sys/fs/cgroup/memory.max": "536870912\n",
                          "proc/meminfo": "MemTotal: 16777216 kB\n"})
    assert r.cpu_quota == 2.5 and r.cpu_eff == 3
    assert r.memory_bytes == 536870912 and "v2" in r.memory_source


def test_cgroup_v2_unlimited(tmp_path):
    r = _linux(tmp_path, {"sys/fs/cgroup/cpu.max": "max 100000\n",
                          "sys/fs/cgroup/memory.max": "max\n",
                          "proc/meminfo": "MemTotal: 1048576 kB\n"}, allowed=4)
    assert r.cpu_quota is None and r.cpu_eff == 4
    assert r.memory_bytes == 1048576 * 1024


def test_cgroup_v1(tmp_path):
    r = _linux(tmp_path, {"sys/fs/cgroup/cpu/cpu.cfs_quota_us": "50000\n",
                          "sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
                          "sys/fs/cgroup/memory/memory.limit_in_bytes": "268435456\n",
                          "proc/meminfo": "MemTotal: 8388608 kB\n"})
    assert r.cpu_quota == 0.5 and r.cpu_eff == 1          # fractions round up, floor of 1
    assert r.memory_bytes == 268435456 and "v1" in r.memory_source


def test_cgroup_v1_unlimited_memory_uses_memtotal(tmp_path):
    r = _linux(tmp_path, {"sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712\n",
                          "sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1\n",
                          "sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
                          "proc/meminfo": "MemTotal: 1024 kB\n"})
    assert r.memory_bytes == 1024 * 1024 and r.cpu_quota is None


def test_own_cgroup_path_preferred(tmp_path):
    r = _linux(tmp_path, {"proc/self/cgroup": "0::/job/1\n",
                          "sys/fs/cgroup/job/1/cpu.max": "100000 100000\n",
                          "sys/fs/cgroup/cpu.max": "max 100000\n"})
    assert r.cpu_quota == 1.0 and r.cpu_eff == 1


def test_missing_files_report_unknown(tmp_path):
    r = discover(str(tmp_path), system="linux", cpu_count=4, allowed=4)
    assert r.memory_bytes is None and "memory_bytes" in r.unknown
    assert r.pressure is None and "pressure" in r.unknown
    assert r.cpu_eff == 4


def test_pressure_parsed(tmp_path):
    r = _linux(tmp_path, {"proc/pressure/cpu": "some avg10=1.50 avg60=0.00 avg300=0.00 total=1\n",
                          "proc/pressure/memory": "some avg10=0.25 avg60=0 avg300=0 total=1\n"
                                                  "full avg10=0.10 avg60=0 avg300=0 total=1\n"})
    assert r.pressure == {"cpu_some_avg10": 1.5, "memory_some_avg10": 0.25,
                          "memory_full_avg10": 0.1}


def test_no_cpu_info_falls_back_to_one(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    r = discover(str(tmp_path), system="linux", cpu_count=None, allowed=None)
    assert r.cpu_eff == 1 and "cpus_allowed" in r.unknown


def test_cpu_permits():
    assert cpu_permits(8) == 7 and cpu_permits(3) == 3 and cpu_permits(1) == 1
    assert cpu_permits(8, 2) == 6 and cpu_permits(2, 5) == 1


def test_live_discovery_sane():
    r = discover()
    assert r.cpu_eff >= 1 and r.to_dict()["schema"] == 1
