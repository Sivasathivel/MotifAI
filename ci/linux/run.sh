#!/bin/sh
# Install and test MotifAI inside a Linux container. The checkout is at /src.
set -eu

. /etc/os-release
echo "== $PRETTY_NAME ($(uname -m))"

PYTHON=python3
VENV_FLAGS=""
case "$ID" in
  debian|ubuntu|kali)
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3 python3-venv ca-certificates >/dev/null ;;
  fedora)
    dnf install -y -q python3 ;;
  rocky|almalinux|rhel)
    dnf install -y -q python3.12
    PYTHON=python3.12 ;;
  arch)
    pacman -Syu --noconfirm --quiet python >/dev/null ;;
  opensuse-tumbleweed)
    zypper --non-interactive --quiet install python3 >/dev/null ;;
  alpine)
    # onnxruntime is in Alpine's repository from 3.23.
    apk add -q python3 py3-pip py3-numpy py3-onnxruntime build-base sqlite-dev curl
    VENV_FLAGS="--system-site-packages" ;;
  *)
    echo "Unsupported distribution: $ID" >&2
    exit 2 ;;
esac

mkdir -p /tmp/work
cp -R /src/. /tmp/work/
cd /tmp/work
rm -rf .venv build dist ./*.egg-info

$PYTHON --version
# shellcheck disable=SC2086
$PYTHON -m venv $VENV_FLAGS /tmp/venv
PATH=/tmp/venv/bin:$PATH
python -m pip install -q --upgrade pip

python packages/motif-ai-model-bge-small/fetch_model.py
pip install -q ./packages/motif-ai-model-bge-small

if [ "$ID" = alpine ]; then
  echo "== Does a normal install work? (recorded, not required)"
  $PYTHON -m venv /tmp/plain
  /tmp/plain/bin/pip install -q ./packages/motif-ai-model-bge-small
  if /tmp/plain/bin/pip install --dry-run -q . >/tmp/plain.log 2>&1; then
    echo "NORMAL INSTALL: resolves"
  else
    echo "NORMAL INSTALL: fails"
    grep -i '^error' /tmp/plain.log | head -5
  fi

  echo "== Applying the Alpine workaround"
  sh ci/linux/build_sqlite_vec.sh /tmp/sqlite-vec
  python ci/linux/register_distribution.py onnxruntime
  python ci/linux/register_distribution.py sqlite-vec --library /tmp/sqlite-vec/vec0.so --version 0.1.9
fi

pip install -q ".[dev]"
pip check || echo "pip check reported problems (see above)"

echo "== Vector search starts"
python -c "
from motif_ai import MemoryStore
with MemoryStore() as store:
    assert store.vectors_enabled
    print('vectors enabled')
"
if [ "$ID" = alpine ]; then
  python -c "import onnxruntime; print('onnxruntime', onnxruntime.__version__, onnxruntime.__file__)"
fi

echo "== Tests"
pytest -q -p no:cacheprovider

echo "== Retrieval benchmark"
python benchmarks/retrieval_eval.py
