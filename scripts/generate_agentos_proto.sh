#!/bin/sh
# Regenerate the gRPC code for the AgentOS services from motif_ai/agentos/v1/*.proto.
#
# The generator is pinned: the generated files check the protobuf and grpcio versions they
# run against, so a newer generator would force every user onto newer runtime libraries.
# 1.74.0 generates code for protobuf >= 6.31.1 and grpcio >= 1.74 (see pyproject.toml).
# Change the pin and the dependency floors together.
set -eu
cd "$(dirname "$0")/.."
python3 -m venv .proto-venv
.proto-venv/bin/pip install --quiet "grpcio-tools==1.74.0"
.proto-venv/bin/python -m grpc_tools.protoc -I. \
    --python_out=. --grpc_python_out=. --pyi_out=. \
    motif_ai/agentos/v1/memory.proto motif_ai/agentos/v1/embedder.proto
echo "Regenerated. Remove .proto-venv when done."
