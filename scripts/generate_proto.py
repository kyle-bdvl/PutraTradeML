"""Generate Python protobuf/gRPC bindings for the shipment contract."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def generate_proto() -> int:
    """Compile src/putratrademl/proto/shipment.proto in place."""
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    proto_file = src_dir / "putratrademl" / "proto" / "shipment.proto"

    if not proto_file.exists():
        print(f"Error: {proto_file} not found.", file=sys.stderr)
        return 1

    cmd = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        f"-I{src_dir}",
        f"--python_out={src_dir}",
        f"--grpc_python_out={src_dir}",
        str(proto_file),
    ]

    print("Compiling protobuf stubs...")
    print(" ".join(cmd))
    result = subprocess.run(cmd, check=False)
    if result.returncode == 0:
        print("Protobuf stubs generated successfully.")
    else:
        print("Failed to compile protobuf stubs.", file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    sys.exit(generate_proto())
