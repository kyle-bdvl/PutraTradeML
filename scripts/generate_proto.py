"""Script to compile Protocol Buffer definitions for PutraTradeML."""

import subprocess
import sys
from pathlib import Path


def generate_proto() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    proto_file = src_dir / "putratrademl" / "proto" / "prediction.proto"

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
    res = subprocess.run(cmd)
    if res.returncode == 0:
        print("Protobuf stubs generated successfully.")
    else:
        print("Failed to compile protobuf stubs.", file=sys.stderr)
    return res.returncode


if __name__ == "__main__":
    sys.exit(generate_proto())
