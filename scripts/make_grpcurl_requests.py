"""Build grpcurl PredictRequest JSON files from exported example features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

STOCKS = {
    "maybank": "1155.KL",
    "vitrox": "0097.KL",
}


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir", type=Path, default=repo_root / "artifacts"
    )
    parser.add_argument(
        "--out", type=Path, default=Path.cwd(), help="Directory for request JSON files"
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for slug, ticker in STOCKS.items():
        values = json.loads(
            (args.artifact_dir / slug / "example_features.json").read_text(encoding="utf-8")
        )
        request = {
            "ticker": ticker,
            "features": [{"name": name, "value": value} for name, value in values.items()],
        }
        output = args.out / f"grpcurl_{slug}.json"
        output.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
