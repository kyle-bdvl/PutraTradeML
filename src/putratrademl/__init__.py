"""PutraTradeML: ML model deployment package."""

from __future__ import annotations

from typing import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Lazy entry point: importing the package does not import gRPC."""
    from putratrademl.shipment.server import main as _main

    _main(list(argv) if argv is not None else None)


__all__ = ["main"]
