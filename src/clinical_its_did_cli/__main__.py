"""Module entry point for ``python -m clinical_its_did_cli``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
