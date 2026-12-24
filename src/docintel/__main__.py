"""Allow running the CLI via `python -m docintel`."""

from __future__ import annotations

import sys

from docintel.cli import main

if __name__ == "__main__":
    sys.exit(main())
