"""Allow running `python -m semantic` when app/internal is on PYTHONPATH."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
