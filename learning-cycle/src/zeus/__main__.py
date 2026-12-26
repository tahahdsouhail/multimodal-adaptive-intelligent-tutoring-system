"""Allow `python -m zeus` when the src directory is on PYTHONPATH."""

from .interfaces.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
