"""Allow `python -m vaiibu.plumber` to invoke the Plumber CLI."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
