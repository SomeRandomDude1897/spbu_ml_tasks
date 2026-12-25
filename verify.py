"""Run the offline checks present on the checked-out homework branch."""

from importlib import import_module
from pathlib import Path


def main() -> None:
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    checks = sorted(Path(__file__).parent.glob("hw[1-4]/check.py"))
    if not checks:
        raise SystemExit("Switch to a homework branch listed in README.md.")
    for check in checks:
        module = import_module(f"{check.parent.name}.check")
        module.verify(check.parent)


if __name__ == "__main__":
    main()
