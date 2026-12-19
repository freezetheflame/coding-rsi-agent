"""Allow launching interactive CLI via `python -m agent_harness`."""

from agent_harness.cli.app import main

if __name__ == "__main__":
    raise SystemExit(main())
