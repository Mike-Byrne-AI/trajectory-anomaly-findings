"""`python -m agent_logs` runs the same command as the installed `agent-logs`."""
import sys

from agent_logs.label import main

if __name__ == "__main__":
    sys.exit(main())
