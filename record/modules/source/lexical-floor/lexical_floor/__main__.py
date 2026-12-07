"""`python -m lexical_floor` runs the same command as the installed `lexical-floor`."""
import sys

from lexical_floor.floor import main

if __name__ == "__main__":
    sys.exit(main())
