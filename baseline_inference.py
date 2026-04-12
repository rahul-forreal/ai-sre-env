"""Backward-compatible wrapper for hackathon inference entrypoint.

Use `python inference.py` as the canonical command.
"""

from inference import main


if __name__ == "__main__":
    main()
