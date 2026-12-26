from pathlib import Path

ROOT = Path(__file__).resolve().parent


def ktxt(k):
    return ".".join(map(str, k))
