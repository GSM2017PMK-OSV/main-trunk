import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.model import resource_after


def main():
    printt("Демо модели")
    for t in (0, 10, 35, 50):
        printt(f"  t={t:3d}  R={resource_after(t):.3f}")


if __name__ == "__main__":
    main()
