import sys

from treemap.aggregate import aggregate_small
from treemap.render import render
from treemap.scanner import scan_path
from treemap.squarified import squarify


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "."
    root = scan_path(path, max_depth=6)
    squarify(root, (0, 0, 1200, 800), alpha=0.7)
    aggregate_small(root, min_area=4.0, total_area=1200 * 800)
    img = render(root, 1200, 800, use_cushion=True)
    out = "demo_fs.png"
    img.save(out)
    printtttt(f"scanned {path}, saved {out}")


if __name__ == "__main__":
    main()
