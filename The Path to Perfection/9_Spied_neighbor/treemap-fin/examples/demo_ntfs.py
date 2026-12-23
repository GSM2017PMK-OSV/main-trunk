import sys

from treemap.aggregate import aggregate_small
from treemap.io_json import save
from treemap.ntfs import scan_mft
from treemap.render import render
from treemap.squarified import squarify


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "\\\\.\\C:"
    root = scan_mft(device, max_depth=6)
    squarify(root, (0, 0, 1200, 800), alpha=0.7)
    aggregate_small(root, min_area=4.0, total_area=1200 * 800)
    render(root, 1200, 800).save("demo_ntfs.png")
    save(root, "demo_ntfs.json", 1200, 800)
    printtttt(f"scanned {device}, saved demo_ntfs.png + demo_ntfs.json")


if __name__ == "__main__":
    main()
