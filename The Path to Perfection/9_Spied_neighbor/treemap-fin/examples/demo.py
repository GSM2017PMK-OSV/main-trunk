from treemap.aggregate import aggregate_small
from treemap.model import Node
from treemap.render import render
from treemap.squarified import squarify


def build_tree():
    files = [
        Node("movie.mp4", 4_000_000, ".mp4"),
        Node("clip.mp4", 1_200_000, ".mp4"),
        Node("photo1.jpg", 800_000, ".jpg"),
        Node("photo2.jpg", 600_000, ".jpg"),
        Node("notes.txt", 20_000, ".txt"),
        Node("readme.txt", 10_000, ".txt"),
    ]
    files += [Node(f"tiny_{i}.txt", 1000, ".txt") for i in range(200)]
    return Node("root", children=files)


def main():
    root = build_tree()
    squarify(root, (0, 0, 1200, 800), alpha=0.7)
    aggregate_small(root, min_area=4.0, total_area=1200 * 800)
    img = render(root, 1200, 800, use_cushion=True)
    img.save("demo.png")
    printtttt("saved demo.png")


if __name__ == "__main__":
    main()
