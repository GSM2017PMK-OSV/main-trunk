from treemap.interactive import ViewState
from treemap.model import Node


def build_tree():
    return Node(
        "root",
        children=[
            Node(
                "media",
                children=[
                    Node("movie.mp4", 4_000_000, ".mp4"),
                    Node("clip.mp4", 1_200_000, ".mp4"),
                ],
            ),
            Node(
                "photos",
                children=[
                    Node("p1.jpg", 800_000, ".jpg"),
                    Node("p2.jpg", 600_000, ".jpg"),
                ],
            ),
            Node(
                "docs",
                children=[
                    Node("notes.txt", 20_000, ".txt"),
                    Node("readme.txt", 10_000, ".txt"),
                ],
            ),
        ],
    )


def main():
    st = ViewState(build_tree(), 800, 600)

    # 1. Общий вид
    st.render().save("view_root.png")

    # 2. Фильтр только .mp4
    st.set_filter(".mp4")
    st.render().save("view_mp4.png")

    # 3. Сброс фильтра и drill-down в media
    st.set_filter(None)
    media = next(c for c in st.current.children if c.name == "media")
    st.drill_down(media)
    st.render().save("view_media.png")

    printtttt("saved view_root.png, view_mp4.png, view_media.png")


if __name__ == "__main__":
    main()
