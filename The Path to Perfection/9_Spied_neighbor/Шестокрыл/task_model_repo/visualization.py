import json
from pathlib import Path

from .models import Task, TaskSlice
from .engine import TaskModelEngine
from .recommendations import RecommendationEngine


def build_chart(
    evaluations: list[dict],
    path: str = "output/task_progress.png"
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [e["title"] for e in evaluations]
    completed = [e["completed"] * 100 for e in evaluations]
    remaining = [e["remaining"] * 100 for e in evaluations]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, completed, label="Выполнено, %")
    ax.bar(names, remaining, bottom=completed, label="Осталось, %")
    ax.set_ylabel("Процент задачи")
    ax.set_title("Выполненность задач")
    ax.legend()
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close(fig)
    return path


def build_dot_graph(
    task: Task,
    path: str = "output/task_dependencies.dot",
):
    """Экспортирует граф зависимостей задачи в формат DOT для Graphviz."""

    engine = TaskModelEngine()
    lines = [
        "digraph TaskDependencies {",
        '  rankdir=LR;',
        '  graph [fontname="Helvetica", bgcolor="white"];',
        '  node [fontname="Helvetica", fontsize=10, style="filled", shape=box];',
        '  edge [fontname="Helvetica", fontsize=9, color="#1565C0"];',
    ]

    for sl in task.slices:
        if sl.completed >= 1:
            color = "#4CAF50"
            status = "Завершено"
        elif sl.completed > 0:
            color = "#FFC107"
            status = "В работе"
        else:
            color = "#F44336"
            status = "Не начато"

        critical = engine.is_slice_critical(task, sl, current_day=0.0)
        border = "#673AB7" if critical else "#333333"
        penwidth = "3" if critical else "1.2"

        label = (
            f"{sl.slice_id}\\n"
            f"вес: {sl.weight:.2f}\\n"
            f"выполнено: {sl.completed * 100:.0f}%\\n"
            f"осталось: {sl.remaining * 100:.0f}%\\n"
            f"время: {sl.duration_days:.2f} дн.\\n"
            f"статус: {status}"
        )

        lines.append(
            f'  "{sl.slice_id}" [label="{label}", fillcolor="{color}", '
            f'color="{border}", penwidth={penwidth}];'
        )

    for sl in task.slices:
        for dep in sl.dependencies:
            lines.append(
                f'  "{dep}" -> "{sl.slice_id}";'
            )

    lines.append("}")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return path


def build_dependency_graph(
    task: Task,
    path: str = "output/task_dependencies.png",
    show: bool = False,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D

    engine = TaskModelEngine()
    slices = task.slices
    n = len(slices)

    if n == 0:
        raise ValueError("Task has no slices")

    levels = _calculate_levels(slices)
    max_level = max(levels.values())

    fig, ax = plt.subplots(
        figsize=(max(10, 2.2 * n), max(6, 2.2 * (max_level + 1)))
    )

    ax.set_xlim(-0.5, max_level + 1.5)
    ax.set_ylim(-0.5, n + 0.5)
    ax.axis("off")
    ax.set_title(
        f"Граф зависимостей: {task.title}",
        fontsize=13
    )

    positions = {}
    level_counter = {}

    for sl in slices:
        level = levels[sl.slice_id]
        index = level_counter.get(level, 0)
        level_counter[level] = index + 1
        positions[sl.slice_id] = (level, n - 1 - index)

    for sl in slices:
        x, y = positions[sl.slice_id]

        if sl.completed >= 1:
            facecolor = "#4CAF50"
        elif sl.completed > 0:
            facecolor = "#FFC107"
        else:
            facecolor = "#F44336"

        critical = engine.is_slice_critical(
            task,
            sl,
            current_day=0.0
        )

        edgecolor = "#673AB7" if critical else "#333333"
        linewidth = 3 if critical else 1.2

        box = mpatches.FancyBboxPatch(
            (x - 0.35, y - 0.28),
            0.7,
            0.56,
            boxstyle="round,pad=0.04",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth
        )
        ax.add_patch(box)

        label = (
            f"{sl.slice_id}\n"
            f"вес: {sl.weight:.2f}\n"
            f"выполнено: {sl.completed * 100:.0f}%\n"
            f"осталось: {sl.remaining * 100:.0f}%\n"
            f"время: {sl.duration_days:.2f} дн."
        )

        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=8,
            color="white",
            weight="bold"
        )

    for sl in slices:
        for dep in sl.dependencies:
            if dep not in positions:
                continue

            x1, y1 = positions[dep]
            x2, y2 = positions[sl.slice_id]

            ax.annotate(
                "",
                xy=(x2 - 0.38, y2),
                xytext=(x1 + 0.38, y1),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#1565C0",
                    linewidth=2,
                    shrinkA=0,
                    shrinkB=0
                )
            )

    legend_items = [
        mpatches.Patch(
            facecolor="#4CAF50",
            label="Завершено"
        ),
        mpatches.Patch(
            facecolor="#FFC107",
            label="В работе"
        ),
        mpatches.Patch(
            facecolor="#F44336",
            label="Не начато"
        ),
        Line2D(
            [0],
            [0],
            color="#673AB7",
            linewidth=3,
            label="Критическая доля"
        ),
        Line2D(
            [0],
            [0],
            color="#1565C0",
            linewidth=2,
            label="Зависимость"
        )
    ]

    ax.legend(
        handles=legend_items,
        loc="upper right",
        fontsize=8
    )

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close(fig)

    if show:
        plt.show()

    return path


def _calculate_levels(slices: list[TaskSlice]) -> dict[str, int]:
    by_id = {sl.slice_id: sl for sl in slices}
    levels = {}
    visiting = set()

    def visit(slice_id: str) -> int:
        if slice_id in levels:
            return levels[slice_id]

        if slice_id in visiting:
            raise ValueError(
                f"Circular dependency detected at slice: {slice_id}"
            )

        visiting.add(slice_id)
        sl = by_id[slice_id]

        if not sl.dependencies:
            level = 0
        else:
            level = max(
                visit(dep)
                for dep in sl.dependencies
            ) + 1

        visiting.remove(slice_id)
        levels[slice_id] = level
        return level

    for sl in slices:
        visit(sl.slice_id)

    return levels


def main():
    task = Task(
        task_id="project",
        title="Подготовить проект",
        deadline_days=10,
        importance=9,
        urgency=7,
        slices=[
            TaskSlice(
                "analysis",
                0.3,
                12,
                5,
                1,
                8,
                1.0,
                1000,
                0.2,
                1.0
            ),
            TaskSlice(
                "development",
                0.4,
                64,
                15,
                2,
                8,
                1.0,
                20000,
                0.4,
                0.5,
                ["analysis"]
            ),
            TaskSlice(
                "testing",
                0.2,
                16,
                20,
                1,
                8,
                1.0,
                3000,
                0.3,
                0.0,
                ["development"]
            ),
            TaskSlice(
                "delivery",
                0.1,
                8,
                22,
                1,
                8,
                1.0,
                500,
                0.1,
                0.0,
                ["testing"]
            ),
        ],
    )

    engine = TaskModelEngine()
    evaluation = engine.evaluate([task])[0]
    recommendations = RecommendationEngine(engine).for_task(evaluation)

    printtt(json.dumps(evaluation, ensure_ascii=False, indent=2))

    printtt("\nРекомендации:")
    for item in recommendations:
        printtt("-", item)

    build_chart([evaluation])
    build_dependency_graph(task)
    dot_path = build_dot_graph(task)

    printtt(f"\nDOT-файл сохранён: {dot_path}")


if __name__ == "__main__":
    main()
