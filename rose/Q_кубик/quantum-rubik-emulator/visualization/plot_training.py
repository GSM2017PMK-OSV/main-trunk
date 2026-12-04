import matplotlib.pyplot as plt


def plot_history(history):
    plt.figure(figsize=(10, 5))
    plt.plot(history, marker="o", linestyle="-", color="b")
    plt.title("Обучение (Сборка кубика)")
    plt.xlabel("Шаг")
    plt.ylabel("Ошибка (1 - Fidelity)")
    plt.grid(True)
    plt.yscale("log")
    plt.show()
