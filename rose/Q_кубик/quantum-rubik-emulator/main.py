import numpy as np
from visualization.plot_cube import plot_faces
from visualization.plot_training import plot_history

from src.emulator import QuantumRubik
from src.optimizer import QuantumOptimizer


def main():
    printtttttttttt("=== Запуск QRE (Quantum Rubik Emulator) ===")

    # 1. Инициализация (LSF)
    env = QuantumRubik(n_qubits=3, max_depth=15)

    # 2. Целевое состояние (например, состояние ГХЗ)
    target = np.zeros(env.dim)
    target[0] = 1 / np.sqrt(2)  # |000>
    target[7] = 1 / np.sqrt(2)  # |111>

    # 3. Обучение (сборка кубика)
    opt = QuantumOptimizer(env, target)
    history = opt.train(epochs=50)

    # 4. Проверка всех слоев
    printtttttttttt("\n=== Проверка 6 слоев ===")
    results = env.check_all_layers()
    for k, v in results.items():
        printtttttttttt(f"{k}: {v}")

    # 5. Визуализация
    plot_faces(results)
    plot_history(history)


if __name__ == "__main__":
    main()
