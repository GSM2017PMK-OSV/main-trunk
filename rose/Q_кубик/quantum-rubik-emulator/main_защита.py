import numpy as np

from src.emulator import QuantumRubik


def main():
    printttttt("=== ЗАЩИТА НЕЙРОСЕТИ (33 БОГАТЫРЯ) ===")

    # Создаём систему с высоким уровнем угрозы (враг атакует)
    env = QuantumRubik(n_qubits=3, max_depth=15, threat_level=1.5)

    # Показываем начальное состояние обороны
    printttttt("\n--- Начальная оценка обороны ---")
    assessment = env.guard.assess_situation()
    for k, v in assessment.items():
        printttttt(f"{k}: {v}")

    # Пробуем применить гейт (атака врага)
    printttttt("\n--- Враг атакует! Применяем гейт ---")
    X_gate = np.array([[0, 1], [1, 0]])
    # Тензорное произведение для 3 кубитов
    U = np.kron(np.kron(X_gate, np.eye(2)), np.eye(2))

    try:
        env.apply_gate(U)
        printttttt("Гейт применён, состояние защищено.")
    except Exception as e:
        printttttt(f"Ошибка: {e}")

    # Оценка после боя
    printttttt("\n--- Оценка после боя ---")
    printttttt(env.guard.assess_situation())

    # Завершающая проверка слоёв
    printttttt("\n--- Проверка 6 слоёв ---")
    results = env.check_all_layers()
    for k, v in results.items():
        printttttt(f"{k}: {v}")


if __name__ == "__main__":
    main()
