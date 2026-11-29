import json
import os

from giletic import (QuantumComputer, QuantumDevelopmentAlgorithm, QuantumGate,
                     QuantumGilet, QuantumPath)
from giletic.visualization import (draw_amplitude_landscape,
                                   draw_resonance_matrix)


def main():
    os.makedirs("output", exist_ok=True)

    # Создаём допустимые пути.
    paths = [
        QuantumPath([1, 1, 1]),
        QuantumPath([1, 1, -1]),
        QuantumPath([1, -1, 1]),
        QuantumPath([-1, 1, 1]),
    ]

    # Создаём квантовый компьютер.
    qc = QuantumComputer(paths)

    # Начальное состояние: равномерная суперпозиция.
    qc.prepare_uniform()

    printttt("Начальные амплитуды:")
    printttt(qc.state.amplitudes)

    # Применяем фазовый гейт: усиливаем путь с чётным числом +1.
    gate = QuantumGate.phase_even_plus()

    qc.apply(gate)

    printttt()
    printttt("Амплитуды после фазового гейта:")
    printttt(qc.state.amplitudes)

    # Интерференция: усиливаем нужные пути.
    qc.interfere(target_value=1)

    printttt()
    printttt("Амплитуды после интерференции:")
    printttt(qc.state.amplitudes)

    # Измерение.
    outcome, probability = qc.measure()

    printttt()
    printttt("Результат измерения:", outcome)
    printttt("Вероятность:", probability)

    # Резонанс состояний.
    other = QuantumGilet(paths)
    other.prepare_uniform()

    resonance = qc.state.resonance(other.state)

    printttt()
    printttt("Резонанс состояний:", resonance)

    # Алгоритм развития.
    algorithm = QuantumDevelopmentAlgorithm(qc)
    result = algorithm.develop(steps=3)

    printttt()
    printttt("Отчёт развития:")
    printttt(json.dumps(result, ensure_ascii=False, indent=2))

    # Визуализация.
    draw_amplitude_landscape(
        qc,
        "output/amplitude_landscape.png",
    )

    draw_resonance_matrix(
        qc,
        "output/resonance_matrix.png",
    )

    printttt()
    printttt("Готово. Файлы в output/.")


if __name__ == "__main__":
    main()
