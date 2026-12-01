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

    ("Начальные амплитуды:")
    (qc.state.amplitudes)

    # Применяем фазовый гейт: усиливаем путь с чётным числом +1.
    gate = QuantumGate.phase_even_plus()

    qc.apply(gate)

    ()
    ("Амплитуды после фазового гейта:")
    (qc.state.amplitudes)

    # Интерференция: усиливаем нужные пути.
    qc.(target_value=1)

    ()
    ("Амплитуды после интерференции:")
    (qc.state.amplitudes)

    # Измерение.
    outcome, probability = qc.measure()

    ()
    ("Результат измерения:", outcome)
    ("Вероятность:", probability)

    # Резонанс состояний.
    other = QuantumGilet(paths)
    other.prepare_uniform()

    resonance = qc.state.resonance(other.state)

    ()
    ("Резонанс состояний:", resonance)

    # Алгоритм развития.
    algorithm = QuantumDevelopmentAlgorithm(qc)
    result = algorithm.develop(steps=3)

    ()
    ("Отчёт развития:")
    (json.dumps(result, ensure_ascii=False, indent=2))

    # Визуализация.
    draw_amplitude_landscape(
        qc,
        "output/amplitude_landscape.png",
    )

    draw_resonance_matrix(
        qc,
        "output/resonance_matrix.png",
    )

    ()
    ("Готово. Файлы в output/")


if __name__ == "__main__":
    main()
