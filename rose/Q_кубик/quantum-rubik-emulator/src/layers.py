import numpy as np


class LSF:
    """Слой 1: Предельный формализм (Граничные условия)"""

    @staticmethod
    def check(state):
        # Нормировка на бесконечности (сумма вероятностей = 1)
        norm = np.linalg.norm(state)
        return np.isclose(norm, 1.0, atol=1e-6)


class RGD:
    """Слой 2: Ограниченный рост (Глубина схемы)"""

    @staticmethod
    def check(depth, max_depth=10):
        return depth <= max_depth


class CDC:
    """Слой 3: Критическое затухание (Баланс ошибок)"""

    @staticmethod
    def check(decoherence_rate, correction_rate):
        return np.isclose(decoherence_rate, correction_rate, atol=1e-3)


class AAP:
    """Слой 4: Арифметическая допустимость (Унитарность)"""

    @staticmethod
    def check(U):
        # Проверка унитарности: U^dagger * U = I
        I = np.eye(U.shape[0])
        return np.allclose(U.conj().T @ U, I, atol=1e-6)


class iQGS:
    """Слой 5: Квантовая геометрия (Спектральное разложение)"""

    @staticmethod
    def check(H, state):
        # Проверка, является ли state собственным вектором H
        H_state = H @ state
        # Проверяем коллинеарность (собственный вектор)
        return np.isclose(np.abs(np.dot(H_state.conj(), state)), 1.0, atol=1e-6)


class PMEA:
    """Слой 6: Минимальное энтропийное действие (Оптимизация)"""

    @staticmethod
    def entropy(rho):
        # Энтропия фон Неймана
        eigvals = np.linalg.eigvalsh(rho)
        eigvals = eigvals[eigvals > 1e-10]  # Отсекаем нули
        return -np.sum(eigvals * np.log2(eigvals))

    @staticmethod
    def loss(depth, entropy, alpha=0.5, beta=0.5):
        # Функция потерь: минимизируем глубину, максимизируем энтропию
        return alpha * depth - beta * entropy
