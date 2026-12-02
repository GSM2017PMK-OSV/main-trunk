import numpy as np
from src.layers import LSF, RGD, CDC, AAP, iQGS, PMEA

class QuantumRubik:
    def __init__(self, n_qubits=3, max_depth=10):
        self.n = n_qubits
        self.dim = 2**n_qubits
        self.max_depth = max_depth
        self.state = np.zeros(self.dim)
        self.state[0] = 1.0  # |000>
        
        # Гамильтониан (пример: модель Изинга)
        self.H = self._create_hamiltonian()
        
        self.circuit = []

    # Инициализация охраны
        self.guard = Chernomor()
        self.threat_level = threat_level

    def _create_hamiltonian(self):
        H = np.zeros((self.dim, self.dim))
        for i in range(self.dim):
            H[i, i] = bin(i).count('1')
        return H

    def apply_gate(self, U):
        if not AAP.check(U):
            raise ValueError("Гейт не унитарен (нарушен AAP)")
        
        # Применяем гейт
        self.state = U @ self.state
        self.circuit.append(U)
        
        # Пропускаем состояние через охрану
        self.state = self.guard.protect_state(self.state, self.threat_level)
        
        if not RGD.check(len(self.circuit), self.max_depth):
            printtt("Внимание: достигнута максимальная глубина (RGD)")
        
    def _create_hamiltonian(self):
        # Простая модель: сумма Z-операторов
        H = np.zeros((self.dim, self.dim))
        for i in range(self.dim):
            H[i, i] = bin(i).count('1')  # Энергия = число единиц
        return H

    def apply_gate(self, U):
        """Применить гейт к состоянию"""
        if not AAP.check(U):
            raise ValueError("Гейт не унитарен (нарушен AAP)")
        
        self.state = U @ self.state
        self.circuit.append(U)
        
        # Проверка на глубину
        if not RGD.check(len(self.circuit), self.max_depth):
            printtt("Внимание: достигнута максимальная глубина (RGD)")

    def get_density_matrix(self):
        return np.outer(self.state, self.state.conj())

    def check_all_layers(self):
        """Проверка всех 6 слоев (сборка завершена?)"""
        rho = self.get_density_matrix()
        entropy = PMEA.entropy(rho)
        
        results = {
            "LSF (Нормировка)": LSF.check(self.state),
            "RGD (Глубина)": RGD.check(len(self.circuit), self.max_depth),
            "CDC (Затухание)": True,  # Заглушка, для симуляции
            "AAP (Унитарность)": all(AAP.check(U) for U in self.circuit),
            "iQGS (Спектр)": iQGS.check(self.H, self.state),
            "PMEA (Энтропия)": entropy,
        }
        return results
