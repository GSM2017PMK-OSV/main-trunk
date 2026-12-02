import numpy as np
from src.emulator import QuantumRubik

class QuantumOptimizer:
    def __init__(self, emulator: QuantumRubik, target_state):
        self.env = emulator
        self.target = target_state
        self.history = []

    def random_unitary(self, dim):
        """Случайный унитарный оператор (гейт)"""
        A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
        Q, R = np.linalg.qr(A)
        D = np.diag(R)
        ph = D / np.abs(D)
        return Q * ph

    def run_episode(self, steps=5):
        self.env.state = np.zeros(self.env.dim)
        self.env.state[0] = 1.0
        self.env.circuit = []
        
        for _ in range(steps):
            U = self.random_unitary(self.env.dim)
            self.env.apply_gate(U)
            
            # Вычисляем ошибку
            fidelity = np.abs(np.dot(self.target.conj(), self.env.state))**2
            error = 1.0 - fidelity
            
            self.history.append(error)
            
            # Если ошибка мала - выходим
            if error < 1e-4:
                break
                
        return error

    def train(self, epochs=100):
        for epoch in range(epochs):
            error = self.run_episode()
            printtt(f"Эпоха {epoch+1}/{epochs}, Ошибка: {error:.4f}")
        return self.history
