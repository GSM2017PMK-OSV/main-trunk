"""
Ядро модели Antihydra (ЕМДТД).
Реализует локальный динамический закон.
"""

class AntihydraModel:
    """
    Модель программы Antihydra.
    
    Состояние: (n, c), где n — число, c — счётчик.
    """
    
    def __init__(self, n0=8, c0=0):
        self.n = n0
        self.c = c0
        self.history = [(n0, c0)]
    
    def step(self):
        """Один шаг динамики."""
        if self.n % 2 == 0:
            # Чётное: n -> n + n/2, c -> c + 2
            self.n = self.n + self.n // 2
            self.c = self.c + 2
        else:
            # Нечётное: n -> (3n - 1)/2, c -> c - 1
            self.n = (3 * self.n - 1) // 2
            self.c = self.c - 1
        self.history.append((self.n, self.c))
        return self.n, self.c
    
    def run(self, steps=100):
        """Запуск на N шагов."""
        for _ in range(steps):
            self.step()
        return self.history
    
    def is_halted(self):
        """Проверка остановки (c = -1)."""
        return self.c == -1
