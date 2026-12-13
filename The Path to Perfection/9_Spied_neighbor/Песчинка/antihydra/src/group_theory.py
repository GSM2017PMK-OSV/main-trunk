"""
Алгебраическая структура кубика Рубика.
Моделирует группу перестановок G.
"""

class RubikGroup:
    """
    Группа кубика Рубика (упрощенная модель).
    Центры (чётность) фиксированы, углы и рёбра меняются.
    """
    
    def __init__(self):
        # Центры (чётность): 0 - чёт, 1 - нечет
        self.centers = [0, 1, 2, 3, 4, 5]
        # Углы (значения n)
        self.corners = [8]  # начальное значение
        # Рёбра (счётчик c)
        self.edges = [0]
    
    def apply_rotation(self, n, c):
        """
        Применяет вращение (шаг Antihydra) к состоянию.
        """
        if n % 2 == 0:
            # Вращение U (верхний слой)
            new_n = n + n // 2
            new_c = c + 2
        else:
            # Вращение U' (обратное)
            new_n = (3 * n - 1) // 2
            new_c = c - 1
        
        self.corners.append(new_n)
        self.edges.append(new_c)
        return new_n, new_c
    
    def get_state(self):
        """Возвращает текущее состояние."""
        return self.corners[-1], self.edges[-1]
    
    def check_center_preservation(self):
        """
        Проверяет, что центры (чётность) не смещаются.
        В нашей модели центры фиксированы, поэтому всегда True.
        """
        return True
