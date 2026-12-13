"""
Инвариант Архимеда-Рубика.
Функция I(n, c) = c + floor(log2(n)).
"""
import math

def archimedes_invariant(n, c):
    """
    Вычисляет значение инварианта I(n, c).
    
    Параметры:
        n (int): текущее число
        c (int): счётчик
    
    Возвращает:
        int: значение инварианта
    """
    if n <= 0:
        return c  # защита от log2(0)
    return c + math.floor(math.log2(n))

def check_invariant_growth(n_seq, c_seq):
    """
    Проверяет, что инвариант не убывает (кроме n=1).
    
    Возвращает:
        list: список нарушений (если есть)
    """
    violations = []
    for i in range(1, len(n_seq)):
        I_prev = archimedes_invariant(n_seq[i-1], c_seq[i-1])
        I_curr = archimedes_invariant(n_seq[i], c_seq[i])
        
        # Нарушение: инвариант упал, и n != 1
        if I_curr < I_prev and n_seq[i] != 1:
            violations.append((i, n_seq[i-1], n_seq[i], I_prev, I_curr))
    
    return violations
