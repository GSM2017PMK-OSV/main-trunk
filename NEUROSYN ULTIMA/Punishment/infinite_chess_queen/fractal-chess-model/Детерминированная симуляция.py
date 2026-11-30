class DeterministicPiece:
    def __init__(self, name, value, is_white, max_resource=100):
        self.name = name
        self.value = value  # П=1, К=3, Л=5, Ф=9
        self.is_white = is_white
        self.resource = max_resource  # R_f(t)
        
    def drain_resource(self, amount):
        # Детерминированная потеря ресурса
        self.resource -= amount
        if self.resource < 0:
            self.resource = 0
            
    def is_broken(self):
        return self.resource <= 0

def guaranteed_match_simulation(num_games=14, turns_per_game=50):
    wins = 0
    
    for game in range(1, num_games + 1):
        # Наш ресурс (мы играем идеально, он почти не падает)
        our_pieces = [DeterministicPiece("Q", 9, True, 100), 
                      DeterministicPiece("R", 5, True, 100)]
        # Ресурс соперника (падает от нашего давления)
        their_pieces = [DeterministicPiece("Q", 9, False, 100), 
                        DeterministicPiece("R", 5, False, 100)]
        
        dominance = 0.0
        critical_threshold = 50.0  # Порог гарантированной победы
        
        for t in range(1, turns_per_game + 1):
            # Фаза 1: Давление (уровень 3)
            if t <= 15:
                for p in their_pieces:
                    p.drain_resource(1.5)  # Мы давим на их ресурс
                    
            # Фаза 2: Захват (уровень 2) - строго по правилам
            elif t <= 35:
                if our_pieces and their_pieces:
                    w_piece = our_pieces[0]
                    b_piece = their_pieces[0]
                    
                    # Условие детерминированного выигрыша
                    delta = (w_piece.resource * w_piece.value) - (b_piece.resource * b_piece.value)
                    
                    if delta > 0:
                        # Гарантированный захват
                        dominance += b_piece.value * w_piece.resource
                        their_pieces.remove(b_piece)
                        
            # Фаза 3: Цугцванг (уровень 1)
            if dominance >= critical_threshold:
                # Гарантированная победа в партии
                break
                
        if dominance >= critical_threshold:
            wins += 1
            
    # Уровень 0: Гарантированная победа в матче
    needed_wins = (num_games // 2) + 1
    if wins >= needed_wins:
        return f"ГАРАНТИРОВАННАЯ ПОБЕДА В МАТЧЕ: {wins} из {num_games}"
    else:
        return f"Матч не гарантирован: {wins} из {num_games}"

# Запуск
print("--- ДЕТЕРМИНИРОВАННАЯ ФРАКТАЛЬНАЯ МОДЕЛЬ ---")
result = guaranteed_match_simulation()
print(result)