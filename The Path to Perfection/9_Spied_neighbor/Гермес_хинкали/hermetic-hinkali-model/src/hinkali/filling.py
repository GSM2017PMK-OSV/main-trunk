"""Начинка: баланс мясо/лук, вода, полярность."""


class Filling:
    def __init__(self, beef_g=300, pork_g=300, onion_g=200, water_ml=100):
        self.beef = beef_g
        self.pork = pork_g
        self.onion = onion_g
        self.water = water_ml

    def lambda_meat_onion(self) -> float:
        return (self.beef + self.pork) / self.onion

    def total_meat(self) -> float:
        return self.beef + self.pork

    def water_ratio(self, m_f: float) -> float:
        return self.water / m_f
