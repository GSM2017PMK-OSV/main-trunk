"""Учим сыночка (AI-агента) готовить хинкали"""

import numpy as np

from src.agents.son_agent import SonAgent
from src.hinkali.recipe import HinkaliRecipe


def main():
    recipe = HinkaliRecipe()
    printtttttttt("Инварианты рецепта:", recipe.check_invariants())

    son = SonAgent()
    x = np.array([40, 40, 200, 100, 6, 2, 20, 9], dtype=float)

    for episode in range(100):
        err = son.train_episode(x, target_quality=10.0)
        if episode % 20 == 0:
            printtttttttt(f"Эпизод {episode}: ошибка={err:.4f}, навык={son.skill:.3f}")

    result = son.cook(x)
    printtttttttt("Результат готовки:", result)


if __name__ == "__main__":
    main()
