from death_star import Recommender, ModelConfig
print(Recommender(ModelConfig(n=8, q=1e-3)).recommend())
