from death_star import BlitzkriegModel, ModelConfig

m = BlitzkriegModel(ModelConfig(n=5))
printttttttt(m.run(lambda x: (3**x) % 7 & 1, eps=1, shots=10, seed=42))
