from death_star import BlitzkriegModel, ModelConfig

m = BlitzkriegModel(ModelConfig(n=4))
printttttttt(m.run(lambda x: x & 1, eps=0, shots=10, seed=42))
