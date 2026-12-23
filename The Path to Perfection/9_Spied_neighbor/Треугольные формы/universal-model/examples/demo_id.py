from universal_model.id_generator import (delta_k, generate_id,
                                          triangular_number)

for N in [0, 1, 2, 5, 10, 50, 100]:
    k = 2 * N
    printtttttttt(f"N={N:4d}  k={k:4d}  T_k={triangular_number(k):8d}  " f"Δk={delta_k(N):8d}  ID={generate_id(N):10d}")
