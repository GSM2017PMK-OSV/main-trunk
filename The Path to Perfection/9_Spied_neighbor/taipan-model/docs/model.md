# Модель

Состояние: A, V, P, F, M, L.
Доза D задаёт три концентрации:
C_T = alpha_T D e^{-lambda_T t}
C_E = alpha_E D e^{-lambda_E t}
C_H = alpha_H D e^{-lambda_H t}

Нейроблок:
V = exp(-(k_V alpha_T D / lambda_T)(1 - e^{-lambda_T t}))
A = A0 V
theta_A = (A/K_A)/(1 + A/K_A + C_T/K_T)

Коагулопатия:
dP/dt = -k_cat C_E P / (K_m + P)
Th = P0 - P
dF/dt = -k_F Th F

Тканевой блок:
M = exp(-(k_M alpha_H D / lambda_H)(1 - e^{-lambda_H t}))
L = exp(-(k_L alpha_H D / lambda_H)(1 - e^{-lambda_H t}))

Смерть: min{t: theta_A<theta_crit или F<F_crit или M<M_crit}
Число смертельных доз: N = D / lethal_dose_human_mg
