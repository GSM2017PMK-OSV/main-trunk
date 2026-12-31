# Модель

## Пространство состояний
\(X(t)=\{(n_i,e_i,p_i,h_i,\sigma_i)\}_{i\in A\cup\{N\}}\)

## Ядро
- \(\dot n_i = r_i n_i(1-n_i/K_i) - \sum_j \alpha_{ij}\phi_{ij} n_i n_j + \sum_j \beta_{ij}\psi_{ij} n_i n_j\)
- \(\dot e_i = \gamma_i \sum_j \beta_{ij}\psi_{ij} n_j - \delta_i e_i - \lambda_i\sum_j \alpha_{ij}\phi_{ij} n_j\)
- \(dp_i = [\mu_i(\sum_j \alpha_{ij}\phi_{ij} n_j - p_i)-\nu_i p_i]dt + \chi_i p_i(1-p_i)dW_i\)
- \(\Pr(h_i=z)=\mathrm{softmax}_z(U_i(z))\)
- \(\sigma_i^*=\arg\max \mathbb{E}\,u_i(\sigma_i,\sigma_{-i}^*)\)
- \(D_i=n_i\bar e_i/(\bar p_i+\varepsilon)\)

## Доступность
\(\phi_{ij}=\exp(-d(h_i,h_j)^2/2\sigma^2)(1-p_j)\)

## Слои
- Детерминированный: n, e, p (дрейф).
- Стохастический: шум в p (Ито).
- Игровой: стратегия C/D модулирует alpha/beta.
- Новичок: возмущение параметров; прогноз — (I_N, h_N*, sgn λ_max, σ_N*).
