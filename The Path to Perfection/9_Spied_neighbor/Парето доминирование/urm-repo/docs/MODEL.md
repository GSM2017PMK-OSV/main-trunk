# Формальная модель URM

\[
\mathcal{URM}=
(\Theta,A,K,E,U,O,H,S,b,P,\Pi,L,Q,G,R,C,T,B,E_{\max},\varepsilon,\gamma,W,\mathcal{R})
\]

## Убеждения

\[
b_t(\theta)=P(\theta\mid H_t)
\]

\[
b_t(\theta)\ge0,\qquad\sum_{\theta}b_t(\theta)=1.
\]

## Байесовское обновление

\[
b_{t+1}(\theta)=
\alpha_k
\frac{P(o_k\mid\theta)b_t(\theta)}
{\sum_{\theta'}P(o_k\mid\theta')b_t(\theta')}
+
(1-\alpha_k)b_t(\theta).
\]

## Ценность информации

\[
\operatorname{EVI}_k(t)=R_t-\mathbb{E}_{o_k}[R_{t+1}(o_k)].
\]

Источник используется, если:

\[
\operatorname{EVI}_k(t)>C_k^{\mathrm{full}}(t).
\]

## Ограничения

\[
T\le T_{\max},\quad C\le B_{\max},\quad E\le E_{\max}.
\]

\[
Q\ge Q_{\min},\qquad P_{\mathrm{crit}}\le\varepsilon_{\mathrm{crit}}.
\]

## Парето

\[
F(x_1)\prec F(x_2)
\iff
\forall i:F_i(x_1)\le F_i(x_2)
\land
\exists j:F_j(x_1)<F_j(x_2).
\]

## Самообновление

\[
M_{t+1}=\mathcal{R}(M_t,q_t,o_t,v_t,\operatorname{err}_t).
\]

Модель полна относительно аксиом, наблюдений, ограничений и правила самообновления, но не относительно всей реальности.
