markdown
# Plasma Arc Rotation — MHD Model

Строгая математическая модель вращения плазменной дуги в поле тороидального постоянного магнита на основе магнитной гидродинамики (МГД).

## Физика

Плазменный шнур (дуга) с током \(I\) в магнитном поле \(\mathbf{B}(\mathbf{r})\) испытывает силу Лоренца:

\[
\mathbf{F} = I \oint_\Gamma d\boldsymbol{\ell} \times \mathbf{B}
\]

Азимутальная компонента этой силы заставляет дугу вращаться вокруг оси магнита:

\[
(\mathbf{J}\times\mathbf{B})_\varphi = J_z B_r - J_r B_z
\]

Установившаяся угловая скорость определяется балансом электромагнитного момента и диссипации:

\[
J_d \dot\omega = M_z - M_{\text{drag}}(\omega)
\]

## Установка

```bash
git clone https://github.com/USER/plasma-arc-rotation.git
cd plasma-arc-rotation
pip install -e .
