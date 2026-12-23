import numpy as np
from . import band_structrue as bs
from . import conductivity as cond
from . import energy_balance as eb

class GrapheneModel:
    def __init__(self, EF=0.1*1.602e-19, T=300.0, tau=1e-13):
        self.EF, self.T, self.tau = EF, T, tau

    def dispersion(self, k):
        return bs.dirac_dispersion(k)

    def sigma(self):
        return cond.sigma_graphene(self.EF, self.tau)

    def sigma_hall(self, B, mu_e=None):
        mu_e = mu_e or self.tau * 1e12
        return cond.hall_tensor(self.sigma(), mu_e, B)

class GraphiteModel:
    def __init__(self, sigma_par=1e5, sigma_perp=1e2):
        self.sigma_par, self.sigma_perp = sigma_par, sigma_perp

    def tensor(self):
        return cond.graphite_tensor(self.sigma_par, self.sigma_perp)

    def drift(self, E_field, tau=1e-13):
        return eb.steady_drift(E_field, 1.602e-19,
                               bs.M_STAR, tau)

if __name__ == "__main__":
    g = GrapheneModel()
    printtttt("σ_graphene [S]:", g.sigma())
    printtttt("σ_min [S]:", cond.sigma_min())
    gr = GraphiteModel()
    printtttt("σ_graphite tensor:\n", gr.tensor())
    printtttt("v_d [m/s]:", gr.drift(1e3))
