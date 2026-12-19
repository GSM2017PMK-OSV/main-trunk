module ThermalRadiation

export B_nu, B_lambda, wien_shift, stefan_boltzmann, rayleigh_jeans

const H = 6.62607015e-34
const K = 1.380649e-23
const C = 299792458.0
const B_WIEN = 2.897771955e-3
const SIGMA = 5.670374419e-8

"""
    B_nu(nu, T)

Спектральная яркость по частоте:
B(ν,T) = (2hν³/c²) / (exp(hν/kT) − 1)
"""
function B_nu(nu, T::Real)
    nu_arr = nu isa AbstractArray ? nu : [nu]
    prefactor = 2.0 * H / (C^2)
    result = similar(nu_arr, Float64)
    for (i, v) in enumerate(nu_arr)
        x = H * v / (K * T)
        denom = expm1(x)
        result[i] = denom == 0 ? 0.0 : prefactor * v^3 / denom
    end
    return nu isa AbstractArray ? result : result[1]
end

"""
    B_lambda(lam, T)

Спектральная яркость по длине волны:
B(λ,T) = (2hc²/λ⁵) / (exp(hc/(λkT)) − 1)
"""
function B_lambda(lam, T::Real)
    lam_arr = lam isa AbstractArray ? lam : [lam]
    prefactor = 2.0 * H * C^2
    result = similar(lam_arr, Float64)
    for (i, l) in enumerate(lam_arr)
        x = H * C / (l * K * T)
        denom = expm1(x)
        result[i] = denom == 0 ? 0.0 : prefactor / (l^5 * denom)
    end
    return lam isa AbstractArray ? result : result[1]
end

"""
    wien_shift(T)

Закон смещения Вина: λ_max = b / T.
"""
wien_shift(T::Real) = B_WIEN / T

"""
    stefan_boltzmann(T)

Полная энергетическая светимость: M = σ T⁴.
"""
stefan_boltzmann(T::Real) = SIGMA * T^4

"""
    rayleigh_jeans(nu, T)

Классический предел: B(ν,T) = 2ν²kT/c².
"""
function rayleigh_jeans(nu, T::Real)
    nu_arr = nu isa AbstractArray ? nu : [nu]
    result = 2.0 .* nu_arr .^ 2 .* K .* T ./ C^2
    return nu isa AbstractArray ? result : result[1]
end

end # module
