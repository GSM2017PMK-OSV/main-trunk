using Test
include("../src/ThermalRadiation.jl")
using .ThermalRadiation

@testset "ThermalRadiation.jl" begin
    @testset "B_nu" begin
        @test B_nu(0.0, 5778.0) == 0.0
        @test B_nu(1e14, 5778.0) > 0
        nu = [1e12, 1e13, 1e14]
        result = B_nu(nu, 5778.0)
        @test length(result) == 3
        @test all(result .> 0)
    end

    @testset "B_lambda" begin
        @test B_lambda(5e-7, 5778.0) > 0
        lam = [1e-7, 5e-7, 1e-6]
        result = B_lambda(lam, 5778.0)
        @test length(result) == 3
    end

    @testset "Wien shift" begin
        @test isapprox(wien_shift(5778.0), 5.014e-7, rtol=1e-3)
    end

    @testset "Stefan-Boltzmann" begin
        @test isapprox(stefan_boltzmann(5778.0), 6.32e7, rtol=1e-2)
    end

    @testset "Rayleigh-Jeans" begin
        @test rayleigh_jeans(1e9, 300.0) > 0
        nu = [1e9, 1e10, 1e11]
        @test length(rayleigh_jeans(nu, 300.0)) == 3
    end
end
