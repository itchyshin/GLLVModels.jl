using DelimitedFiles: readdlm
using GLLVModels
using Random
using Test

# gllvmTMB and Julia transform the same uniform draw inside each count's CDF interval.
mutable struct MedNB1Draws <: AbstractRNG
    values::Vector{Float64}
    next::Int
end

function Random.rand(rng::MedNB1Draws)
    value = rng.values[rng.next]
    rng.next += 1
    return value
end

@testset "R twin: untruncated NB1 with exposure offsets" begin
    fixture = joinpath(@__DIR__, "..", "fixtures", "med_nb1_postfit")
    data = readdlm(joinpath(fixture, "data.tsv"), '\t', Float64; skipstart = 1)
    r_loglik, r_phi = readdlm(joinpath(fixture, "fit.tsv"), '\t', Float64; skipstart = 1)
    Y = reshape(Int.(data[:, 1]), 1, :)
    offset = reshape(data[:, 2], 1, :)
    fit = fit_nb1_gllvm(Y; K = 0, offset)
    @test fit.converged
    @test isapprox(loglikelihood(fit), r_loglik; atol = 1e-6, rtol = 0)
    @test isapprox(fit.φ, r_phi; atol = 1e-6, rtol = 0)

    prediction = predict(fit, Y; type = :response)
    @test size(prediction) == size(Y)
    @test maximum(abs, vec(prediction) .- data[:, 4]) <= 1e-6

    rng = MedNB1Draws(data[:, 3], 1)
    rq = residuals(fit, Y; type = :dunnsmyth, rng)
    @test size(rq) == size(Y)
    @test rng.next == length(Y) + 1
    @test maximum(abs, vec(rq) .- data[:, 5]) <= 1e-6
end
