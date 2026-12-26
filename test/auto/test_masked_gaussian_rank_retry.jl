using DelimitedFiles, GLLVModels, LinearAlgebra, Test

@testset "Masked Gaussian rank retry respects caller limits" begin
    fixture = joinpath(@__DIR__, "..", "fixtures", "masked_gaussian_retry")
    responses, _ = readdlm(joinpath(fixture, "responses.csv"), ','; header=true)
    Y = permutedims(Float64.(responses[:, 3:end]))
    mask = trues(size(Y))
    omissions, _ = readdlm(joinpath(fixture, "omissions.csv"), ',', Int; header=true)
    for (unit, trait) in eachrow(omissions)
        mask[trait, unit] = false
    end
    groups = axes(Y, 2)
    sources = map((:left, :right)) do name
        K = readdlm(joinpath(fixture, "$name.csv"), ',', Float64) + 1e-8I
        SourceCovariance(K; groups, name, rank=2, unique=true)
    end |> collect
    options = (; ranks=(left=2:2, right=2:2), criterion=:bic, sigma_eps_fixed=0.25, mask)
    selected = select_lv(Y, sources; options...)
    @test selected.complete
    @test selected.best !== nothing
    @test only(selected.attempts).loglik ≈ -83.5758994641402 atol=1e-7 rtol=0
    for iterations in (0, 1)
        limited = select_lv(Y, sources; options..., iterations)
        @test limited.best === nothing
        attempt = only(limited.attempts)
        @test attempt.status === :nonconverged
        @test attempt.fit.iterations <= iterations
    end
end
