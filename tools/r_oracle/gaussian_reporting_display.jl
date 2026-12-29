using DelimitedFiles, GLLVModels, Test

input, out = ARGS
raw = readdlm(input, ',', Float64; skipstart = 1)
data = (; id = Int.(raw[:, 1]), a = raw[:, 2], b = raw[:, 3], c = raw[:, 4])
low = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)), data; unit = :id)
high = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 2, unique = false)), data; unit = :id)
@testset "Printed Gaussian reports retain the fitted context" begin
    r = read(joinpath(out, "summary-r.txt"), String)
    j = sprint(show, MIME"text/plain"(), summary(low))
    @test occursin("Traits = 3", r) && occursin("p=3", j)
    @test occursin("ML log L =", r) && occursin("estimator: ML", j) && occursin("logLik:", j)
    @test occursin("convergence = 0", r) && occursin("converged: true", j)
    @test occursin("Fixed effects:", r) && occursin("fixef: 3 coefficient(s)", j)
    write(joinpath(out, "summary-julia.txt"), j)

    r = read(joinpath(out, "anova-r.txt"), String)
    j = sprint(show, MIME"text/plain"(), anova(low, high))
    for label in ("Likelihood-ratio comparison", "Model 1", "Model 2", "p.value",
                  "chibar (q=2)", "Notes:", "APPROXIMATION")
        @test occursin(label, r) && occursin(label, j)
    end
    write(joinpath(out, "anova-julia.txt"), j)
end
