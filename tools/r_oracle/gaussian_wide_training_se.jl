# Run after gaussian_wide_training_se.R. Pass the CSV and R fixture prefixes.
using DelimitedFiles, GLLVModels, Test

input, references... = ARGS
data = reverse(readdlm(input, ',', Float64; skipstart = 1); dims = 1)
id = Int.(data[:, 1])
y = Matrix{Union{Missing,Float64}}(data[:, 2:4])
y[id .== 4, :] .= missing
y[id .== 7, 2] .= missing
wide = (; id, a = y[:, 1], b = y[:, 2], c = y[:, 3])

@testset "Wide Gaussian training Wald SE against pinned R" begin
    for rank in 0:1, policy in ("include", "drop")
        formula = rank == 0 ? :(responses(a, b, c) ~ 1) :
            :(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false))
        fit = gllvm(formula, wide; unit = :id, missing = miss_control(response = policy))
        @test fit.fit.converged
        @test nobs(fit) == 176
        conditional = predict(fit; se_fit = true, format = :r_table)
        fixed = predict(fit; var"se.fit" = true, format = :r_table, re_form = :zero)
        @test propertynames(conditional) == (:id, :trait, :est, Symbol("se.fit"))
        @test conditional.var"se.fit" == fixed.var"se.fit"
        @test fitted(fit; se_fit = true, format = :r_table) == conditional
        @test predict(fit; type = :link, se_fit = true, format = :r_table) == conditional
        @test length(conditional.est) == (policy == "include" ? 180 : 176)
        @test count(==(4), conditional.id) == (policy == "include" ? 3 : 0)
        @test conditional.est[conditional.id .== 4] ≈ fixed.est[fixed.id .== 4]
        @test_throws ArgumentError predict(fit; se_fit = true, newdata = (id = [4], response = ["b"]))
        @test_throws ArgumentError predict(fit; se_fit = true, var"se.fit" = false)
        @test_throws ArgumentError predict(fit; se_fit = true, format = :r_vector)
        matrices = predict(fit; se_fit = true)
        @test size(matrices.est) == size(matrices.se_fit) == (3, 60)
        @test matrices.est ≈ predict(fit)
        labelled = predict(fit; se_fit = true, format = :r_matrix)
        @test labelled.se_fit["b", "4"] == matrices.se_fit[2, findfirst(==(4), wide.id)]
        native = predict(fit; format = :r_table)
        @test propertynames(native) == (:trait, :unit, :est)
        @test length(native.est) == 180
        for prefix in references
            ref = readdlm("$prefix-$rank-$policy.tsv", '\t', Any; skipstart = 1)
            @test conditional.id == fixed.id == ref[:, 1]
            @test conditional.trait == fixed.trait == ref[:, 2]
            @test all(isapprox.(conditional.est, ref[:, 3]; atol = 1e-4, rtol = 1e-4))
            @test all(isapprox.(fixed.est, ref[:, 4]; atol = 1e-4, rtol = 1e-4))
            gap = maximum(abs.(conditional.var"se.fit" .- ref[:, 5]))
            @info "Wide Gaussian training error gap" rank policy prefix gap
            @test all(isapprox.(conditional.var"se.fit", ref[:, 5]; atol = 1e-5, rtol = 1e-5))
        end
    end
end
