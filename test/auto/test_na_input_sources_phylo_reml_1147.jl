using Test, GLLVModels, Random, LinearAlgebra

# Coverage for #1147 (sources / phylo_latent / reml NA refusal).
# `fit_gaussian_sources`, `fit_phylo_latent_gllvm` and `fit_gaussian_reml` used to stop with a
# MethodError on `Union{Missing,T}` (the first two at dispatch; reml on a Union eltype with
# nothing missing). Missing/NaN is now an ArgumentError naming the fitter and the first cell;
# a Union eltype with nothing missing fits like the plain matrix (#1147).
@testset "NA input on sources, phylo_latent and reml (#1147)" begin
    rng = MersenneTwister(1147)
    p, n = 4, 8
    Y = 0.8 .* randn(rng, p, 1) * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    Xc = randn(rng, p, n, 1)
    ng = 4
    A = randn(rng, ng, ng)
    C = A * A' ./ ng + I
    unit = repeat(1:ng, inner = n ÷ ng)
    src = [SourceCovariance(C; groups = unit, name = :a, mode = :indep, common = true)]
    newick = "(((s1:2,s2:2):1,(s3:1,s4:1):2):1,((s5:1.5,s6:1.5):1,(s7:1,s8:1):1.5):1.5);"
    tips = ["s$i" for i in 1:8]

    U(M) = Matrix{Union{Missing,eltype(M)}}(M)
    function M1(M)
        Z = U(M)
        Z[1, 2] = missing
        Z
    end
    thrown(f) = try
        f()
        nothing
    catch e
        e
    end
    typed(e, name) = e isa ArgumentError && occursin(name, e.msg) &&
        occursin("(row, column) = (1, 2)", e.msg) && occursin("`missing`", e.msg)

    cases = (
        ("fit_gaussian_sources",
            y -> fit_gaussian_sources(y; sources = src, sigma_eps_fixed = 0.4, iterations = 0),
            f -> f.loglik),
        ("fit_phylo_latent_gllvm",
            y -> fit_phylo_latent_gllvm(y, tips; d = 1, tree = newick, iterations = 0),
            f -> f.loglik),
        ("fit_gaussian_reml",
            y -> fit_gaussian_reml(y, Xc; K = 1, iterations = 0),
            f -> f.reml_loglik),
    )

    for (name, call, ll) in cases
        @testset "$name" begin
            e = thrown(() -> call(M1(Y)))
            @test typed(e, name)
            @test !(e isa MethodError)
            base = call(Y)
            Zu = U(Y)
            @test eltype(Zu) === Union{Missing,Float64} && !any(ismissing, Zu)
            got = call(Zu)
            @test ll(got) == ll(base)
            @test isfinite(ll(base))
            @test Zu isa Matrix{Union{Missing,Float64}}
            Yn = copy(Y)
            Yn[1, 2] = NaN
            en = thrown(() -> call(Yn))
            @test en isa ArgumentError && occursin("NaN", en.msg) &&
                occursin("(row, column) = (1, 2)", en.msg)
            @test !(en isa MethodError)
        end
    end
end
