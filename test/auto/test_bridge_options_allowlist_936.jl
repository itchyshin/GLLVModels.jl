using GLLVModels, Test, Random, LinearAlgebra

# Refs #936: each bridge_fit route rejects unknown options keys with a route tag.

function _boa936_argerror_msg(thrown)
    ex = thrown isa ArgumentError ? thrown :
         (hasproperty(thrown, :value) ? thrown.value : thrown)
    ex isa ArgumentError || rethrow()
    return sprint(showerror, ex)
end

function _boa936_gaussian_ord_source(n::Integer)
    C = Matrix{Float64}(I, n, n)
    return Dict{String, Any}(
        "name" => "ord", "covariance" => C, "groups" => collect(1:n),
        "mode" => "latent", "rank" => 1, "unique" => false, "common" => false)
end

@testset "bridge_fit per-route options allow-list (#936)" begin
    Random.seed!(936)
    Y = randn(4, 24)
    Yc = rand(0:4, 4, 24)

    @testset "one-part poisson rejects stray keys" begin
        base = bridge_fit(; y = Float64.(Yc), family = "poisson", d = 1,
            options = Dict("ci_method" => "none"))
        @test base.converged
        err = @test_throws ArgumentError bridge_fit(; y = Float64.(Yc),
            family = "poisson", d = 1,
            options = Dict("ci_method" => "none", "row_eff" => "fixed"))
        @test occursin("one-part poisson", _boa936_argerror_msg(err.value))
        @test occursin("row_eff", _boa936_argerror_msg(err.value))
        err2 = @test_throws ArgumentError bridge_fit(; y = Float64.(Yc),
            family = "poisson", d = 1, options = Dict("reml" => true))
        @test occursin("reml", _boa936_argerror_msg(err2.value))
    end

    @testset "one-part gaussian REML route keeps reml" begin
        br = bridge_fit(; y = Y, family = "gaussian", d = 1,
            options = Dict("reml" => true))
        @test br.model == "gaussian_reml_rr"
        @test_throws ArgumentError bridge_fit(; y = Y, family = "gaussian", d = 1,
            options = Dict("reml" => true, "phylo_model" => "diagnostic"))
    end

    @testset "mixed-family rejects unlisted CI extras" begin
        fam = ["gaussian", "poisson", "binomial"]
        Ymix = [
            0.2 0.4 -0.1 0.3 0.5 -0.2 0.1 0.6
            1.0 3.0 2.0 4.0 1.0 2.0 5.0 3.0
            0.0 1.0 1.0 0.0 1.0 0.0 1.0 1.0
        ]
        br = bridge_fit(; y = Ymix, family = fam, d = 1,
            options = Dict("ci_method" => "wald"))
        @test br.model == "mixed_rr"
        @test_throws ArgumentError bridge_fit(; y = Ymix, family = fam, d = 1,
            options = Dict("ci_method" => "wald", "ci_nboot" => 50))
    end

    @testset "gaussian sources rejects unknown keys" begin
        n = size(Y, 2)
        spec = _boa936_gaussian_ord_source(n)
        br = bridge_fit(; y = Y, family = "gaussian", d = 1, sources = [spec],
            options = Dict("ci_method" => "none", "iterations" => 200))
        @test isfinite(br.loglik)
        @test_throws ArgumentError bridge_fit(; y = Y, family = "gaussian", d = 1,
            sources = [spec],
            options = Dict("ci_method" => "none", "reml" => false))
    end

    @testset "phylo diagnostic allows only phylo_model" begin
        pp = PrecisionPhy(augmented_phy(
            "(((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1):0.1,((E:0.1,F:0.1):0.1,(G:0.1,H:0.1):0.1):0.1);");
            correlation = false)
        yv = randn(pp.n_leaves)
        br = bridge_fit(; y = yv, family = "gaussian", phylo = pp,
            options = Dict("phylo_model" => "diagnostic"))
        @test br.diagnostic_only
        @test_throws ArgumentError bridge_fit(; y = yv, phylo = pp,
            options = Dict("ci_method" => "none"))
    end
end

# Every `options` payload the R package sends (gllvmTMB `gllvm_julia_fit()`,
# R/julia-bridge.R): the four CI keys when `ci_method != "none"`, `coef_fixed`
# when `X` has fixed columns, and nothing otherwise. JuliaCall passes a named
# list with Symbol keys.
@testset "bridge_fit accepts every option gllvmTMB sends (#936)" begin
    Random.seed!(1341)
    p, n = 4, 40
    z = randn(1, n)
    Y = [0.9, 0.7, -0.8, 0.6] * z .+ 0.5 .* randn(p, n)
    Yc = Float64.(rand(0:5, p, n))
    Yb = Float64.(rand(0:1, p, n))
    ci(method) = Dict{Symbol,Any}(:ci_method => method, :ci_level => 0.9,
        :ci_nboot => 2, :ci_seed => 7)

    for (family, y) in (("gaussian", Y), ("poisson", Yc), ("binomial", Yb))
        for method in ("wald", "profile", "bootstrap")
            br = bridge_fit(; y = y, family = family, d = 1, options = ci(method))
            @test isfinite(br.loglik)
        end
    end

    @testset "masked one-part with CI" begin
        M = trues(p, n)
        M[1, 1] = false
        br = bridge_fit(; y = Yc, family = "poisson", d = 1, mask = M,
            options = ci("wald"))
        @test isfinite(br.loglik)
    end

    @testset "fixed-effect X with coef_fixed, with and without CI" begin
        X = zeros(p, n, 2)
        X[:, :, 1] .= reshape(randn(n), 1, n)
        X[:, :, 2] .= reshape(randn(n), 1, n)
        fixed = Dict{Symbol,Any}(Symbol("2") => 0.0)
        for (family, y) in (("gaussian", Y), ("poisson", Yc))
            br = bridge_fit(; y = y, family = family, d = 1, X = X,
                options = Dict{Symbol,Any}(:coef_fixed => fixed))
            @test isfinite(br.loglik)
            br = bridge_fit(; y = y, family = family, d = 1, X = X,
                options = merge(ci("wald"), Dict{Symbol,Any}(:coef_fixed => fixed)))
            @test isfinite(br.loglik)
        end
    end

    @testset "predictor-informed X_lv with Wald CI" begin
        br = bridge_fit(; y = Y, family = "gaussian", d = 1,
            X_lv = reshape(randn(n), n, 1), options = ci("wald"))
        @test isfinite(br.loglik)
    end
end
