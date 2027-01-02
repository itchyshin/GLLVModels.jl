using GLLVModels
using Test

# Issue #2292: post-fit docstrings document Julia vs gllvmTMB defaults (docs only).

function _issue2292_sym_doc(sym::Symbol)
    return string(@doc getfield(GLLVModels, sym))
end

function _issue2292_src(path::AbstractString)
    return read(joinpath(@__DIR__, "..", "..", path), String)
end

const _ISSUE2292_DIFFERS = "Differs from gllvmTMB"

@testset "issue #2292: post-fit default-diff docstrings" begin
    postfit = _issue2292_src("src/postfit.jl")

    @testset "predict default scale" begin
        @test occursin(_ISSUE2292_DIFFERS, postfit)
        @test occursin("predict(fit::GllvmFit", postfit)
        @test occursin("type = :response", postfit)
        @test occursin("type = \"link\"", postfit)
        @test occursin("predict(fit::PoissonFit", postfit)
    end

    @testset "default rotation (getLoadings / getLV / rotation)" begin
        for needle in ("getLoadings(fit", "getLV(fit::GllvmFit", "rotation(fit)")
            @test occursin(needle, postfit)
            rng = findfirst(needle, postfit)
            start = first(rng)
            chunk = postfit[start:min(end, start + 2500)]
            @test occursin(_ISSUE2292_DIFFERS, chunk)
            @test occursin("rotate = true", chunk)
            @test occursin("rotate = \"none\"", chunk)
        end
        extractors = _issue2292_src("src/extractors.jl")
        @test occursin("extract_loadings(fit", extractors)
        load_start = first(findfirst("extract_loadings(fit", extractors))
        load_chunk = extractors[load_start:end]
        @test occursin(_ISSUE2292_DIFFERS, load_chunk)
    end

    @testset "extract_correlations level default" begin
        extractors = _issue2292_src("src/extractors.jl")
        rng = findfirst("extract_correlations(fit::GllvmFit", extractors)
        @test rng !== nothing
        start = first(rng)
        chunk = extractors[start:min(end, start + 3500)]
        @test occursin(_ISSUE2292_DIFFERS, chunk)
        @test occursin("level = :unit", chunk)
        @test occursin("tier = \"all\"", chunk)
    end

    @testset "simulate n vs nsim" begin
        sim = _issue2292_src("src/simulate_fit.jl")
        gauss = _issue2292_src("src/families/aghq_gaussian_fit.jl")
        @test occursin(_ISSUE2292_DIFFERS, sim)
        @test occursin("nsim", sim)
        @test occursin("p×n", sim)
        @test occursin(_ISSUE2292_DIFFERS, gauss)
        @test occursin("simulate(fit::GllvmFit, n", gauss)
    end

    @testset "confint method and bootstrap count" begin
        confint_src = _issue2292_src("src/confint.jl")
        rng = findfirst("Confidence intervals for the parameters of a fitted Gaussian GLLVM", confint_src)
        @test rng !== nothing
        start = first(rng)
        chunk = confint_src[start:min(end, start + 5500)]
        @test occursin(_ISSUE2292_DIFFERS, chunk)
        @test occursin("method = :wald", chunk)
        @test occursin("n_boot = 200", chunk)
        @test occursin("nsim = 500", chunk)
        @test !occursin("refused by name\nrather than ignored", chunk)
    end

    @testset "extract_latent_scores vs extract_ordination" begin
        doc = _issue2292_src("src/extract_latent_scores.jl")
        @test !occursin("ordination() always evaluates", doc)
        @test occursin("forwards other keywords", doc)
    end
end