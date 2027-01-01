# refs #1049 — interrupt-rethrow on bare `catch` in source_fit, destination_b_postfit,
# grouped_nongaussian_postfit (slice 2025-12-25).
using Test
using GLLVModels
using LinearAlgebra
using SparseArrays

const _I1049 = GLLVModels

struct _Issue1049InterruptReal <: Real end
Base.isfinite(::_Issue1049InterruptReal) = true
Base.:>(::_Issue1049InterruptReal, ::Real) = true
Base.:<(::Real, ::_Issue1049InterruptReal) = true
Base.Float64(::_Issue1049InterruptReal) = throw(InterruptException())
Base.convert(::Type{Float64}, ::_Issue1049InterruptReal) = throw(InterruptException())

struct _Issue1049BadReal <: Real end
Base.isfinite(::_Issue1049BadReal) = true
Base.:>(::_Issue1049BadReal, ::Real) = true
Base.:<(::Real, ::_Issue1049BadReal) = true
Base.Float64(::_Issue1049BadReal) = throw(ErrorException("_Issue1049BadReal"))
Base.convert(::Type{Float64}, ::_Issue1049BadReal) = throw(ErrorException("_Issue1049BadReal"))

function _Issue1049_dest_fit()
    return (beta = [0.0, 0.0], response_shape = (2, 3))
end

function _Issue1049_gnp_fit(kind::Symbol)
    p, n = 2, 3
    D = zeros(p * n, p)
    for observation in 1:n, trait in 1:p
        D[(observation - 1) * p + trait, trait] = 1.0
    end
    beta = [log(2.0), log(3.0)]
    term = GroupingTerm(:unit; mode = :indep)
    trials = [5.0 10.0 2.0; 4.0 3.0 6.0]
    response = [1.0 2.0 1.0; 2.0 1.0 4.0]
    family, dispersion = if kind === :poisson
        _I1049.Poisson(), nothing
    elseif kind === :binomial
        _I1049.Binomial(), nothing
    else
        error("unsupported fixture kind")
    end
    parameters = [beta; log(0.5); log(0.6)]
    labels = ["trait1", "trait2", "unit.log_sd[1]", "unit.log_sd[2]"]
    return GroupedNonGaussianFit(beta, family, dispersion, [Matrix(Diagonal([0.25, 0.36]))],
        [term], parameters, -12.5, true, 1e-8, 0.25, true, 7, :converged, D,
        Union{String, Symbol}["trait1", "trait2"], labels, (p, n), response, trials,
        [sparse(collect(1:n), collect(1:n), ones(n), n, n)], kind, :none, :ok)
end

const _ISSUE_1049_FILES = [
    "source_fit.jl",
    "destination_b_postfit.jl",
    "grouped_nongaussian_postfit.jl",
]

@testset "issue 1049 bare-catch slice (refs #1049)" begin
    @testset "behavioural interrupt rethrow" begin
        @test_throws InterruptException _I1049._source_fixed_sigma(_Issue1049InterruptReal())
        @test_throws ArgumentError _I1049._source_fixed_sigma(_Issue1049BadReal())

        bad_X = fill(_Issue1049BadReal(), 4, 2)
        int_X = fill(_Issue1049InterruptReal(), 4, 2)
        @test_throws InterruptException _I1049._source_mean_design(int_X, 2, 2)
        @test_throws ArgumentError _I1049._source_mean_design(bad_X, 2, 2)

        fit_d = _Issue1049_dest_fit()
        good_d = [1.0 0.0; 0.0 1.0; 1.0 0.0; 0.0 1.0]
        @test_throws InterruptException _I1049._destination_b_prediction_design(
            fit_d, fill(_Issue1049InterruptReal(), 4, 2))
        @test_throws ArgumentError _I1049._destination_b_prediction_design(
            fit_d, fill(_Issue1049BadReal(), 4, 2))
        @test size(_I1049._destination_b_prediction_design(fit_d, good_d)) == (4, 2)

        fit_g = _Issue1049_gnp_fit(:poisson)
        @test_throws InterruptException _I1049._grouped_nongaussian_prediction_design(
            fit_g, fill(_Issue1049InterruptReal(), 6, 2))
        @test_throws ArgumentError _I1049._grouped_nongaussian_prediction_design(
            fit_g, fill(_Issue1049BadReal(), 6, 2))

        fit_b = _Issue1049_gnp_fit(:binomial)
        @test_throws InterruptException _I1049._grouped_nongaussian_prediction_trials(
            fit_b, fill(_Issue1049InterruptReal(), 2, 3), 3; require_explicit = true)
        @test_throws ArgumentError _I1049._grouped_nongaussian_prediction_trials(
            fit_b, fill(_Issue1049BadReal(), 2, 3), 3; require_explicit = true)
    end

    @testset "source guard: $f" for f in _ISSUE_1049_FILES
        lines = readlines(joinpath(pkgdir(GLLVModels), "src", f))
        catch_re = r"(^\s*catch\b)|(\bcatch\s*(\w+\s*)?;)|(\btry\b.*\bcatch\s+\w+\s*$)"
        bare_re = r"^\s*catch\s*$"
        sites = findall(l -> occursin(catch_re, replace(l, r"#.*$" => "")), lines)
        @test !isempty(sites)
        @test !any(i -> occursin(bare_re, lines[i]), sites)
        for i in sites
            window = join(lines[i:min(i + 8, end)], "\n")
            @test occursin("InterruptException", window) || occursin(r"\brethrow\(", window)
        end
    end
end