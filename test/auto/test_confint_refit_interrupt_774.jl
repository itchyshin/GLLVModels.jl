# Ctrl-C during `confint` usually lands inside a refit: in the fitter's own objective or
# in the inner Laplace solve. Both had a bare `catch` that turned InterruptException into
# a failed evaluation (1e12, `nothing`), so the bootstrap carried on (#774). These tests
# raise the interrupt from the link function, which every likelihood evaluation calls.
using Test
using GLLVModels
using Distributions, LinearAlgebra, StableRNGs

struct _TickLink{L <: GLLVModels.Link} <: GLLVModels.Link
    link::L
end
const _TICK_N = Ref(0)                  # link calls so far
const _TICK_AT = Ref(0)                 # throw on this call; 0 = never
const _TICK_ERR = Ref{Exception}(InterruptException())
function _tick()
    _TICK_N[] += 1
    _TICK_N[] == _TICK_AT[] && throw(_TICK_ERR[])
    return nothing
end
GLLVModels.linkinv(l::_TickLink, η) = (_tick(); GLLVModels.linkinv(l.link, η))
GLLVModels.mu_eta(l::_TickLink, η) = (_tick(); GLLVModels.mu_eta(l.link, η))
GLLVModels.linkfun(l::_TickLink, μ) = (_tick(); GLLVModels.linkfun(l.link, μ))
# The count fitters refuse an unknown link type before optimising (refs #1161), so let this
# test double of the log link through that check.
GLLVModels._check_count_laplace_links(::_TickLink{LogLink}, ::AbstractString,
    ::AbstractString; kwargs...) = nothing

# Run `f` with the error `err` raised on link call `at`.
function _with_tick(f, at::Integer, err::Exception = InterruptException())
    _TICK_N[] = 0; _TICK_AT[] = at; _TICK_ERR[] = err
    try
        return f()
    finally
        _TICK_AT[] = 0
    end
end
_count_ticks(f) = (_with_tick(f, 0); _TICK_N[])

const _TICK_FRACS = (0.1, 0.5, 0.95)

@testset "an interrupt inside a fit or a confint refit stops the call (#774)" begin
    rng = StableRNG(774)
    p, n = 4, 30
    η = 0.3 .+ [0.6, -0.5, 0.4, 0.3] * randn(rng, 1, n)
    μ = exp.(η); π = 1 ./ (1 .+ exp.(-η))
    Yb = [rand(rng) < π[t, i] ? 1 : 0 for t in 1:p, i in 1:n]
    Yn = [rand(rng, NegativeBinomial(2.0, 2.0 / (2.0 + μ[t, i]))) for t in 1:p, i in 1:n]
    Yg = [rand(rng, Gamma(3.0, μ[t, i] / 3.0)) for t in 1:p, i in 1:n]
    Ye = [rand(rng, Exponential(μ[t, i])) for t in 1:p, i in 1:n]
    Yp = [rand(rng, Beta(5 * π[t, i], 5 * (1 - π[t, i]))) for t in 1:p, i in 1:n]
    logit, lg = _TickLink(LogitLink()), _TickLink(LogLink())

    fits = [
        "binomial" => () -> fit_binomial_gllvm(Yb; K = 1, link = logit, iterations = 5),
        "nb2" => () -> fit_nb_gllvm(Yn; K = 1, link = lg, iterations = 5),
        "nb1" => () -> fit_nb1_gllvm(Yn; K = 1, link = lg, iterations = 5),
        "gamma" => () -> fit_gamma_gllvm(Yg; K = 1, link = lg, iterations = 5),
        "exponential" => () -> fit_exponential_gllvm(Ye; K = 1, link = lg, iterations = 5),
        "beta" => () -> fit_beta_gllvm(Yp; K = 1, link = logit, iterations = 5),
    ]
    @testset "fit: $name" for (name, f) in fits
        total = _count_ticks(f)
        @test total > 1000              # the objective does go through the link
        for frac in _TICK_FRACS
            @test_throws InterruptException _with_tick(f, round(Int, frac * total))
        end
    end

    fit = fit_binomial_gllvm(Yb; K = 1, link = logit)
    calls = [
        "bootstrap" => () -> confint(fit, Yb; method = :bootstrap, n_boot = 3, seed = 1),
        "profile" => () -> confint(fit, Yb; method = :profile, parm = "beta[1]"),
        "wald" => () -> confint(fit, Yb; method = :wald),
    ]
    @testset "confint: $name" for (name, f) in calls
        total = _count_ticks(f)
        for frac in _TICK_FRACS
            @test_throws InterruptException _with_tick(f, round(Int, frac * total))
        end
        # An ordinary error in one evaluation is still a failed evaluation, not a stop.
        res = _with_tick(f, total ÷ 2, ErrorException("one bad evaluation"))
        @test length(res.lower) == length(res.term)
    end
end

@testset "_safe_solve and the Gaussian stop check let an interrupt through" begin
    b = [1.0, 2.0]
    @test GLLVModels._safe_solve([2.0 0.0; 0.0 4.0], b) ≈ [0.5, 0.5]
    @test GLLVModels._safe_solve([1.0 1.0; 1.0 1.0], b) === nothing
    @test_throws InterruptException GLLVModels._gaussian_stop_curvature(
        _ -> throw(InterruptException()), [0.0, 0.0])
    @test all(isnan, GLLVModels._gaussian_stop_curvature(_ -> error("bad point"), [0.0, 0.0]))
end

@testset "bootstrap_ci_derived: an interrupt stops the replicates" begin
    rng = StableRNG(7740)
    y = [0.8, 0.6, -0.5, 0.4] * randn(rng, 1, 60) .+ 0.5 .* randn(rng, 4, 60)
    fit = fit_gaussian_gllvm(y; K = 1)
    σ(f) = f.pars.σ_eps
    n_calls = Ref(0)
    function refit(err)
        return function (yb; kw...)
            n_calls[] += 1
            n_calls[] == 2 && throw(err)
            return fit_gaussian_gllvm(yb; kw...)
        end
    end
    @test_throws InterruptException GLLVModels.bootstrap_ci_derived(
        fit, σ; y = y, n_boot = 4, seed = 1, _refit = refit(InterruptException()))
    @test n_calls[] == 2
    # An ordinary error still drops that replicate only.
    n_calls[] = 0
    res = GLLVModels.bootstrap_ci_derived(
        fit, σ; y = y, n_boot = 4, seed = 1, _refit = refit(ErrorException("refit failed")))
    @test n_calls[] == 4
    @test res.n_dropped == 1
end

# The other fitters fix their link, so an error cannot be injected; pin the source instead.
# Every `catch` in the family fitters and in the interval files must let an interrupt out.
@testset "no catch swallows an interrupt (source guard)" begin
    src = joinpath(pkgdir(GLLVModels), "src")
    files = vcat([joinpath("families", f) for f in readdir(joinpath(src, "families")) if endswith(f, ".jl")],
                 [f for f in readdir(src) if startswith(f, "confint") && endswith(f, ".jl")],
                 ["em_squarem.jl", "fit.jl", "laplace_grad.jl", "twolevel.jl"])
    catch_re = r"(^\s*catch\b)|(\bcatch\s*(\w+\s*)?;)|(\btry\b.*\bcatch\b)"
    n_sites = 0
    for f in files
        lines = readlines(joinpath(src, f))
        for i in eachindex(lines)
            occursin(catch_re, replace(lines[i], r"#.*$" => "")) || continue
            n_sites += 1
            window = join(lines[i:min(i + 8, end)], "\n")
            ok = occursin("InterruptException", window) || occursin("_ci_swallowed(", window) ||
                 occursin(r"\brethrow\(", window)
            ok || @info "catch without a rethrow" f i
            @test ok
        end
    end
    @test n_sites > 200
end
