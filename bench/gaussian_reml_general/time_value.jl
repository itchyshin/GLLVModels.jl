# Time the general Gaussian REML value and value + gradient (internal, #2172): minimum of 7
# calls, one thread. The last two designs also time the "can REML see it" test once.
#   julia -t 1 --project=. bench/gaussian_reml_general/time_value.jl
using GLLVModels, LinearAlgebra, Random, Printf
const GM = GLLVModels
BLAS.set_num_threads(1)

# p traits at n sites, trait running fastest; one intercept per trait; loadings with K = 2.
function design(p, n; kind = :site, G = (0, 0), K = 2)
    rng = MersenneTwister(1)
    trait, site = repeat(1:p, n), repeat(1:n, inner = p)
    N = p * n
    W = Float64[trait[i] == t for t in 1:p, i in 1:N]
    y = vec(randn(rng, p, 2) * randn(rng, 2, n) .+ 0.7 .* randn(rng, p, n))
    term(name, level; kw...) = GM._REMLTerm(name, level, W; K = K, kw...)
    terms = if kind === :dense                  # relatedness between sites
        B = randn(rng, n, n)
        [term("rel", site; C = Matrix(Symmetric(B * B' / n + 0.3I)))]
    elseif kind === :crossed                    # two groupings of the sites
        a, b = rand(rng, 1:G[1], n)[site], rand(rng, 1:G[2], n)[site]
        [term("a", a), term("b", b)]
    else
        [term("site", site)]
    end
    resid = kind === :per_trait ? trait : ones(Int, N)
    return GM._REMLModel(y, Matrix(W'), terms; resid = resid)
end

function timing(M)
    npar = GM._reml_npar(M)
    θ = vcat(0.3 .* randn(MersenneTwister(2), npar - M.nresid), fill(log(0.8), M.nresid))
    g = zeros(npar)
    GM._reml_value(θ, M); GM._reml_value_grad!(g, θ, M)
    value = minimum(@elapsed(GM._reml_value(θ, M)) for _ in 1:7)
    both = minimum(@elapsed(GM._reml_value_grad!(g, θ, M)) for _ in 1:7)
    return npar, 1e3value, 1e3both
end

function row(name, M; lost = false)
    npar, value, both = timing(M)
    @printf("%-34s N = %6d  npar = %3d  value %8.2f ms  value+grad %8.2f ms", name,
        length(M.y), npar, value, both)
    if lost
        t = @elapsed found = GM._reml_lost(M)
        @printf("  lost check %5.2f s (%d found)", t, length(found))
    end
    println()
end

function main()
    timing(design(3, 10)); GM._reml_lost(design(3, 10))     # compile
    timing(design(3, 10; kind = :dense)); timing(design(3, 10; kind = :per_trait))
    row("site loadings 5 x 60", design(5, 60))
    row("site loadings 10 x 120", design(10, 120))
    row("dense C, 60 levels (5 x 60)", design(5, 60; kind = :dense))
    row("dense C, 120 levels (10 x 120)", design(10, 120; kind = :dense))
    row("crossed 12 and 10 (5 x 60)", design(5, 60; kind = :crossed, G = (12, 10)))
    row("crossed 30 and 20 (10 x 120)", design(10, 120; kind = :crossed, G = (30, 20)))
    row("p = 20, n = 200, shared residual", design(20, 200))
    row("p = 20, n = 200, per-trait resid", design(20, 200; kind = :per_trait))
    row("p = 10, n = 10000", design(10, 10000); lost = true)
    row("p = 100, n = 40, K = 3", design(100, 40; K = 3); lost = true)
end
main()
