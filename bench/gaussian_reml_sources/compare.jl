# `reml = true` for sources with a known relatedness matrix, coevolution and known sampling
# covariance: the time of maximum likelihood, AI-REML and L-BFGS REML, and whether the two REML
# searches reach the same value. Simulated data.
#   julia --project=<env> bench/gaussian_reml_sources/compare.jl timing    # timing.csv
#   julia --project=<env> bench/gaussian_reml_sources/compare.jl agree     # agreement.csv
#   julia --project=<env> bench/gaussian_reml_sources/compare.jl summary   # results.txt
# `timing` and `agree` add rows to their file and skip rows that are there, so run them again until
# they print "done". A fit that passes 5 minutes is recorded as "over 5 min" and the process is
# killed (a running fit cannot be stopped from inside Julia).
using GLLVModels, LinearAlgebra, Printf, Random, Statistics
using Logging: with_logger, NullLogger
const G = GLLVModels

const DIR = @__DIR__
const LIMIT = 300          # seconds for one fit
const BUDGET = 200         # no new fit after this many seconds, so a run ends within about 9 minutes
const STARTED = Ref(time())
quietly(f) = with_logger(f, NullLogger())
method_kw(m) = m === :ml ? (;) : m === :ai_reml ? (; reml = true) : (; reml = true, algorithm = :lbfgs)
const METHODS = (:ml, :ai_reml, :lbfgs)

function correlation(rng, L)
    A = randn(rng, L, L)
    C = A * A' / L + 0.3I
    d = sqrt.(diag(C))
    return Matrix(Symmetric(C ./ (d * d')))
end

# traits × (L levels, `reps` columns each): two shared axes and a part per trait on each
# relatedness matrix, and independent noise.
function source_data(rng, p, L, reps)
    K, K2 = correlation(rng, L), correlation(rng, L)
    g = repeat(1:L; inner = reps)
    F, F2 = cholesky(Symmetric(K)).L, cholesky(Symmetric(K2)).L
    Y = (randn(rng, p, 2) .* [0.9 0.5]) * (F * randn(rng, L, 2))'[:, g] .+
        0.4 .* (F * randn(rng, L, p))'[:, g] .+ 0.4 .* (F2 * randn(rng, L, p))'[:, g] .+
        0.6 .* randn(rng, p, L * reps)
    return (; Y, K, K2, g)
end
const SOURCE_FITS = (
    kernel_latent2 = (d; kw...) -> fit_kernel_latent_gllvm(d.Y, d.K, d.g, 2; kw...),
    kernel_dep = (d; kw...) -> fit_kernel_dep_gllvm(d.Y, d.K, d.g; kw...),
    kernel_indep = (d; kw...) -> fit_kernel_indep_gllvm(d.Y, d.K, d.g; kw...),
    latent2_unique = (d; kw...) -> fit_gaussian_sources(d.Y;
        sources = [SourceCovariance(d.K; groups = d.g, name = :a, rank = 2, unique = true)], kw...),
    two_kernels = (d; kw...) -> fit_gaussian_sources(d.Y;
        sources = [SourceCovariance(d.K; groups = d.g, name = :a, rank = 2),
                   SourceCovariance(d.K2; groups = d.g, name = :b, mode = :indep)], kw...))

# Known sampling covariance: `T` traits × `U` studies, long format.
function known_data(rng, T, U, block)
    trait, unit = repeat(1:T, U), repeat(1:U; inner = T)
    N = T * U
    v = 0.05 .+ 0.15 .* rand(rng, N)
    V = [i == j ? v[i] : block && unit[i] == unit[j] ? 0.5 * sqrt(v[i] * v[j]) : 0.0 for i in 1:N, j in 1:N]
    X = [Float64(trait[i] == t) for i in 1:N, t in 1:T]
    Λ, ψ = 0.7 .* randn(rng, T, 2), 0.05 .+ 0.3 .* rand(rng, T)
    z = randn(rng, U, 2)
    y = X * randn(rng, T) .+ [dot(Λ[trait[i], :], z[unit[i], :]) for i in 1:N] .+
        sqrt.(ψ[trait]) .* randn(rng, N) .+ cholesky(Symmetric(V)).L * randn(rng, N)
    return (; y, X, V, trait, unit)
end
known_fit(d; kw...) = G._fit_gaussian_known_v(d.y, d.X, d.V, meta_V(d.V); kw...)
known_latent(k) = (d; kw...) ->
    G._fit_gaussian_known_v_latent(d.y, d.X, d.trait, d.unit, d.V, meta_V(d.V); d = k, kw...)

coevolution_fit(d; kw...) = fit_coevolution_gaussian(d.Y, d.K; d = 2, kw...)

# (case, p, levels, reps, data, fit). `reps` is the number of observations per level.
function cases()
    out = Any[]
    for (p, L) in ((5, 60), (10, 120)), reps in (1, 3), (name, fit) in pairs(SOURCE_FITS)
        push!(out, (String(name), p, L, reps, () -> source_data(Xoshiro(100p + reps), p, L, reps), fit))
    end
    push!(out, ("coevolution_d2", 10, 120, 1, () -> source_data(Xoshiro(1001), 10, 120, 1), coevolution_fit))
    for block in (false, true)
        tag = block ? "blockV" : "diagV"
        data = () -> known_data(Xoshiro(560 + block), 5, 60, block)
        push!(out, ("known_v_$tag", 5, 60, 1, data, known_fit))
        push!(out, ("known_v_latent1_$tag", 5, 60, 1, data, known_latent(1)))
        push!(out, ("known_v_latent2_$tag", 5, 60, 1, data, known_latent(2)))
    end
    # Smallest first, so the slow cases come last.
    sort!(out; by = c -> c[2] * c[3] * c[4], alg = MergeSort)
    return out
end

loglik_of(f) = hasproperty(f, :reml_loglik) ? f.reml_loglik :
    hasproperty(f, :loglik) ? f.loglik : f.logLik
function status_of(f)
    hasproperty(f, :status) && return String(f.status)
    hasproperty(f, :converged) && return f.converged ? "converged" : "not_converged"
    return "?"
end

function rows(file, header)
    isfile(file) || write(file, header * "\n")
    return Set(join(split(l, ',')[1:(file == TIMING ? 5 : 1)], ',') for l in readlines(file)[2:end])
end
const TIMING = joinpath(DIR, "timing.csv")
const AGREEMENT = joinpath(DIR, "agreement.csv")

# Run `f`; if it passes LIMIT seconds, another process appends `row` to `file` and kills this one.
function limited(f, file, row)
    script = "sleep $LIMIT; open(F, '>>', \$ARGV[0]); print F \$ARGV[1], chr(10); close(F); kill 9, \$ARGV[2]"
    watch = run(`perl -e $script $file $row $(getpid())`; wait = false)
    try
        return f()
    finally
        kill(watch)
    end
end

function warm_up()
    d = source_data(Xoshiro(1), 5, 20, 1)
    k = known_data(Xoshiro(1), 5, 20, true)
    for m in METHODS
        for fit in SOURCE_FITS
            quietly(() -> fit(d; method_kw(m)...))
            quietly(() -> fit(source_data(Xoshiro(2), 5, 12, 3); method_kw(m)...))
        end
        quietly(() -> coevolution_fit(d; method_kw(m)...))
        for fit in (known_fit, known_latent(1), known_latent(2))
            quietly(() -> fit(k; method_kw(m)...))
            quietly(() -> fit(known_data(Xoshiro(3), 5, 20, false); method_kw(m)...))
        end
    end
end

function timing()
    done = rows(TIMING, "case,p,levels,reps,method,seconds,loglik,status,fallback,load")
    todo = [(c, m) for c in cases() for m in METHODS
            if !("$(c[1]),$(c[2]),$(c[3]),$(c[4]),$m" in done)]
    isempty(todo) && return println("done")
    warm_up()
    STARTED[] = time()
    for ((name, p, L, reps, data, fit), m) in todo
        time() - STARTED[] > BUDGET && break
        key = "$name,$p,$L,$reps,$m"
        d = data()
        println("start ", key)
        flush(stdout)
        line = limited(TIMING, "$key,over 5 min,,,,") do
            try
                t = @elapsed f = quietly(() -> fit(d; method_kw(m)...))
                t < 10 && (t = min(t, @elapsed quietly(() -> fit(d; method_kw(m)...))))
                @sprintf("%s,%.4f,%.6f,%s,%s,%.1f", key, t, loglik_of(f), status_of(f),
                    hasproperty(f, :fallback_used) ? f.fallback_used : "", Sys.loadavg()[1])
            catch e
                e isa InterruptException && rethrow()
                "$key,error,,$(replace(first(sprint(showerror, e), 150), ',' => ';', '\n' => ' ')),,"
            end
        end
        open(io -> println(io, line), TIMING, "a")
        println(line)
        flush(stdout)
    end
end

# ---- agreement of AI-REML and L-BFGS on small source data sets ----
const KINDS = (:latent1, :latent2, :dep, :indep, :latent1_unique, :two_kernels, :kernel_plus_id)

# Data set `i`: the model is fitted to data drawn with variances that may be small or zero.
function small_case(i)
    rng = Xoshiro(10_000 + i)
    kind = KINDS[mod1(i, length(KINDS))]
    p, L, reps = rand(rng, 3:5), rand(rng, 8:25), rand(rng, 1:3)
    kind === :kernel_plus_id && (reps = rand(rng, 2:3))
    K, K2 = correlation(rng, L), correlation(rng, L)
    g = repeat(1:L; inner = reps)
    size_() = rand(rng, (0.0, 0.2, 0.6, 1.2))
    F, F2 = cholesky(Symmetric(K)).L, cholesky(Symmetric(K2)).L
    Y = (randn(rng, p, 2) .* [size_() size_()]) * (F * randn(rng, L, 2))'[:, g] .+
        (size_() .* rand(rng, p)) .* (F * randn(rng, L, p))'[:, g] .+
        (size_() .* rand(rng, p)) .* (F2 * randn(rng, L, p))'[:, g] .+
        rand(rng, (0.1, 0.5, 1.0)) .* randn(rng, p, L * reps)
    a(; kw...) = SourceCovariance(K; groups = g, name = :a, kw...)
    sources = kind === :latent1 ? [a(rank = 1)] : kind === :latent2 ? [a(rank = 2)] :
        kind === :dep ? [a(mode = :dep)] : kind === :indep ? [a(mode = :indep)] :
        kind === :latent1_unique ? [a(rank = 1, unique = true)] :
        kind === :two_kernels ?
            [a(rank = 1), SourceCovariance(K2; groups = g, name = :b, mode = :indep)] :
            [a(rank = 1), SourceCovariance(Matrix(1.0I, L, L); groups = g, name = :b, mode = :indep)]
    return (; kind, p, L, reps, Y, sources)
end

# The engine model that `fit_gaussian_sources(...; reml = true)` builds, to search it with 40 more
# starts. Checked below against the public fit at its own number of starts.
function engine_model(Y, sources)
    p, n = size(Y)
    W = repeat(Matrix(1.0I, p, p), 1, n)
    terms = G._REMLTerm[]
    for s in G._source_snapshots(sources, n)
        level = repeat([findfirst(!iszero, r) for r in eachrow(s.projection)]; inner = p)
        C = Matrix(Symmetric(s.covariance))
        K = s.mode === :dep ? p : s.mode === :latent ? s.rank : 0
        diag_ = s.mode === :indep || s.unique
        both = K > 0 && diag_
        K > 0 && push!(terms, G._REMLTerm(both ? "$(s.name): loadings" : "$(s.name)", level, W; C, K))
        diag_ && push!(terms, G._REMLTerm(both ? "$(s.name): per row" : "$(s.name)", level, W; C,
            shape = s.common ? :common : :diag))
    end
    M = G._REMLModel(vec(Y), G._trait_mean_design(p, n), terms)
    G._reml_check(M)
    return G._reml_rotate(M, p, n)
end

function agree(n = 280)
    done = rows(AGREEMENT, "set,kind,p,levels,reps,ai,lbfgs,ai40,lbfgs40,ai_status,lbfgs_status,fallback")
    todo = [i for i in 1:n if !(string(i) in done)]
    isempty(todo) && return println("done")
    for m in (:ai_reml, :lbfgs), i in 1:length(KINDS)
        c = small_case(i)
        quietly(() -> fit_gaussian_sources(c.Y; sources = c.sources, method_kw(m)...))
        quietly(() -> G._reml_ai(engine_model(c.Y, c.sources); algorithm = m, spread = 2))
    end
    STARTED[] = time()
    for i in todo
        time() - STARTED[] > BUDGET && break
        c = small_case(i)
        head = "$i,$(c.kind),$(c.p),$(c.L),$(c.reps)"
        line = limited(AGREEMENT, "$head,over 5 min,,,,,,") do
            try
                quietly() do
                    a = fit_gaussian_sources(c.Y; sources = c.sources, reml = true)
                    b = fit_gaussian_sources(c.Y; sources = c.sources, reml = true, algorithm = :lbfgs)
                    M = engine_model(c.Y, c.sources)
                    a40 = G._reml_ai(M; spread = 40)
                    b40 = G._reml_ai(M; spread = 40, algorithm = :lbfgs)
                    ll(x) = x.converged ? -x.value : -Inf
                    # `converged` of a public fit is false at a variance of zero; that is still an answer.
                    ok(f) = f.status in (:interior, :boundary) ? f.reml_loglik : -Inf
                    @sprintf("%s,%.8f,%.8f,%.8f,%.8f,%s,%s,%s", head, ok(a), ok(b), ll(a40), ll(b40),
                        a.status, b.status, a.fallback_used)
                end
            catch e
                e isa InterruptException && rethrow()
                "$head,error,,,,$(replace(first(sprint(showerror, e), 150), ',' => ';', '\n' => ' ')),,"
            end
        end
        open(io -> println(io, line), AGREEMENT, "a")
    end
    println(length(readlines(AGREEMENT)) - 1, " of ", n)
end

# The engine model above must be the package's: same value from the same search.
function check_engine_model()
    worst = 0.0
    for i in 1:21
        c = small_case(i)
        s = c.sources
        spread = any(x -> x.mode === :dep, s) ? G._REML_SLOPE_SPREAD :
            length(s) > 1 || any(x -> x.unique, s) ? G._REML_MODEL_SPREAD : 0
        quietly() do
            f = fit_gaussian_sources(c.Y; sources = s, reml = true)
            a = G._reml_ai(engine_model(c.Y, s); spread, max_steps = 100, iterations = 500)
            worst = max(worst, abs(f.reml_loglik + a.value))
        end
    end
    return worst
end

function summary(io)
    println(io, "Julia ", VERSION, ", GLLVModels ", pkgversion(GLLVModels), ", 1 thread, ", Sys.CPU_NAME,
        "; other jobs were running.")
    loads = [parse(Float64, r[10]) for r in (split(l, ',') for l in readlines(TIMING)[2:end])
             if length(r) >= 10 && !isempty(r[10])]
    @printf(io, "1-minute load average during the timed fits: %.0f to %.0f (per row in timing.csv), so read\nthe times as rough and \"over 5 min\" as under that load.\n", extrema(loads)...)
    println(io, "\nSeconds after warm-up (the faster of two runs under 10 s). diff = AI-REML minus L-BFGS log-likelihood,\n" *
        "from values kept to 6 decimals. The ML log-likelihood is not comparable with them.\n")
    t = [split(l, ',') for l in readlines(TIMING)[2:end]]
    keys_ = unique([r[1:4] for r in t])
    sort!(keys_; by = k -> (k[1], parse(Int, k[2]), parse(Int, k[4])))
    @printf(io, "%-24s %3s %6s %4s | %-12s %-12s %-12s | %-10s %s\n",
        "case", "p", "levels", "reps", "ML", "AI-REML", "L-BFGS", "diff", "status ML / AI / L-BFGS")
    for k in keys_
        get_(m) = (i = findfirst(r -> r[1:4] == k && r[5] == m, t); i === nothing ? nothing : t[i])
        rs = get_.(("ml", "ai_reml", "lbfgs"))
        sec(r) = r === nothing ? "not run" :
            (x = tryparse(Float64, r[6]); x === nothing ? String(r[6]) : @sprintf("%.3f", x))
        st(r) = r === nothing || length(r) < 8 || isempty(r[8]) ? "-" :
            String(r[8]) * (length(r) >= 9 && r[9] == "true" ? " (fallback)" : "")
        val(r) = r === nothing || length(r) < 7 ? nothing : tryparse(Float64, r[7])
        a, b = val(rs[2]), val(rs[3])
        @printf(io, "%-24s %3s %6s %4s | %-12s %-12s %-12s | %-10s %s\n", k..., sec.(rs)...,
            a === nothing || b === nothing ? "-" : @sprintf("%+.1e", a - b), join(st.(rs), " / "))
    end

    isfile(AGREEMENT) || return
    a = [split(l, ',') for l in readlines(AGREEMENT)[2:end]]
    good = [r for r in a if tryparse(Float64, r[6]) !== nothing]
    println(io, "\nAgreement on small source data sets (3 to 5 traits, 8 to 25 levels, 1 to 3 per level).")
    println(io, "best = the highest of AI-REML, L-BFGS and both with 40 more starts. -Inf = not converged.")
    println(io, "Data sets: ", length(a), ", fitted: ", length(good), ", errors or over 5 min: ", length(a) - length(good))
    println(io, "Engine model against public fit, largest difference on 21 sets: ", @sprintf("%.1e", check_engine_model()))
    @printf(io, "%-16s %5s %10s %10s %10s %10s %10s %10s\n", "kind", "sets", "|AI-LB|>", "AI<best", "LB<best",
        "both<best", "AI noconv", "LB noconv")
    for kind in vcat(String.(collect(KINDS)), "all")
        rs = [r for r in good if kind == "all" || r[2] == kind]
        v = [parse.(Float64, r[6:9]) for r in rs]
        best = maximum.(v)
        n(f) = count(f, eachindex(v))
        @printf(io, "%-16s %5d %10d %10d %10d %10d %10d %10d\n", kind, length(rs),
            n(i -> v[i][1] != v[i][2] && !(abs(v[i][1] - v[i][2]) <= 1e-4)),
            n(i -> v[i][1] < best[i] - 1e-4), n(i -> v[i][2] < best[i] - 1e-4),
            n(i -> max(v[i][1], v[i][2]) < best[i] - 1e-4),
            n(i -> v[i][1] == -Inf), n(i -> v[i][2] == -Inf))
    end
    println(io, "\nSets where a default search is more than 1e-4 below best (best - value):")
    for r in good
        v = parse.(Float64, r[6:9]); best = maximum(v)
        (v[1] < best - 1e-4 || v[2] < best - 1e-4) || continue
        @printf(io, "set %s %-15s p=%s L=%s reps=%s AI %.2e (%s%s) L-BFGS %.2e (%s)\n", r[1], r[2], r[3], r[4], r[5],
            best - v[1], r[10], r[12] == "true" ? ", fallback" : "", best - v[2], r[11])
    end
    for r in a
        tryparse(Float64, r[6]) === nothing && println(io, "set ", join(r[1:5], ' '), ": ", r[6], " ", length(r) >= 10 ? r[10] : "")
    end
end

what = isempty(ARGS) ? "timing" : ARGS[1]
what == "timing" ? timing() : what == "agree" ? agree() :
    open(joinpath(DIR, "results.txt"), "w") do io
        summary(io)
    end
what == "summary" && print(read(joinpath(DIR, "results.txt"), String))
