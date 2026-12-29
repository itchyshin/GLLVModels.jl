using GLLVModels, DelimitedFiles, LinearAlgebra, Test

# Cell-by-cell pin of the table in the rank-selection guide ("Which combinations
# the named-source selector accepts"). The same 34 small datasets and the same
# calls were used for the one-time comparison with the R package gllvmTMB.
#
# What is pinned here:
#   * every distinct refusal message the table relies on (one case each);
#   * for one representative family of each table row, every column and both
#     kinds of score, whether Julia takes the route (it scores the candidates,
#     or fails a fit check) or refuses.
# The other families in a row, and the R side, come from the one-time
# comparison, not from this test.
#
# A second block re-runs every cell below with the other information scores
# (aic and bic_sites), except the 13 cells whose probe took more than three
# seconds in one run (Julia 1.10, --check-bounds=yes, loaded machine). They are
# listed in BT_INFO_SKIPPED. A third block runs the 16 accepted-route cells that
# took more than 2.5 seconds each (3 to 30 seconds in the same timing run). One
# accepted-route cell is still not run: compoisson phytip blocked_cv (about 40
# seconds); a very small COM-Poisson example is tested in its place. A fourth
# block checks that Multinomial and OrderedBeta are refused by name.
#
const G = GLLVModels
const BT_DIR = joinpath(@__DIR__, "..", "fixtures", "rank-boundary-table")
const BT_NB2 = G.NegativeBinomial(2, 0.5)
const BT_FAMILIES = Dict{String,Any}(
  "gaussian" => (; f=() -> G.Normal()), "gaussianfixed" => (; f=() -> G.Normal(), extra=(; sigma_eps_fixed=0.5)),
  "lognormal" => (; f=() -> G.Lognormal()), "poisson" => (; f=() -> G.Poisson()),
  "zip" => (; f=() -> G.zi_poisson()), "zinb2" => (; f=() -> G.zi_nbinom2()),
  "zib" => (; f=() -> G.zi_binomial(), trials=true), "censored" => (; f=() -> G.CensoredPoisson(), trials=true),
  "truncpoisson" => (; f=() -> G.TruncatedPoisson()), "truncnb2" => (; f=() -> G.TruncatedNegBin2(1.3)),
  "hurdlepoisson" => (; f=() -> G.HurdlePoisson()), "hurdlenb2" => (; f=() -> G.HurdleNB()), "hurdlebeta" => (; f=() -> G.BetaHurdle()),
  "nb1" => (; f=() -> G.NB1()), "nb2" => (; f=() -> G.NegativeBinomial(1.4, 0.5)), "gamma" => (; f=() -> G.Gamma(3, 1)),
  "exponential" => (; f=() -> G.Exponential()), "beta" => (; f=() -> G.Beta(8.0, 1.0)), "bernoulli" => (; f=() -> G.Binomial()),
  "binomial" => (; f=() -> G.Binomial(), trials=true),
  "binomialprobit" => (; f=() -> G.Binomial(), trials=true, extra=(; link=G.ProbitLink())),
  "binomialcloglog" => (; f=() -> G.Binomial(), trials=true, extra=(; link=G.CLogLogLink())),
  "betabinomial" => (; f=() -> G.BetaBinom(5.0), trials=true), "student" => (; f=() -> G.StudentTFamily(7.0, 0.55)),
  "ordinallogit" => (; f=() -> G.OrdinalLogit(), extra=(; link=G.LogitLink())), "ordinalprobit" => (; f=() -> G.Ordinal(), extra=(; link=G.ProbitLink())),
  "tweedie" => (; f=() -> G.TweedieED(1.0, 1.5)), "deltalognormal" => (; f=() -> G.DeltaLogNormal()), "deltagamma" => (; f=() -> G.DeltaGamma()),
  "compoisson" => (; f=() -> G.COMPoisson()),
  "mixgp" => (; f=() -> [G.Normal(), G.Normal(), G.Poisson(), G.Poisson()]),
  "mixgnb2" => (; f=() -> [G.Normal(), G.Normal(), BT_NB2, BT_NB2]),
  "mixpnb2" => (; f=() -> [G.Poisson(), G.Poisson(), BT_NB2, BT_NB2]),
  "mixggamnb2" => (; f=() -> [G.Normal(), G.Gamma(3, 1), BT_NB2, BT_NB2]),
  "mixgb" => (; f=() -> [G.Normal(), G.Normal(), G.Bernoulli(), G.Bernoulli()]),
  "mixgnb1" => (; f=() -> [G.Normal(), G.Normal(), G.NB1(), G.NB1()]),
  "mixbetagam" => (; f=() -> [G.Beta(8.0, 1.0), G.Beta(8.0, 1.0), G.Gamma(3, 1), G.Gamma(3, 1)]),
  "multinomial" => (; f=() -> G.Multinomial(), data="poisson"), "orderedbeta" => (; f=() -> G.OrderedBeta(), data="beta"),
  "linkgaussianlog" => (; f=() -> G.Normal(), extra=(; link=G.LogLink())),
  "linkpoissonid" => (; f=() -> G.Poisson(), extra=(; link=G.IdentityLink())),
  "linkgammainv" => (; f=() -> G.Gamma(3, 1), extra=(; link=G.InverseLink())))

function bt_run(fid::String, shape::String, score::String; hook=nothing, detail=false)
    spec = BT_FAMILIES[fid]
    raw, hdr = readdlm(joinpath(BT_DIR, get(spec, :data, fid) * ".csv"), ','; header=true); hdr = vec(String.(hdr))
    col(name) = raw[:, findfirst(==(name), hdr)]
    Yfull = permutedims(hcat((col("t$t") for t in 1:4)...))
    Nfull = get(spec, :trials, false) ? permutedims(hcat((col("n$t") for t in 1:4)...)) : nothing
    asint(M) = all(x -> ismissing(x) || x == round(x), M) ? map(x -> ismissing(x) ? missing : Int(x), M) : map(x -> ismissing(x) ? missing : Float64(x), M)
    kern(name) = Matrix{Float64}(readdlm(joinpath(BT_DIR, "K_$name.csv"), ','))
    grp(name) = Int.(col(name))
    kinds = Dict(
        "one" => ([(:a, "g_one", "20a")], (a=0:1,)),
        "same2" => ([(:a, "g_one", "20a"), (:b, "g_one", "20b")], (a=0:1, b=[0])),
        "rep2" => ([(:a, "g_rep", "10a"), (:b, "g_rep", "10b")], (a=0:1, b=[0])),
        "masked" => ([(:a, "g_rep", "10a"), (:b, "g_rep", "10b")], (a=0:1, b=[0])),
        "cross2" => ([(:left, "left", "4"), (:right, "right", "5")], (left=[0], right=0:1)),
        "cross3" => ([(:left, "left", "4"), (:right, "right", "5"), (:third, "third", "2")], (left=[0], right=[0], third=0:1)))
    Y = Matrix{Union{Missing,Float64}}(Yfull)
    if shape == "masked"
        for r in (3, 8, 12, 17); Y[(r % 4) + 1, r] = missing; end
    end
    hook === nothing || ((Y, Nfull) = hook(Y, Nfull))
    Y = asint(Y)
    crossed = shape in ("cross2", "cross3")
    if shape == "phytip"
        g = grp("g_rep"); K = kern("10a")
        sources = [SourceCovariance(K; groups=g, name=:phy, rank=1, unique=true), SourceCovariance(Matrix{Float64}(I, 10, 10); groups=g, name=:tip, rank=1, unique=true)]
        ranks = (phy=0:1, tip=[0]); key = g
    else
        terms, ranks = kinds[shape]
        sources = [SourceCovariance(kern(K); groups=grp(c), name=nm, rank=1, unique=true) for (nm, c, K) in terms]
        key = grp(terms[1][2])
    end
    opts = Dict{Symbol,Any}(:ranks => ranks, :criterion => Symbol(score), :family => spec.f())
    Nfull !== nothing && (opts[:N] = Nfull)
    if score == "blocked_cv"; opts[:folds] = (key .- 1) .% 4 .+ 1; opts[:site_groups] = key; end
    if score == "bic_sites" && crossed; opts[:site_groups] = grp("left"); end
    if !crossed && score != "blocked_cv" && (startswith(fid, "delta") || fid == "tweedie"); opts[:site_groups] = key; end
    haskey(spec, :extra) && for (k, v) in pairs(spec.extra); opts[k] = v; end
    res = try
        G.select_lv(Y, sources; opts...)
    catch err
        err
    end
    res isa Exception && return (:refused, replace(sprint(showerror, res), r"\s+" => " "))
    detail ? (:result, res) : (:result, "")
end

const BT_CELLS = [
    ("betabinomial", "cross3", "bic", :result, ""),
    ("betabinomial", "cross3", "blocked_cv", :result, ""),
    ("betabinomial", "one", "blocked_cv", :result, ""),
    ("betabinomial", "phytip", "bic", :result, ""),
    ("betabinomial", "phytip", "blocked_cv", :result, ""),
    ("betabinomial", "same2", "bic", :result, ""),
    ("betabinomial", "same2", "blocked_cv", :result, ""),
    ("compoisson", "cross2", "bic", :refused, "ArgumentError: structured COM-Poisson rank selection requires criterio"),
    ("compoisson", "cross2", "blocked_cv", :refused, "ArgumentError: both structured COM-Poisson source projections must match site_groups"),
    ("compoisson", "cross3", "bic", :refused, "ArgumentError: structured COM-Poisson rank selection requires criterio"),
    ("compoisson", "cross3", "blocked_cv", :refused, "ArgumentError: structured COM-Poisson requires two distinctly named co"),
    ("compoisson", "one", "bic", :refused, "ArgumentError: structured COM-Poisson rank selection requires criterio"),
    ("compoisson", "one", "blocked_cv", :refused, "ArgumentError: structured COM-Poisson requires two distinctly named co"),
    ("compoisson", "phytip", "bic", :refused, "ArgumentError: structured COM-Poisson rank selection requires criterio"),
    ("compoisson", "rep2", "blocked_cv", :result, ""),
    ("compoisson", "same2", "bic", :refused, "ArgumentError: structured COM-Poisson rank selection requires criterio"),
    ("compoisson", "same2", "blocked_cv", :result, ""),
    ("deltagamma", "cross2", "bic", :refused, "ArgumentError: structured Delta rank selection requires a kernel sourc"),
    ("deltagamma", "cross2", "blocked_cv", :refused, "ArgumentError: structured Delta rank selection requires a kernel sourc"),
    ("deltagamma", "cross3", "bic", :refused, "ArgumentError: structured Delta rank selection requires a kernel sourc"),
    ("deltagamma", "cross3", "blocked_cv", :refused, "ArgumentError: structured Delta rank selection requires a kernel sourc"),
    ("deltagamma", "one", "bic", :refused, "ArgumentError: structured Delta rank selection requires a kernel sourc"),
    ("deltagamma", "one", "blocked_cv", :refused, "ArgumentError: structured Delta rank selection requires a kernel sourc"),
    ("deltagamma", "phytip", "bic", :result, ""),
    ("deltagamma", "phytip", "blocked_cv", :result, ""),
    ("deltagamma", "same2", "bic", :refused, "ArgumentError: structured Delta rank selection requires a kernel sourc"),
    ("deltagamma", "same2", "blocked_cv", :refused, "ArgumentError: structured Delta rank selection requires a kernel sourc"),
    ("gamma", "cross2", "bic", :result, ""),
    ("gamma", "cross2", "blocked_cv", :result, ""),
    ("gamma", "cross3", "bic", :result, ""),
    ("gamma", "cross3", "blocked_cv", :result, ""),
    ("gamma", "one", "bic", :result, ""),
    ("gamma", "one", "blocked_cv", :result, ""),
    ("gamma", "phytip", "bic", :result, ""),
    ("gamma", "phytip", "blocked_cv", :result, ""),
    ("gamma", "same2", "bic", :result, ""),
    ("gaussian", "cross2", "blocked_cv", :refused, "ArgumentError: masked Gaussian blocked CV requires one measurement col"),
    ("gaussian", "cross3", "blocked_cv", :refused, "ArgumentError: masked Gaussian blocked CV requires one measurement col"),
    ("gaussian", "one", "bic", :result, ""),
    ("gaussian", "one", "blocked_cv", :result, ""),
    ("gaussian", "phytip", "bic", :result, ""),
    ("gaussian", "same2", "bic", :result, ""),
    ("gaussian", "same2", "blocked_cv", :result, ""),
    ("gaussianfixed", "cross2", "blocked_cv", :refused, "ArgumentError: masked Gaussian blocked CV requires one measurement col"),
    ("gaussianfixed", "cross3", "blocked_cv", :refused, "ArgumentError: masked Gaussian blocked CV requires one measurement col"),
    ("gaussianfixed", "one", "bic", :result, ""),
    ("gaussianfixed", "one", "blocked_cv", :result, ""),
    ("gaussianfixed", "phytip", "bic", :result, ""),
    ("gaussianfixed", "phytip", "blocked_cv", :result, ""),
    ("gaussianfixed", "same2", "bic", :result, ""),
    ("gaussianfixed", "same2", "blocked_cv", :result, ""),
    ("hurdlepoisson", "cross2", "blocked_cv", :result, ""),
    ("hurdlepoisson", "cross3", "bic", :result, ""),
    ("hurdlepoisson", "cross3", "blocked_cv", :result, ""),
    ("hurdlepoisson", "one", "bic", :result, ""),
    ("hurdlepoisson", "one", "blocked_cv", :result, ""),
    ("hurdlepoisson", "phytip", "bic", :result, ""),
    ("hurdlepoisson", "phytip", "blocked_cv", :result, ""),
    ("hurdlepoisson", "same2", "bic", :result, ""),
    ("hurdlepoisson", "same2", "blocked_cv", :result, ""),
    ("linkgammainv", "cross2", "bic", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("linkgammainv", "cross2", "blocked_cv", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("linkgammainv", "cross3", "bic", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("linkgammainv", "cross3", "blocked_cv", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("linkgammainv", "one", "bic", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("linkgammainv", "one", "blocked_cv", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("linkgammainv", "phytip", "bic", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("linkgammainv", "phytip", "blocked_cv", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("linkgammainv", "same2", "bic", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("linkgammainv", "same2", "blocked_cv", :refused, "ArgumentError: link is available for structured ordinal, binomial, zer"),
    ("mixbetagam", "cross2", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixbetagam", "cross2", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixbetagam", "cross3", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixbetagam", "cross3", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixbetagam", "one", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixbetagam", "one", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixbetagam", "phytip", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixbetagam", "phytip", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixbetagam", "same2", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixbetagam", "same2", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "cross2", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "cross2", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "cross3", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "cross3", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "one", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "one", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "phytip", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "phytip", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "same2", "bic", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgnb1", "same2", "blocked_cv", :refused, "ArgumentError: mixed structured rank selection supports Normal, Poisso"),
    ("mixgp", "cross3", "bic", :result, ""),
    ("mixgp", "cross3", "blocked_cv", :result, ""),
    ("mixgp", "one", "blocked_cv", :result, ""),
    ("mixgp", "phytip", "bic", :result, ""),
    ("mixgp", "phytip", "blocked_cv", :result, ""),
    ("mixgp", "same2", "bic", :result, ""),
    ("mixgp", "same2", "blocked_cv", :result, ""),
    ("nb1", "cross2", "blocked_cv", :result, ""),
    ("nb1", "cross3", "bic", :result, ""),
    ("nb1", "cross3", "blocked_cv", :result, ""),
    ("nb1", "one", "bic", :result, ""),
    ("nb1", "phytip", "bic", :result, ""),
    ("nb1", "phytip", "blocked_cv", :result, ""),
    ("nb1", "same2", "bic", :result, ""),
    ("nb1", "same2", "blocked_cv", :result, ""),
    ("nb2", "cross2", "bic", :result, ""),
    ("nb2", "cross2", "blocked_cv", :result, ""),
    ("nb2", "cross3", "bic", :result, ""),
    ("nb2", "cross3", "blocked_cv", :result, ""),
    ("nb2", "one", "bic", :result, ""),
    ("nb2", "one", "blocked_cv", :result, ""),
    ("nb2", "phytip", "bic", :result, ""),
    ("nb2", "phytip", "blocked_cv", :result, ""),
    ("nb2", "same2", "bic", :result, ""),
    ("nb2", "same2", "blocked_cv", :result, ""),
    ("poisson", "cross2", "bic", :result, ""),
    ("poisson", "cross3", "bic", :result, ""),
    ("poisson", "cross3", "blocked_cv", :result, ""),
    ("poisson", "one", "bic", :result, ""),
    ("poisson", "one", "blocked_cv", :result, ""),
    ("poisson", "phytip", "bic", :result, ""),
    ("poisson", "phytip", "blocked_cv", :result, ""),
    ("poisson", "same2", "bic", :result, ""),
    ("poisson", "same2", "blocked_cv", :result, ""),
    ("tweedie", "cross2", "bic", :refused, "ArgumentError: structured Tweedie rank selection requires a kernel sou"),
    ("tweedie", "cross2", "blocked_cv", :refused, "ArgumentError: structured Tweedie rank selection requires a kernel sou"),
    ("tweedie", "cross3", "bic", :refused, "ArgumentError: structured Tweedie rank selection requires a kernel sou"),
    ("tweedie", "cross3", "blocked_cv", :refused, "ArgumentError: structured Tweedie rank selection requires a kernel sou"),
    ("tweedie", "one", "bic", :refused, "ArgumentError: structured Tweedie rank selection requires a kernel sou"),
    ("tweedie", "one", "blocked_cv", :refused, "ArgumentError: structured Tweedie rank selection requires a kernel sou"),
    ("tweedie", "phytip", "bic", :result, ""),
    ("tweedie", "phytip", "blocked_cv", :result, ""),
    ("tweedie", "same2", "bic", :refused, "ArgumentError: structured Tweedie rank selection requires a kernel sou"),
    ("tweedie", "same2", "blocked_cv", :refused, "ArgumentError: structured Tweedie rank selection requires a kernel sou"),
    ("zip", "cross2", "bic", :result, ""),
    ("zip", "cross2", "blocked_cv", :result, ""),
    ("zip", "cross3", "bic", :result, ""),
    ("zip", "cross3", "blocked_cv", :result, ""),
    ("zip", "one", "bic", :result, ""),
    ("zip", "one", "blocked_cv", :result, ""),
    ("zip", "phytip", "bic", :result, ""),
    ("zip", "phytip", "blocked_cv", :result, ""),
    ("zip", "same2", "bic", :result, ""),
    ("zip", "same2", "blocked_cv", :result, ""),
]

@testset "Rank selection table cells" begin
    for (fid, shape, score, expect, pattern) in BT_CELLS
        kind, text = bt_run(fid, shape, score)
        label = "$fid $shape $score"
        if expect == :refused
            @test (label, kind) == (label, :refused)
            @test (label, occursin(pattern, text), text) == (label, true, text)
        else
            @test (label, kind, text) == (label, :result, "")
        end
    end
end

@testset "COM-Poisson routes (tiny data, no optimiser iterations)" begin
    Y = Matrix{Union{Missing,Int}}([1 3 0 2 1 4 2 1 3 2 0 3 4 2 1 2;
                                  2 1 1 1 0 2 1 3 0 2 3 2 1 4 2 3;
                                  0 1 2 3 0 1 1 2 2 3 0 2 1 1 0 4])
    ids = repeat(1:8; inner=2)
    site_groups = ["site-$i" for i in ids]
    folds = repeat([:one, :two]; inner=8)
    K = [0.55^abs(i - j) for i in 1:8, j in 1:8]
    K2 = [0.25^abs(i - j) for i in 1:8, j in 1:8]
    phy = SourceCovariance(K; groups=ids, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 8, 8); groups=ids, name=:tip, mode=:indep)
    other = SourceCovariance(K2; groups=ids, name=:other, mode=:indep)
    args = (; family=G.COMPoisson(), ranks=(tip=[0], phy=[0]), criterion=:blocked_cv, site_groups, folds, iterations=0)
    message(f) = try; f(); ""; catch e; sprint(showerror, e); end

    # Both covariance pairs use the same unit grouping as the blocked folds.
    for second_source in (tip, other)
        expected_ranks = NamedTuple{(:phy, second_source.name)}((0, 0))
        res = select_lv(Y, [phy, second_source]; args..., ranks=map(rank -> [rank], expected_ranks))
        @test res.criterion === :blocked_cv
        @test !res.complete && !res.provisional && res.best === nothing
        attempt = only(res.attempts)
        @test attempt.ranks == expected_ranks
        @test attempt.status === :incomplete && ismissing(attempt.blocked_cv)
        @test getproperty.(attempt.folds, :fold) == [:one, :two]
        @test getproperty.(attempt.folds, :n_train) == getproperty.(attempt.folds, :n_held) == [24, 24]
        @test getproperty.(attempt.folds, :groups_train) == getproperty.(attempt.folds, :groups_held) == [4, 4]
        @test all(row -> ismissing(row.log_score) && occursin("gradient tolerance", row.message), attempt.folds)
    end

    # One source and information scores are outside the blocked two-source fit.
    @test occursin("requires two distinctly named covariance sources",
                   message(() -> select_lv(Y, [phy]; args..., ranks=(phy=[0],))))
    @test occursin("requires criterion=:blocked_cv", message(() -> select_lv(Y, [phy, tip]; args..., criterion=:aic)))
end

# Accepted-route cells that took more than 2.5 seconds each (3 to 30 seconds in a
# timing run on a loaded machine). Every one of them scores the candidates.
const BT_SLOW_CELLS = [
    ("betabinomial", "cross2", "bic"), ("betabinomial", "cross2", "blocked_cv"), ("betabinomial", "one", "bic"),
    ("gamma", "same2", "blocked_cv"), ("gaussian", "cross2", "bic"), ("gaussian", "cross3", "bic"),
    ("gaussian", "phytip", "blocked_cv"), ("gaussianfixed", "cross2", "bic"), ("gaussianfixed", "cross3", "bic"),
    ("hurdlepoisson", "cross2", "bic"), ("mixgp", "cross2", "bic"), ("mixgp", "cross2", "blocked_cv"),
    ("mixgp", "one", "bic"), ("nb1", "cross2", "bic"), ("nb1", "one", "blocked_cv"), ("poisson", "cross2", "blocked_cv"),
]

@testset "Rank selection table cells: slower accepted routes" begin
    for (fid, shape, score) in BT_SLOW_CELLS
        kind, text = bt_run(fid, shape, score)
        label = "$fid $shape $score"
        @test (label, kind, text) == (label, :result, "")
    end
end

# Cells whose three-score probe took more than three seconds in one run. They are
# not repeated with aic and bic_sites.
const BT_INFO_SKIPPED = Set([
    ("gamma", "one"), ("zip", "cross2"), ("mixgp", "same2"), ("deltagamma", "phytip"), ("hurdlepoisson", "cross3"),
    ("nb1", "cross3"), ("gaussian", "cross2"), ("mixgp", "cross3"), ("gaussianfixed", "cross3"), ("gaussian", "cross3"),
    ("gaussian", "one"), ("betabinomial", "cross3"), ("gaussianfixed", "one"),
])

@testset "Rank selection table cells: aic and bic_sites take the same route as bic" begin
    expected = Dict((f, s) => (e, p) for (f, s, sc, e, p) in BT_CELLS if sc == "bic")
    cells = sort!(collect(setdiff(keys(expected), BT_INFO_SKIPPED)))
    @test length(cells) >= 40
    for (fid, shape) in cells, score in ("aic", "bic_sites")
        e, pattern = expected[(fid, shape)]
        kind, text = bt_run(fid, shape, score)
        label = "$fid $shape $score"
        if e == :refused
            @test (label, kind) == (label, :refused)
            @test (label, occursin(replace(pattern, "by bic" => "by $score"), text), text) == (label, true, text)
        else
            @test (label, kind, text) == (label, :result, "")
        end
    end
end

@testset "Rank selection table cells: families outside the table are refused by name" begin
    for (fid, name) in (("multinomial", "Multinomial"), ("orderedbeta", "OrderedBeta")),
        shape in ("one", "cross2", "phytip"), score in ("bic", "blocked_cv")
        kind, text = bt_run(fid, shape, score)
        label = "$fid $shape $score"
        @test (label, kind) == (label, :refused)
        @test (label, occursin("Named rank selection cannot score $name by $score", text), text) == (label, true, text)
    end
end

@testset "Rank selection table cells: crossed counts with a missing response or a one-trial cell" begin
    # R refuses crossed NB1, NB2 and beta-binomial counts with a missing response.
    # Julia accepts them: the information scores return a result. On these small
    # datasets NB2 and beta-binomial already record failed folds in blocked CV
    # with no missing response, so the failed folds are not caused by the missing
    # cell. NB1 scores every fold on the complete data; with the cell at (1, 3)
    # it records failed folds (with the cell at another position it did not).
    drop_cell(Y, N) = (Z = Matrix{Union{Missing,Float64}}(Y); Z[1, 3] = missing; (Z, N))
    failed_folds(res) = [f for a in res.attempts for f in a.folds if f.message !== nothing]
    for fid in ("nb1", "nb2", "betabinomial")
        label = "$fid cross2 blocked_cv"
        kind0, res0 = bt_run(fid, "cross2", "blocked_cv"; detail=true)
        @test ("$label complete data", kind0) == ("$label complete data", :result)
        if kind0 == :result
            if fid == "nb1"
                @test ("$label complete data", res0.complete, isempty(failed_folds(res0))) == ("$label complete data", true, true)
            else
                @test ("$label complete data", res0.complete, !isempty(failed_folds(res0)), res0.best === nothing) == ("$label complete data", false, true, true)
            end
        end
        kind, res = bt_run(fid, "cross2", "blocked_cv"; hook=drop_cell, detail=true)
        @test ("$label missing response", kind) == ("$label missing response", :result)
        if kind == :result
            @test ("$label missing response", res.complete, res.best === nothing) == ("$label missing response", false, true)
            @test ("$label missing response", !isempty(failed_folds(res))) == ("$label missing response", true)
        end
        kind, _ = bt_run(fid, "cross2", "bic"; hook=drop_cell)
        @test ("$fid cross2 bic missing response", kind) == ("$fid cross2 bic missing response", :result)
    end
    # With the second trait missing in the seventh column, NB1 scores every fold and
    # returns a winner, while NB2 and beta-binomial still record failed folds, as the
    # guides state (4 and 2 failed folds).
    drop_cell_27(Y, N) = (Z = Matrix{Union{Missing,Float64}}(Y); Z[2, 7] = missing; (Z, N))
    for (fid, nfailed) in (("nb1", 0), ("nb2", 4), ("betabinomial", 2))
        label = "$fid cross2 blocked_cv cell (2, 7)"
        kind, res = bt_run(fid, "cross2", "blocked_cv"; hook=drop_cell_27, detail=true)
        @test (label, kind) == (label, :result)
        if kind == :result
            @test (label, length(failed_folds(res)), res.best === nothing) ==
                  (label, nfailed, nfailed > 0)
        end
    end
    # One trial in a cell: both languages stop with an error before any fit.
    one_trial(Y, N) = (N2 = copy(N); N2[1, 3] = 1; Y2 = copy(Y); Y2[1, 3] = min(Y2[1, 3], 1); (Y2, N2))
    for score in ("bic", "blocked_cv")
        kind, text = bt_run("betabinomial", "cross2", score; hook=one_trial)
        @test (score, kind) == (score, :refused)
        @test (score, occursin("requires at least 2 exactly representable integer trials", text)) == (score, true)
    end
end
