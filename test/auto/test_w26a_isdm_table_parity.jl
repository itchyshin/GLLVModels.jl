module TestW26AIsdmTableParity

using Test
using GLLVModels
using Distributions: Poisson, Binomial

const FAMILY = isdm_sources(counts = Poisson(), survey = (Binomial(), CLogLogLink()))
const FORMULA = :(value ~ 0 + trait + offset(support) +
                  latent(0 + trait | cell_id, d = 1, unique = FALSE))
const DATA = (trait = repeat(["a", "a", "b", "b"], 2),
              cell_id = repeat(["u", "v"], 4),
              isdm_source = repeat(["counts", "survey"], inner = 4),
              value = [3.0, 2, 4, 1, 1, 0, 1, 0], support = zeros(8),
              trials = [0.0, 2, 3, 4, 1, 1, 1, 1], w = fill(0.5, 8))

table(data = DATA; family = FAMILY, kwargs...) =
    isdm_table(FORMULA, data; family = family, kwargs...)

@testset "iSDM table column names" begin
    base = table()
    @test base isa IsdmTable
    @test base.admitted
    @test base.n_trials == ones(Int, 8)
    for t in (table(trait = :trait, unit = :cell_id),
              table(trait = "trait", unit = SubString("cell_id!", 1, 7)))
        @test t.trait === :trait
        @test t.unit === :cell_id
        @test t.X == base.X
        @test t.trait_id == base.trait_id
        @test t.rows_by_unit == base.rows_by_unit
    end
    renamed = merge(DATA, (species = DATA.trait, site = DATA.cell_id))
    f = :(value ~ 0 + species + offset(support) +
          latent(0 + species | site, d = 1, unique = FALSE))
    t = isdm_table(f, renamed; family = FAMILY, trait = "species", unit = "site")
    @test (t.trait, t.unit) == (:species, :site)
    @test t.X == base.X
    for bad in ("", " \t\n", "unknown", 42)
        @test_throws ArgumentError table(trait = bad)
        @test_throws ArgumentError table(unit = bad)
    end
end

@testset "iSDM trial counts and response filtering" begin
    for input in (:trials, "trials", DATA.trials, Tuple(DATA.trials))
        nt = table(n_trials = input).n_trials
        @test nt isa Vector{Int}
        @test nt == DATA.trials
    end
    for bad in (0.5, Inf, NaN, missing, "1", big(typemax(Int)) + 1)
        v = Any[DATA.trials...]
        v[1] = bad
        @test_throws ArgumentError table(n_trials = v)
    end
    for bad in (0, 2)
        v = copy(DATA.trials)
        v[end] = bad
        @test_throws r"only single-trial detection rows" table(n_trials = v)
    end
    d = merge(DATA, (value = [DATA.value[1:4]; NaN; DATA.value[6:end]],
                     trials = [DATA.trials[1:4]; Inf; DATA.trials[6:end]]))
    kept = [0, 2, 3, 4, 1, 1, 1]
    for input in ("trials", d.trials, kept)
        t = @test_logs (:warn, r"dropped 1 row") table(d; n_trials = input)
        @test t.n_trials == kept
    end
end

@testset "iSDM row inputs and weight restrictions" begin
    for bad in ("", "  ", :absent, "absent", 1, ones(7), ones(9), :trait)
        @test_throws ArgumentError table(n_trials = bad)
        @test_throws ArgumentError table(weights = bad)
    end
    for bad in (-1, Inf, NaN, missing, "1")
        w = Any[DATA.w...]
        w[2] = bad
        @test_throws r"finite non-negative" table(weights = w)
    end
    for w in (:w, "w", DATA.w, zeros(8))
        @test_throws r"`weights` is not admitted" table(weights = w)
    end
    counts = isdm_sources(counts = Poisson(), survey = Poisson())
    @test !table(family = counts).admitted
    @test_throws r"`weights` is not available" table(family = counts, weights = :w)
end

@testset "iSDM n_trials containers that were accepted before stay accepted" begin
    base = table(n_trials = DATA.trials)
    @test table(n_trials = reshape(DATA.trials, :, 1)).n_trials == base.n_trials
    @test table(n_trials = (x for x in DATA.trials)).n_trials == base.n_trials
end

end
