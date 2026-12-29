# Temporal covariance source (gllvmTMB P1 port, slice 1).
#
# Constructors, the temporal pre-pass (R/temporal.R:100-453 at gllvmTMB
# 9539352f6) and the error type. The likelihood lives in
# `temporal_likelihood.jl`, the fitter in `temporal_fit.jl`, and the helpers in
# `temporal_methods.jl`. Design: docs/design/temporal-port-spec.md.

import StatsModels
import Tables

const _TEMPORAL_ACTION = "See `temporal_latent()` for the admitted temporal workflow."

# AR1 gaps and lags are Int64 powers of the persistence: a difference of 2^63 or more
# between two occasions of one series does not fit. The occasions themselves have no limit.
const _TEMPORAL_AR1_GAP_LIMIT = 2.0^63

"""
    TemporalContractError(message, kind)

Error thrown by every temporal refusal. `message` is gllvmTMB's message with
the cli markup removed. `kind` is the R condition class: the specific class R
attaches (for example `:gllvmTMB_temporal_forecast_mode`) or `:rlang_error`
when R attaches none, so tests can match on class as R's tests do.
"""
struct TemporalContractError <: Exception
    message::String
    kind::Symbol
end

Base.showerror(io::IO, e::TemporalContractError) =
    print(io, "TemporalContractError (", e.kind, "): ", e.message)

# Mirror of `.temporal_abort`: the standard action line is appended only when
# the message carries no action line of its own.
function _temporal_abort(message::AbstractString; kind::Symbol=:rlang_error,
        info=nothing, action=_TEMPORAL_ACTION)
    parts = String[message]
    info === nothing || push!(parts, String(info))
    action === nothing || push!(parts, String(action))
    throw(TemporalContractError(join(parts, "\n"), kind))
end

"""
    TemporalTerm

Marker for one temporal covariance source, returned by [`temporal_indep`](@ref),
[`temporal_dep`](@ref) and [`temporal_latent`](@ref). Fields: `formula` (the
bar expression, for example `:(0 + trait | series)`), `time` (the time column),
`mode` (`:indep`, `:dep` or `:latent`), `d` (`1` for `:latent`, else
`nothing`), `unique` (always `true` for `:indep`, the user flag for
`:latent`, `false` for `:dep`), `structure` (`:ar1` or `:ou`) and `replicate`
(a column name or `nothing`). It mirrors gllvmTMB's `gllvmTMB_temporal`
marker list.
"""
struct TemporalTerm
    formula::Expr
    time::Symbol
    mode::Symbol
    d::Union{Nothing,Int}
    unique::Bool
    structure::Symbol
    replicate::Union{Nothing,Symbol}
end

function _fit_wide_temporal(formula::Expr, data, temporal; unit=nothing,
                            start=nothing, g_tol::Real=1e-6, iterations::Integer=500)
    temporal isa TemporalTerm ||
        throw(ArgumentError("temporal must be a TemporalTerm from temporal_indep, temporal_dep or temporal_latent."))
    length(formula.args) == 3 && formula.args[3] === 1 ||
        throw(ArgumentError("Use responses(a, b, c) ~ 1 for wide temporal data."))
    responses, _, _, _ = _wide_latent_terms(formula, Normal())
    labels = [term.label for term in responses]
    bar = temporal.formula
    bar.args[2] === 1 && bar.args[3] isa Symbol ||
        throw(ArgumentError("Use temporal_$(temporal.mode)(:(1 | series); time = :occasion) for wide data."))
    series = bar.args[3]
    columns = Tables.columntable(data)
    unit = isnothing(unit) ? series : unit
    unit isa Union{Symbol,AbstractString} || throw(ArgumentError("unit must name a column."))
    unit = Symbol(unit)
    keys = unique(collect((series, temporal.time, unit,
                           isnothing(temporal.replicate) ? series : temporal.replicate)))
    isempty(intersect(labels, keys)) ||
        throw(ArgumentError("Response columns must differ from the unit, series, time and replicate columns."))
    for key in [keys; labels]
        hasproperty(columns, key) ||
            throw(ArgumentError("data is missing wide temporal column `$key`."))
    end
    :response in keys &&
        throw(ArgumentError("Rename the `response` metadata column. Wide temporal fits use `response` for the output labels."))
    rows = length(getproperty(columns, series))
    for key in [keys; labels]
        length(getproperty(columns, key)) == rows ||
            throw(ArgumentError("Wide temporal column `$key` must have $rows rows."))
    end

    response_key = :response
    value_key = :value in keys ? gensym(:value) : :value
    stacked = NamedTuple{Tuple(keys)}(Tuple(repeat(getproperty(columns, key); inner=length(labels))
                                            for key in keys))
    wide_responses = [getproperty(columns, label) for label in labels]
    long = merge(stacked, NamedTuple{(response_key, value_key)}((
        repeat(string.(labels); outer=rows), [value for row in zip(wide_responses...) for value in row],
    )))
    fixed = StatsModels.ConstantTerm(0) + StatsModels.Term(response_key)
    long_formula = StatsModels.FormulaTerm(StatsModels.Term(value_key), fixed)
    long_bar = Expr(:call, :|, Expr(:call, :+, 0, response_key), series)
    long_term = TemporalTerm(long_bar, temporal.time, temporal.mode, temporal.d, temporal.unique,
                             temporal.structure, temporal.replicate)
    return gllvm(long_formula, long; temporal=long_term, response=response_key, unit,
                 start, g_tol, iterations)
end

function Base.show(io::IO, t::TemporalTerm)
    print(io, "temporal_", t.mode, "(", t.formula, ", time = ", t.time,
        ", structure = :", t.structure)
    t.replicate === nothing || print(io, ", replicate = ", t.replicate)
    t.mode === :latent && print(io, ", d = ", t.d, ", unique = ", t.unique)
    print(io, ")")
end

function _temporal_marker(formula, time, mode::Symbol; d=nothing, unique=false,
        structure=:ar1, replicate=nothing)
    # Name the marker the user called in the closing action line; for
    # `temporal_latent()` this is the default `_TEMPORAL_ACTION`, byte for byte.
    action = "See `temporal_$(mode)()` for the admitted temporal workflow."
    if !(formula isa Expr && formula.head === :call && length(formula.args) == 3 &&
         formula.args[1] === :|)
        _temporal_abort("A temporal covariance term requires a formula of the form `0 + trait | series`.";
            action=action)
    end
    time isa Symbol || _temporal_abort("`time` must be a bare column name."; action=action)
    replicate === nothing || replicate isa Symbol ||
        _temporal_abort("`replicate` must be NULL or a bare column name."; action=action)
    if mode === :latent && !(d isa Real && !(d isa Bool) && isfinite(d) && d == 1)
        _temporal_abort("`temporal_latent()` currently supports rank one only (`d = 1`).")
    end
    s = structure isa AbstractString ? Symbol(structure) : structure
    s isa Symbol && s in (:ar1, :ou) ||
        _temporal_abort("`structure` must be either \"ar1\" or \"ou\"."; action=action)
    unique isa Bool || _temporal_abort("`unique` must be TRUE or FALSE."; action=action)
    return TemporalTerm(formula, time, mode, mode === :latent ? 1 : nothing,
        mode === :latent ? unique : mode === :indep, s, replicate)
end

"""
    temporal_indep(formula, time; structure = :ar1, replicate = nothing)
    temporal_indep(formula; time, structure = :ar1, replicate = nothing)

Temporal source with a separate AR1 or OU process for each trait:
`Sigma_T = diag(psi_1, ..., psi_p)`. `formula` is the quoted bar
`:(0 + response | series)`; `time` names the occasion column (integer-valued
for AR1, which keeps its gaps as integer powers; elapsed numeric time for
OU). `replicate` optionally names the column that distinguishes repeated
measurements at a series-occasion-trait cell. Twin of gllvmTMB's
`temporal_indep()`; see [`fit_temporal_gllvm`](@ref).
"""
temporal_indep(formula, time; structure=:ar1, replicate=nothing) =
    _temporal_marker(formula, time, :indep; structure=structure, replicate=replicate)

temporal_indep(formula; time, structure=:ar1, replicate=nothing) =
    temporal_indep(formula, time; structure=structure, replicate=replicate)

"""
    temporal_dep(formula, time; structure = :ar1, replicate = nothing)
    temporal_dep(formula; time, structure = :ar1, replicate = nothing)

Temporal source whose AR1 or OU process has an unstructured trait covariance
`Sigma_T = L L'` with a free lower-triangular `p × p` factor `L`. Arguments
as in [`temporal_indep`](@ref). Twin of gllvmTMB's `temporal_dep()`.
"""
temporal_dep(formula, time; structure=:ar1, replicate=nothing) =
    _temporal_marker(formula, time, :dep; structure=structure, replicate=replicate)

temporal_dep(formula; time, structure=:ar1, replicate=nothing) =
    temporal_dep(formula, time; structure=structure, replicate=replicate)

"""
    temporal_latent(formula, time; d = 1, structure = :ar1, replicate = nothing,
                    unique = false)
    temporal_latent(formula; time, d = 1, structure = :ar1, replicate = nothing,
                    unique = false)

Temporal source with rank-one trait loadings: `Sigma_T = lambda lambda'`,
plus `diag(psi)` when `unique = true`. The diagonal `psi` part follows the
same AR1 or OU process across occasions; it is not independent occasion noise.
Only `d = 1` is admitted, as in gllvmTMB P1. Twin of gllvmTMB's
`temporal_latent()`.
"""
temporal_latent(formula, time; d=1, structure=:ar1, replicate=nothing, unique=false) =
    _temporal_marker(formula, time, :latent; d=d, unique=unique, structure=structure,
        replicate=replicate)

temporal_latent(formula; time, d=1, structure=:ar1, replicate=nothing, unique=false) =
    temporal_latent(formula, time; d=d, structure=structure, replicate=replicate, unique=unique)

# ---------------------------------------------------------------------------
# Pre-pass (R/temporal.R:100-453)
# ---------------------------------------------------------------------------

"""
    TemporalOrdinaryTier

Internal description of one ordinary covariance term beside the temporal
source (temporal port slice 2): `level` is `:B` (the stable `unit` tier) or
`:W` (the `unit_obs` tier); `kind` is `:indep`, `:dep` or `:latent`; `rank`
is `0`, `p` or `d`; `diag` is true when the tier carries trait-specific
variances (`indep`, or `latent` with `unique = true`); `group` is the column.
The trait covariance is `Lambda Lambda'` (rank > 0) plus `diag(exp(2 theta))`
(`diag`), as gllvmTMB's `theta_rr_B` / `theta_diag_B` (and `_W`) blocks.
"""
struct TemporalOrdinaryTier
    level::Symbol
    kind::Symbol
    rank::Int
    diag::Bool
    group::Symbol
end

"""
    TemporalComposition

Internal record of the ordinary terms composed with the temporal source:
the `B` (unit) and `W` (unit_obs) tiers, the `(1 | group)` random-intercept
group (`re_int`), per-row one-based level ids for each, the `unit` and
`unit_obs` columns, the raw `structure` terms (for a refit), and
`sigma_fixed`: the residual SD fixed by gllvmTMB's per-row suppression rule
(R/fit-multi.R:6959-6967), or `nothing` when `log_sigma_eps` is free.
"""
struct TemporalComposition
    B::Union{Nothing,TemporalOrdinaryTier}
    W::Union{Nothing,TemporalOrdinaryTier}
    re_int::Union{Nothing,Symbol}
    unit_col::Union{Nothing,Symbol}
    unit_obs_col::Union{Nothing,Symbol}
    unit_levels::Vector{String}
    unit_id::Vector{Int}
    unit_obs_levels::Vector{String}
    unit_obs_id::Vector{Int}
    re_int_id::Vector{Int}
    sigma_fixed::Union{Nothing,Float64}
    terms::Vector{Any}
end

const _TEMPORAL_NO_COMPOSITION = TemporalComposition(nothing, nothing, nothing, nothing,
    nothing, String[], Int[], String[], Int[], Int[], nothing, Any[])

_temporal_composed(c::TemporalComposition) = c.B !== nothing || c.W !== nothing || c.re_int !== nothing

"""
    TemporalSpec

Internal state index built by the temporal pre-pass. States are the ordered
`(series, time)` pairs (`pair_table`, sorted by series label then time, as R
orders them). `state_id` and `trait_id` are one-based per data row;
`predecessor` is one-based per state with `0` at a series start; `gap` holds
integer AR1 gaps and `elapsed` numeric OU gaps (both `0` at a series start).
`composition` is the [`TemporalComposition`](@ref GLLVModels.TemporalComposition)
of ordinary unit / unit_obs terms (none after the pre-pass; set by the fit).
"""
struct TemporalSpec
    mode::Symbol
    structure::Symbol
    rank::Int
    unique::Bool
    workflow::Symbol
    series_col::Symbol
    time_col::Symbol
    trait_col::Symbol
    replicate_col::Union{Nothing,Symbol}
    traits::Vector{String}
    pair_table::NamedTuple{(:pair_id, :series, :time),Tuple{Vector{String},Vector{String},Vector{Float64}}}
    state_id::Vector{Int}
    trait_id::Vector{Int}
    predecessor::Vector{Int}
    gap::Vector{Int}
    elapsed::Vector{Float64}
    row_series::Vector{String}
    row_time::Vector{Float64}
    composition::TemporalComposition
end

_temporal_isna(x) = x === missing || x === nothing || (x isa AbstractFloat && isnan(x))

# R's as.character() of a numeric occasion in a pair id.
_temporal_time_label(t::Real) = isinteger(t) && abs(t) < 1e15 ? string(Int(t)) : string(Float64(t))

const _TEMPORAL_SOURCE_HEADS = r"^(phylo|animal|spatial|kernel|meta_|propto$|equalto$|spde$)"
const _TEMPORAL_PROVIDER_HEADS = r"^(latent|indep|dep|unique|scalar|animal_|phylo_|spatial_|kernel_|meta_|rr$|diag$|propto$|equalto$|spde$)"

function _temporal_structure_heads(structure)
    heads = String[]
    walk(x) = if x isa Expr
        if x.head === :call && x.args[1] isa Symbol
            push!(heads, String(x.args[1]))
        end
        foreach(walk, x.args)
    end
    foreach(walk, structure)
    return heads
end

function _parse_temporal_term(term::TemporalTerm, cols::NamedTuple; trait::Symbol,
        response::Symbol, structure=Expr[])
    # Name the marker the user called (`temporal_indep()`, `temporal_dep()` or
    # `temporal_latent()`) in every refusal that uses the default action line;
    # for `temporal_latent()` the text is the unchanged `_TEMPORAL_ACTION`.
    marker = "temporal_" * String(term.mode)
    marker_action = "See `$(marker)()` for the admitted temporal workflow."
    abort(message; action=marker_action, kw...) =
        _temporal_abort(message; action=action, kw...)
    heads = _temporal_structure_heads(structure)
    n_marker = 1 + count(h -> h in ("temporal_indep", "temporal_dep", "temporal_latent"), heads)
    n_marker == 1 || abort("Only one temporal covariance term is supported in a model.")
    providers = unique(filter(h -> occursin(_TEMPORAL_PROVIDER_HEADS, h), heads))
    source_terms = filter(h -> occursin(_TEMPORAL_SOURCE_HEADS, h), providers)
    allowed_pair = term.mode === :indep && length(source_terms) == 1 &&
        source_terms[1] in ("kernel_indep", "phylo_indep", "animal_indep", "spatial_indep")
    if !allowed_pair && !isempty(source_terms)
        abort("A temporal covariance term cannot be combined with another covariance source in this version.";
            info="Found source provider(s): " * join(string.(source_terms, "()"), ", ") * ".",
            action="Use ordinary unit/unit_obs terms, or one of the admitted replicated AR1 `temporal_indep() + kernel_indep()`, `temporal_indep() + phylo_indep()`, `temporal_indep() + animal_indep()`, or `temporal_indep() + spatial_indep()` cells. Other temporal source pairs remain deferred.")
    end
    if !haskey(cols, response) || any(_temporal_isna, cols[response])
        abort("`$(marker)()` requires complete Gaussian response values.";
            info="Temporal panels are validated before ordinary missing-response handling.",
            action="Remove or impute missing responses before fitting this version.")
    end
    bar = term.formula
    bar.args[3] isa Symbol || abort("`$(marker)()` requires `0 + trait | series`.")
    lhs = replace(string(bar.args[2]), r"\s+" => "")
    if lhs != "0+" * String(trait)
        abort("`$(marker)()` requires one trait-intercept block `0 + $(trait) | series`.";
            info="The wide `traits(...)` interface is expanded to this form before temporal parsing.",
            action="For long data, use `$(marker)(0 + trait | series, time = occasion)`.")
    end
    series = bar.args[3]::Symbol
    time = term.time
    needed = [series, time, trait]
    missing_cols = filter(c -> !haskey(cols, c), needed)
    isempty(missing_cols) ||
        abort("Temporal data are missing column(s): " * join(String.(missing_cols), ", ") * ".")
    tcol = cols[time]
    if !all(x -> x isa Real && !(x isa Bool) && isfinite(x), tcol)
        abort("`time` must contain finite numeric occasions.")
    end
    times = Float64.(tcol)
    if term.structure === :ar1 && any(t -> t != floor(t), times)
        abort("AR1 `time` must contain finite integer-valued occasions.")
    end
    if any(_temporal_isna, cols[series]) || any(_temporal_isna, cols[trait])
        abort("Temporal series and trait identifiers must be complete.")
    end
    row_series = string.(cols[series])
    row_trait = string.(cols[trait])
    traits = sort(unique(row_trait))
    length(traits) >= 3 || abort("`$(marker)()` requires at least three traits.")
    series_levels = sort(unique(row_series))
    for s in series_levels
        occ = sort(unique(times[row_series .== s]))
        if length(occ) < 3 || any(diff(occ) .<= 0)
            abort("Each temporal series needs at least three strictly ordered occasions.")
        end
        # The likelihood takes the lag between any two occasions of a series, so the
        # largest one must fit; it stopped with a raw InexactError.
        if term.structure === :ar1 && occ[end] - occ[1] >= _TEMPORAL_AR1_GAP_LIMIT
            abort("AR1 `time` has a gap that is too large: two occasions of one series must differ by less than 2^63.";
                info="Series `$(s)` runs from $(occ[1]) to $(occ[end]).",
                action="Use a coarser time unit, or `structure = :ou` for elapsed time.")
        end
    end
    pairs = sort(unique(collect(zip(row_series, times))); by=x -> (x[1], x[2]))
    pair_series = String[p[1] for p in pairs]
    pair_time = Float64[p[2] for p in pairs]
    pair_id = [string(s, ".", _temporal_time_label(t)) for (s, t) in pairs]
    pair_index = Dict(p => i for (i, p) in enumerate(pairs))
    state_id = [pair_index[(row_series[o], times[o])] for o in eachindex(times)]
    trait_index = Dict(t => j for (j, t) in enumerate(traits))
    trait_id = [trait_index[t] for t in row_trait]
    n = length(times)

    workflow = :unreplicated
    rep = term.replicate
    if rep !== nothing
        haskey(cols, rep) || abort("`replicate` must name a column in `data`.")
        any(_temporal_isna, cols[rep]) && abort("`replicate` must be complete.")
        workflow = :replicated
        rlab = string.(cols[rep])
        keys = collect(zip(state_id, rlab, trait_id))
        length(unique(keys)) == n ||
            abort("Temporal data contain duplicate series--occasion--replicate--trait rows.")
        panel = Dict{Tuple{Int,String},Int}()
        for o in 1:n
            k = (state_id[o], rlab[o]); panel[k] = get(panel, k, 0) + 1
        end
        all(==(length(traits)), values(panel)) ||
            abort("Each temporal replicate must contain one complete trait panel.")
        per_state = zeros(Int, length(pairs))
        for o in 1:n; per_state[state_id[o]] += 1; end
        all(>=(2 * length(traits)), per_state) ||
            abort("Replicated temporal data require at least two measurements at every occasion.")
    else
        keys = collect(zip(state_id, trait_id))
        length(unique(keys)) == n ||
            abort("Repeated temporal observations require `replicate =` to distinguish measurements.")
        per_state = zeros(Int, length(pairs))
        for o in 1:n; per_state[state_id[o]] += 1; end
        all(==(length(traits)), per_state) ||
            abort("Unreplicated temporal data require one complete trait panel at every occasion.")
    end
    if allowed_pair
        if workflow !== :replicated || term.structure !== :ar1
            abort("The temporal cross-source cell requires replicated AR1 observations.";
                info="At zero persistence, unreplicated temporal diagonal variation cannot be separated from observation-level noise.",
                action="Supply `replicate = measurement` with at least two complete measurements at every series--occasion, and use `structure = :ar1`.")
        end
        throw(ArgumentError("temporal cross-source cells ($(source_terms[1])) are not implemented in GLLVModels.jl yet; see docs/design/temporal-port-spec.md section 7, Q1"))
    end
    S = length(pairs)
    predecessor = zeros(Int, S); gap = zeros(Int, S); elapsed = zeros(Float64, S)
    for s in 2:S
        if pair_series[s] == pair_series[s-1]
            predecessor[s] = s - 1
            d = pair_time[s] - pair_time[s-1]
            term.structure === :ar1 ? (gap[s] = Int(d)) : (elapsed[s] = d)
        end
    end
    p = length(traits)
    rank = term.mode === :dep ? p : term.mode === :latent ? 1 : 0
    return TemporalSpec(term.mode, term.structure, rank, term.unique, workflow, series,
        time, trait, rep, traits, (pair_id=pair_id, series=pair_series, time=pair_time),
        state_id, trait_id, predecessor, gap, elapsed, row_series, times,
        _TEMPORAL_NO_COMPOSITION)
end

# ---------------------------------------------------------------------------
# Ordinary unit / unit_obs terms beside the temporal source (slice 2).
# R admits `indep`, `dep` and `latent` at the unit and unit_obs levels and the
# `(1 | g)` random intercept (R/temporal.R:154-158), with the unit_obs nesting
# check (R/gllvmTMB.R:1178-1186), the series/unit partition check when a stable
# unit component is present (R/gllvmTMB.R:1253-1264), and the sigma_eps
# suppression rule (R/fit-multi.R:6959-6967).
# ---------------------------------------------------------------------------

function _temporal_same_partition(left, right)
    a = Dict{String,String}(); b = Dict{String,String}()
    for (l, r) in zip(string.(left), string.(right))
        get!(a, l, r) == r || return false
        get!(b, r, l) == l || return false
    end
    return true
end

function _temporal_level_ids(col)
    labels = string.(col)
    levels = sort(unique(labels))
    index = Dict(l => i for (i, l) in enumerate(levels))
    return levels, [index[l] for l in labels]
end

_temporal_trait_lhs(lhs, trait::Symbol) =
    lhs isa Expr && lhs.head === :call && length(lhs.args) == 3 && lhs.args[1] === :+ &&
    lhs.args[2] == 0 && lhs.args[3] === trait

function _temporal_term_error(ex, trait)
    throw(ArgumentError("`$(ex)` is not an ordinary term admitted beside a temporal source in " *
        "GLLVModels.jl. Use `indep(0 + $(trait) | g)`, `dep(0 + $(trait) | g)`, " *
        "`latent(0 + $(trait) | g, d = 1)` or `(1 | g)`, with `g` the `unit` or `unit_obs` column."))
end

# One ordinary term -> (kind, group, rank, diag); kind is :indep, :dep,
# :latent or :re_int. `rank` for :dep is filled in later (it is p).
function _temporal_ordinary_term(ex, trait::Symbol, p::Integer)
    ex isa Expr && ex.head === :call || _temporal_term_error(ex, trait)
    if ex.args[1] === :| && length(ex.args) == 3
        ex.args[2] == 1 && ex.args[3] isa Symbol || _temporal_term_error(ex, trait)
        return (:re_int, ex.args[3]::Symbol, 0, false)
    end
    head = ex.args[1]
    head in (:indep, :dep, :latent) || _temporal_term_error(ex, trait)
    length(ex.args) >= 2 || _temporal_term_error(ex, trait)
    bar = ex.args[2]
    (bar isa Expr && bar.head === :call && length(bar.args) == 3 && bar.args[1] === :| &&
        _temporal_trait_lhs(bar.args[2], trait) && bar.args[3] isa Symbol) ||
        _temporal_term_error(ex, trait)
    group = bar.args[3]::Symbol
    kwargs = Dict{Symbol,Any}()
    for a in ex.args[3:end]
        a isa Expr && a.head === :kw && a.args[1] isa Symbol || _temporal_term_error(ex, trait)
        kwargs[a.args[1]] = a.args[2]
    end
    allowed = head === :indep ? (:common,) : head === :dep ? () : (:d, :unique, :common)
    for k in keys(kwargs)
        k in allowed || throw(ArgumentError("$(head)(...) does not accept keyword `$(k)` beside a temporal source"))
    end
    if get(kwargs, :common, false) !== false
        throw(ArgumentError("`common = true` is not available for ordinary terms beside a temporal source in GLLVModels.jl"))
    end
    head === :indep && return (:indep, group, 0, true)
    head === :dep && return (:dep, group, p, false)
    d = get(kwargs, :d, 1)
    d isa Integer && !(d isa Bool) && 1 <= d <= p ||
        throw(ArgumentError("latent(...) rank `d` must be an integer between 1 and the number of traits ($(p))"))
    unique = get(kwargs, :unique, true)            # gllvmTMB's latent() default
    unique isa Bool || throw(ArgumentError("latent(...) `unique` must be a literal true or false"))
    return (:latent, group, Int(d), unique)
end

"""
    _temporal_composition(spec, structure, cols, y; unit, unit_obs) -> TemporalComposition

Resolve the ordinary terms in `structure` against the `unit` (default: the
temporal series column) and `unit_obs` columns, in R's check order: unit_obs
nesting, the series/unit partition when a stable unit component is present,
then the grouping of each term. Applies gllvmTMB's sigma_eps suppression
rule: when a unit or unit_obs diagonal term is at the per-row level and the
workflow is replicated, `sigma_eps` is fixed at `max(1e-3 sd(y), 1e-6)`.
"""
function _temporal_composition(spec::TemporalSpec, structure, cols::NamedTuple,
        y::AbstractVector; unit=nothing, unit_obs=nothing)
    unit === nothing || unit isa Symbol || throw(ArgumentError("`unit` must be a column name (Symbol) or nothing"))
    unit_obs === nothing || unit_obs isa Symbol || throw(ArgumentError("`unit_obs` must be a column name (Symbol) or nothing"))
    unit_col = unit === nothing ? spec.series_col : unit
    haskey(cols, unit_col) || throw(ArgumentError("`unit` column `$(unit_col)` is not in the data"))
    n = length(y)
    if unit_obs !== nothing
        haskey(cols, unit_obs) || throw(ArgumentError("`unit_obs` column `$(unit_obs)` is not in the data"))
        owner = Dict{String,String}()
        for (o, u) in zip(string.(cols[unit_obs]), string.(cols[unit_col]))
            get!(owner, o, u) == u || _temporal_abort(
                "Each `unit_obs` level must be nested inside one `unit` level.";
                action="Use a unit_obs identifier nested within unit.")
        end
    end
    terms = Any[ex for ex in structure]
    p = length(spec.traits)
    parsed = [_temporal_ordinary_term(ex, spec.trait_col, p) for ex in terms]
    stable = any(t -> t[2] === unit_col, parsed)
    if stable && !_temporal_same_partition(cols[spec.series_col], cols[unit_col])
        _temporal_abort("The temporal `series` column must have the same partition as `unit` when a stable unit covariance component is included.";
            info="Temporal states are separate from ordinary units, but the two components must index the same stable entities.",
            action="Use matching unit groups, even when their labels differ, or omit the stable-unit covariance component.")
    end
    B = nothing; W = nothing; re_int = nothing
    for (ex, (kind, group, rank, dg)) in zip(terms, parsed)
        if kind === :re_int
            re_int === nothing || throw(ArgumentError("only one `(1 | g)` term is admitted beside a temporal source in GLLVModels.jl"))
            haskey(cols, group) || throw(ArgumentError("`(1 | $(group))`: column `$(group)` is not in the data"))
            re_int = group
            continue
        end
        level = group === unit_col ? :B : (unit_obs !== nothing && group === unit_obs) ? :W : nothing
        if level === nothing
            supported = unit_obs === nothing ? "\"$(unit_col)\" (unit)" : "\"$(unit_col)\" (unit), \"$(unit_obs)\" (unit_obs)"
            throw(ArgumentError("Unsupported grouping \"$(group)\" for `$(ex)`. Supported groupings: $(supported). " *
                "If you meant the within-unit grouping, pass `unit_obs = :$(group)`."))
        end
        tier = TemporalOrdinaryTier(level, kind, rank, dg, group)
        if level === :B
            B === nothing || throw(ArgumentError("only one ordinary term per level is admitted beside a temporal source in GLLVModels.jl; found two at the unit level ($(unit_col))"))
            B = tier
        else
            W === nothing || throw(ArgumentError("only one ordinary term per level is admitted beside a temporal source in GLLVModels.jl; found two at the unit_obs level ($(unit_obs))"))
            W = tier
        end
    end
    unit_levels, unit_id = _temporal_level_ids(cols[unit_col])
    uo_levels, uo_id = unit_obs === nothing ? (String[], Int[]) : _temporal_level_ids(cols[unit_obs])
    re_id = re_int === nothing ? Int[] : _temporal_level_ids(cols[re_int])[2]
    per_row(tier, ids) = tier !== nothing && tier.diag &&
        length(unique(zip(spec.trait_id, ids))) == n
    sigma_fixed = nothing
    if (per_row(W, uo_id) || per_row(B, unit_id)) && spec.workflow !== :unreplicated
        sigma_fixed = max(1e-3 * std(y), 1e-6)
        level_lab = per_row(W, uo_id) ? unit_obs : unit_col
        @info "Auto-suppressing `sigma_eps`: `indep(0 + trait | $(level_lab))` is at the per-row level, so it already absorbs the observation residual. Fixed at $(round(sigma_fixed; sigdigits=3)) (~1/1000 of sd(y)) to keep the Gaussian density well-defined; the row-level residual variance is fully captured by the per-row diagonal term."
    end
    return TemporalComposition(B, W, re_int, unit_col, unit_obs, unit_levels, unit_id,
        uo_levels, uo_id, re_id, sigma_fixed, terms)
end

_temporal_with_composition(s::TemporalSpec, c::TemporalComposition) = TemporalSpec(s.mode,
    s.structure, s.rank, s.unique, s.workflow, s.series_col, s.time_col, s.trait_col,
    s.replicate_col, s.traits, s.pair_table, s.state_id, s.trait_id, s.predecessor, s.gap,
    s.elapsed, s.row_series, s.row_time, c)
