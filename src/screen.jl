# Pre-fit response screen: Julia twin of the binomial core of gllvmTMB's
# `screen_control()` / `screen_gllvmTMB()` / `screen_table()` (gllvmTMB c6a2bce,
# R/screen-gllvmTMB.R). Port of `.screen_binomial_traits`, `.screen_trait_status`,
# `.screen_binomial_pairs`, `.screen_pair_status`, `.screen_recommend_from_*`
# and `.screen_not_checked_traits`. Column names, status strings, action strings,
# messages and thresholds match R so tables compare cell by cell.
#
# Not ported (refused by name): `separation = "fixed"`, `known_groups`, affine
# response-dependency certificates, the formula/data front end, weights and
# `missing = miss_control()`; the R `design`, `units`, `response_dependencies`
# and `separation` tables, and the R `summary` table (which also counts design
# rows), are not produced.

"""
    ScreenControl

Thresholds for [`screen_gllvm`](@ref). Build with [`screen_control`](@ref).
"""
struct ScreenControl
    module_::Symbol
    rare_warn_n::Int
    rare_strong_n::Int
    prevalence_warn::NTuple{2,Float64}
    prevalence_strong::NTuple{2,Float64}
    phi_warn::Float64
    phi_strong::Float64
    discordant_warn_n::Int
    discordant_strong_n::Int
    hamming_rate_warn::Float64
end

function _screen_count(x, arg)
    (x isa Real && !(x isa Bool) && isfinite(x) && x >= 0) ||
        throw(ArgumentError("`$arg` must be a non-negative finite number."))
    return x
end

function _screen_prob(x, arg)
    (x isa Real && !(x isa Bool) && isfinite(x) && 0 <= x <= 1) ||
        throw(ArgumentError("`$arg` must be between 0 and 1."))
    return Float64(x)
end

function _screen_prob_pair(x, arg)
    (x isa Union{Tuple,AbstractVector} && length(x) == 2 &&
        all(v -> v isa Real && !(v isa Bool) && isfinite(v) && 0 <= v <= 1, x) &&
        x[1] < x[2]) ||
        throw(ArgumentError("`$arg` must be a length-two increasing pair between 0 and 1."))
    return (Float64(x[1]), Float64(x[2]))
end

# R: `as.integer(rare_warn_n)` truncates toward zero.
_screen_int(x) = trunc(Int, x)

"""
    screen_control(; module_ = :binomial, rare_warn_n = 10, rare_strong_n = 5,
                   prevalence_warn = (0.05, 0.95), prevalence_strong = (0.02, 0.98),
                   phi_warn = 0.90, phi_strong = 0.95,
                   discordant_warn_n = 10, discordant_strong_n = 5,
                   hamming_rate_warn = 0.01) -> ScreenControl

Thresholds for the pre-fit binomial screen [`screen_gllvm`](@ref); defaults and
validation follow gllvmTMB's `screen_control()`. R's `module` argument is spelled
`module_` here because `module` is a Julia keyword (`var"module" = :binomial` also works);
only `:binomial` exists. `separation` and
`separation_tolerance` (the fixed-design separation check, which needs a linear
program) are not implemented and raise `ArgumentError` if passed. Experimental.
"""
function screen_control(; module_::Union{Symbol,AbstractString} = :binomial,
                        rare_warn_n = 10, rare_strong_n = 5,
                        prevalence_warn = (0.05, 0.95), prevalence_strong = (0.02, 0.98),
                        phi_warn = 0.90, phi_strong = 0.95,
                        discordant_warn_n = 10, discordant_strong_n = 5,
                        hamming_rate_warn = 0.01, kwargs...)
    for k in keys(kwargs)
        if k === :module  # `module` is a reserved word: spell it `module_` or `var"module"`
            module_ = kwargs[k]
            continue
        end
        if k in (:separation, :separation_tolerance)
            throw(ArgumentError("`$k` is not implemented in the Julia screen (fixed-design " *
                "separation needs a linear program); it is only available in R."))
        end
        throw(ArgumentError("unknown keyword `$k` for `screen_control`."))
    end
    Symbol(module_) === :binomial ||
        throw(ArgumentError("`module` must be :binomial; got $(repr(module_))."))
    return ScreenControl(:binomial,
        _screen_int(_screen_count(rare_warn_n, "rare_warn_n")),
        _screen_int(_screen_count(rare_strong_n, "rare_strong_n")),
        _screen_prob_pair(prevalence_warn, "prevalence_warn"),
        _screen_prob_pair(prevalence_strong, "prevalence_strong"),
        _screen_prob(phi_warn, "phi_warn"),
        _screen_prob(phi_strong, "phi_strong"),
        _screen_int(_screen_count(discordant_warn_n, "discordant_warn_n")),
        _screen_int(_screen_count(discordant_strong_n, "discordant_strong_n")),
        _screen_prob(hamming_rate_warn, "hamming_rate_warn"))
end

"""
    GllvmScreen

Result of [`screen_gllvm`](@ref). Extract tables with [`screen_table`](@ref).
Fields: `traits`, `pairs`, `recommendations` (each a `Vector` of `NamedTuple`
rows, so any Tables.jl sink accepts them), `settings`, `control`.
"""
struct GllvmScreen
    traits::AbstractVector{<:NamedTuple}
    pairs::AbstractVector{<:NamedTuple}
    recommendations::AbstractVector{<:NamedTuple}
    settings::NamedTuple
    control::ScreenControl
end

function Base.show(io::IO, ::MIME"text/plain", s::GllvmScreen)
    println(io, "GLLVModels pre-fit response screen")
    counts = Pair{String,Int}[]
    for st in ("FAIL", "WARN", "INFO", "NOT_CHECKED", "PASS")
        n = count(r -> r.status == st, s.traits) + count(r -> r.status == st, s.pairs)
        n > 0 && push!(counts, st => n)
    end
    println(io, "  ", join(("$k $v" for (k, v) in counts), " | "))
    act = filter(r -> r.status in ("FAIL", "WARN"), s.recommendations)
    if isempty(act)
        print(io, "  No pre-fit FAIL/WARN recommendations.")
    else
        print(io, "  Inspect ", length(act), " recommendation", length(act) == 1 ? "" : "s",
              "; see screen_table(screen, :recommendations).")
    end
end

_screen_status(status, severity, action, message) =
    (; status, severity, action, message)

# `.screen_trait_status`
function _screen_trait_status(invalid_n, total_trials, n_success, n_failure,
                              minority_count, prevalence, c::ScreenControl)
    invalid_n > 0 && return _screen_status("FAIL", "invalid", "unsupported",
        "invalid binomial values were found")
    (!isfinite(total_trials) || total_trials <= 0) && return _screen_status("FAIL",
        "invalid", "unsupported", "no usable binomial denominator was available")
    (n_success <= 0 || n_failure <= 0) && return _screen_status("FAIL", "constant",
        "exclude_from_latent_block", "all observed outcomes are on one side")
    minority_count < c.rare_strong_n && return _screen_status("WARN", "strong", "inspect",
        "the minority outcome has very few observed trials")
    minority_count < c.rare_warn_n && return _screen_status("WARN", "moderate", "inspect",
        "the minority outcome has few observed trials")
    (prevalence < c.prevalence_strong[1] || prevalence > c.prevalence_strong[2]) &&
        return _screen_status("INFO", "extreme_imbalance", "keep",
            "prevalence is very imbalanced but denominator support is not sparse")
    (prevalence < c.prevalence_warn[1] || prevalence > c.prevalence_warn[2]) &&
        return _screen_status("INFO", "imbalance", "keep",
            "prevalence is imbalanced but denominator support is not sparse")
    return _screen_status("PASS", "none", "keep",
        "no pre-fit prevalence warning for this trait")
end

# `.screen_pair_status`
function _screen_pair_status(n_pair, discordant, hamming, phi, jaccard, c::ScreenControl)
    n_pair == 0 && return _screen_status("NOT_CHECKED", "no_overlap", "unsupported",
        "no paired observations were available")
    discordant == 0 && return _screen_status("FAIL", "duplicate", "collapse_or_recode",
        "the two traits are exact duplicates on paired rows")
    n_pair - discordant == 0 && return _screen_status("FAIL", "complement",
        "collapse_or_recode", "the two traits are exact complements on paired rows")
    discordant < c.discordant_strong_n && return _screen_status("WARN", "strong",
        "inspect", "the two traits have very few discordant paired rows")
    (discordant < c.discordant_warn_n ||
        (!ismissing(hamming) && hamming <= c.hamming_rate_warn)) &&
        return _screen_status("WARN", "moderate", "inspect",
            "the two traits are near-duplicates on paired rows")
    !ismissing(phi) && abs(phi) >= c.phi_strong && return _screen_status("WARN",
        "strong_association", "inspect",
        "the two traits have extremely high pairwise association")
    !ismissing(jaccard) && jaccard >= c.phi_strong && return _screen_status("WARN",
        "strong_association", "inspect",
        "the two traits have extremely high co-presence overlap")
    !ismissing(phi) && abs(phi) >= c.phi_warn && return _screen_status("WARN",
        "association", "inspect", "the two traits have very high pairwise association")
    !ismissing(jaccard) && jaccard >= c.phi_warn && return _screen_status("WARN",
        "association", "inspect", "the two traits have very high co-presence overlap")
    return _screen_status("PASS", "none", "keep", "no pairwise warning")
end

# Explicit column schema for a table with zero rows (an empty `Vector{NamedTuple}`
# carries no column names to a Tables.jl sink).
const _SCREEN_TRAIT_SCHEMA = NamedTuple{(:trait, :response_mode, :status, :severity,
    :n_obs, :n_valid, :n_units, :n_success, :n_failure, :total_trials, :prevalence,
    :minority_rate, :minority_count, :info_fraction, :invalid_n, :action, :message),
    Tuple{String,String,String,String,Int,Union{Missing,Int},Int,Union{Missing,Float64},
          Union{Missing,Float64},Union{Missing,Float64},Union{Missing,Float64},
          Union{Missing,Float64},Union{Missing,Float64},Union{Missing,Float64},
          Union{Missing,Int},String,String}}
const _SCREEN_PAIR_SCHEMA = NamedTuple{(:trait_i, :trait_j, :status, :severity, :n_pair,
    :n_00, :n_01, :n_10, :n_11, :discordant_n, :hamming_rate, :phi, :jaccard, :action,
    :message),
    Tuple{String,String,String,String,Int,Int,Int,Int,Int,Int,
          Union{Missing,Float64},Union{Missing,Float64},Union{Missing,Float64},
          String,String}}
const _SCREEN_REC_SCHEMA = NamedTuple{(:scope, :status, :action, :trait, :evidence,
    :model_implication), NTuple{6,String}}
_screen_schema(rows, T) = isempty(rows) ? T[] : rows

const _SCREEN_UNSUPPORTED_REASON =
    "only binomial(logit/probit/cloglog) is screened in v1"

_screen_is_obs(v) = !(ismissing(v) || (v isa AbstractFloat && isnan(v)))
_screen_is_valid(v) = v isa Real && isfinite(v) && (v == 0 || v == 1)

function _screen_traits(Y, names, c::ScreenControl)
    p, n = size(Y)
    rows = NamedTuple[]
    for i in 1:p
        obs = [j for j in 1:n if _screen_is_obs(Y[i, j])]
        valid = [j for j in obs if _screen_is_valid(Y[i, j])]
        n_obs = length(obs)
        n_valid = length(valid)
        n_success = Float64(sum((Float64(Y[i, j]) for j in valid); init = 0.0))
        n_failure = Float64(n_valid) - n_success
        total = Float64(n_valid)
        prevalence = total > 0 ? n_success / total : missing
        minority_count = min(n_success, n_failure)
        minority_rate = ismissing(prevalence) ? missing : min(prevalence, 1 - prevalence)
        info_fraction = ismissing(prevalence) ? missing : 4 * prevalence * (1 - prevalence)
        invalid_n = n_obs - n_valid
        rec = _screen_trait_status(invalid_n, total, n_success, n_failure,
            minority_count, ismissing(prevalence) ? NaN : prevalence, c)
        push!(rows, (; trait = names[i], response_mode = "bernoulli",
            status = rec.status, severity = rec.severity,
            n_obs, n_valid, n_units = n_valid,
            n_success, n_failure, total_trials = total,
            prevalence, minority_rate, minority_count, info_fraction,
            invalid_n, action = rec.action, message = rec.message))
    end
    return rows
end

function _screen_not_checked_traits(Y, names)
    return NamedTuple[(; trait = names[i], response_mode = "unsupported",
        status = "NOT_CHECKED", severity = "not_checked",
        n_obs = count(_screen_is_obs, @view Y[i, :]),
        n_valid = missing,
        n_units = count(_screen_is_obs, @view Y[i, :]),
        n_success = missing, n_failure = missing, total_trials = missing,
        prevalence = missing, minority_rate = missing, minority_count = missing,
        info_fraction = missing, invalid_n = missing,
        action = "unsupported", message = _SCREEN_UNSUPPORTED_REASON) for i in axes(Y, 1)]
end

function _screen_pairs_not_checked(message)
    return NamedTuple[(; trait_i = missing, trait_j = missing, status = "NOT_CHECKED",
        severity = "not_checked", n_pair = missing, n_00 = missing, n_01 = missing,
        n_10 = missing, n_11 = missing, discordant_n = missing, hamming_rate = missing,
        phi = missing, jaccard = missing, action = "unsupported", message)]
end

function _screen_pairs(Y, names, c::ScreenControl)
    p, n = size(Y)
    for v in Y
        _screen_is_obs(v) && !_screen_is_valid(v) && return _screen_pairs_not_checked(
            "pairwise duplicate screening is implemented for Bernoulli rows only")
    end
    rows = NamedTuple[]
    for i in 1:(p - 1), j in (i + 1):p
        keep = [k for k in 1:n if _screen_is_obs(Y[i, k]) && _screen_is_obs(Y[j, k])]
        x = [Float64(Y[i, k]) for k in keep]
        y = [Float64(Y[j, k]) for k in keep]
        n_pair = length(keep)
        if n_pair == 0
            phi = jaccard = hamming = missing
            discordant = n11 = n10 = n01 = n00 = 0
        else
            n11 = count(k -> x[k] == 1 && y[k] == 1, 1:n_pair)
            n10 = count(k -> x[k] == 1 && y[k] == 0, 1:n_pair)
            n01 = count(k -> x[k] == 0 && y[k] == 1, 1:n_pair)
            n00 = count(k -> x[k] == 0 && y[k] == 0, 1:n_pair)
            discordant = n10 + n01
            hamming = discordant / n_pair
            denom = sqrt(Float64(n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
            phi = denom > 0 ? (Float64(n11) * n00 - Float64(n10) * n01) / denom : missing
            jd = Float64(n11 + n10 + n01)
            jaccard = jd > 0 ? n11 / jd : missing
        end
        rec = _screen_pair_status(n_pair, discordant, hamming, phi, jaccard, c)
        push!(rows, (; trait_i = names[i], trait_j = names[j],
            status = rec.status, severity = rec.severity, n_pair,
            n_00 = n00, n_01 = n01, n_10 = n10, n_11 = n11,
            discordant_n = discordant, hamming_rate = hamming, phi, jaccard,
            action = rec.action, message = rec.message))
    end
    return rows
end

function _screen_recommendations(traits, pairs)
    out = NamedTuple[]
    for r in traits
        push!(out, (; scope = "trait", status = r.status, action = r.action,
            trait = r.trait, evidence = r.message,
            model_implication = r.status in ("FAIL", "WARN") ?
                "inspect coding, missingness, and latent-response inclusion before fitting" :
                "fit as planned, then check the fitted model with check_gllvmTMB()"))
    end
    for r in pairs
        # R builds the label with paste(), which renders NA as "NA".
        label = string(ismissing(r.trait_i) ? "NA" : r.trait_i, " / ",
                       ismissing(r.trait_j) ? "NA" : r.trait_j)
        push!(out, (; scope = "pair", status = r.status, action = r.action,
            trait = label, evidence = r.message,
            model_implication = r.status in ("FAIL", "WARN") ?
                "inspect whether both traits should enter the first latent-response block" :
                "no pairwise pre-fit action"))
    end
    return filter(r -> r.status != "PASS", out)
end

function _screen_unsupported_recommendations(traits)
    return NamedTuple[(; scope = "trait", status = "NOT_CHECKED", action = "unsupported",
        trait = r.trait, evidence = _SCREEN_UNSUPPORTED_REASON,
        model_implication = "fit is not blocked, but this pre-fit recommendation is unavailable")
        for r in traits]
end

const _SCREEN_REFUSED = (
    :separation => "fixed-design separation needs a linear program",
    :known_groups => "known-group / affine response-dependency certificates",
    :weights => "binomial weights / trial counts",
    :missing => "`missing = miss_control()` handling (missing cells are always dropped)",
    :formula => "the formula/data front end (pass the p x n matrix `Y`)",
    :data => "the formula/data front end (pass the p x n matrix `Y`)",
    :Xcoef_fixed => "fixed-design checks",
)

"""
    screen_gllvm(Y; family = Binomial(), link = nothing, control = screen_control(),
                 trait_names = nothing) -> GllvmScreen

Pre-fit screen of a trait-by-unit response matrix `Y` (`p` traits in rows, `n`
units in columns; `missing` and `NaN` cells are treated as unobserved and
dropped), the Julia twin of the binomial core of gllvmTMB's `screen_gllvmTMB()`.
For `family = Binomial()` (links logit, probit or cloglog) it reports per-trait
counts, prevalence and a `status` / `severity` / `action` / `message` verdict
(constant, rare, imbalanced traits), pairwise phi, discordant counts, Hamming rate
and a verdict (exact duplicate, exact complement, near-duplicate, high association),
and a recommendations table of every non-PASS row. Any other family returns
`NOT_CHECKED` rows (screening of other families is not implemented; the fit is not
blocked). Rows are Bernoulli 0/1 only; other values are reported as `invalid`.

Column names, status strings and thresholds follow R; `missing` stands for R's `NA`.
Trait order is row order of `Y`. Extract tables with [`screen_table`](@ref).

Not implemented, refused with `ArgumentError` when passed: `separation`,
`known_groups`, `weights`, `missing`, `formula`, `data`, `Xcoef_fixed`. Not
produced: R's `design`, `units`, `response_dependencies`, `separation` and
`summary` tables. Experimental.
"""
function screen_gllvm(Y::AbstractMatrix; family = Binomial(), link = nothing,
                      control::ScreenControl = screen_control(),
                      trait_names::Union{Nothing,AbstractVector} = nothing, kwargs...)
    for k in keys(kwargs)
        for (name, why) in _SCREEN_REFUSED
            k === name && throw(ArgumentError(
                "`$name` is not implemented in the Julia screen ($why); it is only available in R."))
        end
        throw(ArgumentError("unknown keyword `$k` for `screen_gllvm`."))
    end
    # the loops below index 1:p, 1:n: re-index offset-axes input to 1-based
    Base.has_offset_axes(Y) && (Y = [Y[i, j] for i in axes(Y, 1), j in axes(Y, 2)])
    p, n = size(Y)
    names = trait_names === nothing ? ["trait$i" for i in 1:p] : String.(trait_names)
    length(names) == p || throw(ArgumentError(
        "`trait_names` has length $(length(names)) but `Y` has $p rows (traits)."))
    allunique(names) || throw(ArgumentError("`trait_names` must be unique."))

    supported = family isa Binomial &&
        (link === nothing || link isa Union{LogitLink,ProbitLink,CLogLogLink})
    fam = family isa Binomial ? "binomial" : string(nameof(typeof(family)))
    lnk = !supported ? missing :
        link === nothing ? "logit" :
        link isa ProbitLink ? "probit" : link isa CLogLogLink ? "cloglog" : "logit"
    if supported
        traits = _screen_traits(Y, names, control)
        pairs = _screen_pairs(Y, names, control)
        recs = _screen_recommendations(traits, pairs)
        traits = _screen_schema(traits, _SCREEN_TRAIT_SCHEMA)
        pairs = _screen_schema(pairs, _SCREEN_PAIR_SCHEMA)
        recs = _screen_schema(recs, _SCREEN_REC_SCHEMA)
    else
        traits = _screen_not_checked_traits(Y, names)
        pairs = _SCREEN_PAIR_SCHEMA[]
        recs = _screen_schema(_screen_unsupported_recommendations(traits), _SCREEN_REC_SCHEMA)
    end
    settings = (; module_ = String(control.module_), family = fam, link = lnk,
        n_traits = p, n_units = n, n_cells = length(Y))
    return GllvmScreen(traits, pairs, recs, settings, control)
end

"""
    screen_table(screen::GllvmScreen, which = :traits)

Table from a [`screen_gllvm`](@ref) result as a `Vector` of `NamedTuple` rows.
`which` is `:traits`, `:pairs`, `:recommendations` or `:settings` (a one-row table).
The R tables `summary`, `design`, `units`, `response_dependencies` and `separation`
are not available in Julia. Experimental.
"""
function screen_table(s::GllvmScreen, which::Union{Symbol,AbstractString} = :traits)
    w = Symbol(which)
    w === :traits && return s.traits
    w === :pairs && return s.pairs
    w === :recommendations && return s.recommendations
    w === :settings && return NamedTuple[s.settings]
    throw(ArgumentError("unknown screen table $(repr(which)); use :traits, :pairs, " *
        ":recommendations or :settings (R's summary/design/units/response_dependencies/" *
        "separation tables are not implemented)."))
end
