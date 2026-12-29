# Pre-fit binomial response screen.
#
# Independent implementation of the binomial v1 tables from gllvmTMB's
# `screen_gllvmTMB()` / `screen_control()` / `screen_table()`
# (`R/screen-gllvmTMB.R`). Advisory only: it does not fit a model, drop
# traits, or certify a latent rank. This slice covers the Bernoulli and
# binomial trait, pair, unit, fixed-design rank, and response-affine
# tables. It does not parse a gllvmTMB formula, and it does not run the
# optional `detectseparation` certificate (`separation = "fixed"`) or
# `known_groups`.
#
# Experimental export. The package has no API_STABLE / API_EXPERIMENTAL list.

"""
    ScreenControl

EXPERIMENTAL: thresholds for [`screen_gllvmtmb`](@ref). Construct with [`screen_control`](@ref).
"""
struct ScreenControl
    screening_module::String
    rare_warn_n::Int
    rare_strong_n::Int
    prevalence_warn::NTuple{2,Float64}
    prevalence_strong::NTuple{2,Float64}
    phi_warn::Float64
    phi_strong::Float64
    discordant_warn_n::Int
    discordant_strong_n::Int
    hamming_rate_warn::Float64
    separation::String
    separation_tolerance::Float64
end

"""
    GllvmTMBScreen

EXPERIMENTAL: result of [`screen_gllvmtmb`](@ref). Read a table with [`screen_table`](@ref).
"""
struct GllvmTMBScreen
    summary::NamedTuple
    traits::NamedTuple
    pairs::NamedTuple
    response_dependencies::NamedTuple
    units::NamedTuple
    design::NamedTuple
    separation::NamedTuple
    recommendations::NamedTuple
    settings::NamedTuple
    control::ScreenControl
end

const _SCREEN_TABLES = (
    :summary, :traits, :pairs, :response_dependencies, :units,
    :design, :separation, :recommendations, :settings,
)

function _show_screen_header(io::IO, x::GllvmTMBScreen)
    print(io, "gllvmTMB pre-fit response screen")
    sm = x.summary
    if !isempty(sm.status)
        bits = join(("$(sm.status[i]) $(sm.n[i])" for i in eachindex(sm.status)), " | ")
        print(io, "\n  ", bits)
    end
end

function _show_screen_action_count(io::IO, nact::Int)
    if nact > 0
        noun = nact == 1 ? "recommendation" : "recommendations"
        print(io, "\n  Inspect ", nact, " ", noun, ".")
    end
end

function Base.show(io::IO, x::GllvmTMBScreen)
    _show_screen_header(io, x)
    return _show_screen_action_count(io, count(s -> s in ("FAIL", "WARN"), x.recommendations.status))
end

function Base.show(io::IO, ::MIME"text/plain", x::GllvmTMBScreen)
    _show_screen_header(io, x)
    severity = x.separation.severity
    if !isempty(severity)
        counts = Dict{String,Int}()
        for value in severity
            counts[value] = get(counts, value, 0) + 1
        end
        bits = join(("$v $(counts[v])" for v in sort!(collect(keys(counts)))), " | ")
        print(io, "\n  Fixed-design separation: ", bits, ".")
    end
    rec = x.recommendations
    actionable = findall(s -> s in ("FAIL", "WARN"), rec.status)
    _show_screen_action_count(io, length(actionable))
    rows = Iterators.take(actionable, 5)
    if isempty(rows)
        print(io, "\n  No pre-fit FAIL/WARN recommendations.")
        return
    end
    println(io)
    println(io, "  Status  Action                     Response  Evidence")
    for i in rows
        name = ismissing(rec.trait[i]) ? "NA" : rec.trait[i]
        println(io, "  ", rpad(rec.status[i], 8), rpad(rec.action[i], 27),
                rpad(name, max(10, textwidth(name) + 2)), rec.evidence[i])
    end
end

function _assert_count(x, arg::AbstractString)
    x isa Real || throw(ArgumentError("$arg must be a non-negative finite number."))
    xf = Float64(x)
    (isfinite(xf) && xf >= 0 && xf <= typemax(Int)) ||
        throw(ArgumentError("$arg must be a non-negative finite number."))
    return trunc(Int, xf)
end

function _assert_probability(x, arg::AbstractString)
    x isa Real || throw(ArgumentError("$arg must be between 0 and 1."))
    xf = Float64(x)
    (isfinite(xf) && 0 <= xf <= 1) ||
        throw(ArgumentError("$arg must be between 0 and 1."))
    return xf
end

function _assert_probability_pair(x, arg::AbstractString)
    xv = collect(x)
    if length(xv) != 2 || any(!isa(v, Real) for v in xv)
        throw(ArgumentError("$arg must be a length-two increasing vector between 0 and 1."))
    end
    a = Float64(xv[1])
    b = Float64(xv[2])
    if !(isfinite(a) && isfinite(b) && 0 <= a <= 1 && 0 <= b <= 1 && a < b)
        throw(ArgumentError("$arg must be a length-two increasing vector between 0 and 1."))
    end
    return (a, b)
end

"""
    screen_control(; screening_module="binomial", rare_warn_n=10,
                   rare_strong_n=5, prevalence_warn=(0.05, 0.95),
                   prevalence_strong=(0.02, 0.98), phi_warn=0.90,
                   phi_strong=0.95, discordant_warn_n=10,
                   discordant_strong_n=5, hamming_rate_warn=0.01,
                   separation="none", separation_tolerance=1e-4) -> ScreenControl

EXPERIMENTAL: thresholds for [`screen_gllvmtmb`](@ref). The defaults match gllvmTMB's
`screen_control()`.

The R argument `module` is `screening_module` here, because `module` is a
Julia keyword. Only `"binomial"` is accepted. `separation = "fixed"` is
stored but [`screen_gllvmtmb`](@ref) does not yet run that certificate.
"""
function screen_control(;
    screening_module::AbstractString = "binomial",
    rare_warn_n::Real = 10,
    rare_strong_n::Real = 5,
    prevalence_warn = (0.05, 0.95),
    prevalence_strong = (0.02, 0.98),
    phi_warn::Real = 0.90,
    phi_strong::Real = 0.95,
    discordant_warn_n::Real = 10,
    discordant_strong_n::Real = 5,
    hamming_rate_warn::Real = 0.01,
    separation::AbstractString = "none",
    separation_tolerance::Real = 1e-4,
)
    screening_module == "binomial" ||
        throw(ArgumentError("screening_module must be \"binomial\"."))
    sep = String(separation)
    sep in ("none", "fixed") ||
        throw(ArgumentError("separation must be \"none\" or \"fixed\"."))
    tol = Float64(separation_tolerance)
    (isfinite(tol) && tol > 0) ||
        throw(ArgumentError("separation_tolerance must be one positive finite number."))
    return ScreenControl(
        String(screening_module),
        _assert_count(rare_warn_n, "rare_warn_n"),
        _assert_count(rare_strong_n, "rare_strong_n"),
        _assert_probability_pair(prevalence_warn, "prevalence_warn"),
        _assert_probability_pair(prevalence_strong, "prevalence_strong"),
        _assert_probability(phi_warn, "phi_warn"),
        _assert_probability(phi_strong, "phi_strong"),
        _assert_count(discordant_warn_n, "discordant_warn_n"),
        _assert_count(discordant_strong_n, "discordant_strong_n"),
        _assert_probability(hamming_rate_warn, "hamming_rate_warn"),
        sep,
        tol,
    )
end

_link_name(::LogitLink) = "logit"
_link_name(::ProbitLink) = "probit"
_link_name(::CLogLogLink) = "cloglog"
_link_name(::IdentityLink) = "identity"
_link_name(x::AbstractString) = lowercase(String(x))
_link_name(::Any) = "unknown"

_is_binomial_family(::Binomial) = true
_is_binomial_family(::Bernoulli) = true
_is_binomial_family(x::AbstractString) = lowercase(String(x)) == "binomial"
_is_binomial_family(::Any) = false

function _family_info(family, link)
    if family isa AbstractString
        if lowercase(String(family)) == "binomial"
            return _binomial_family_info(link)
        end
        return (supported = false, family = lowercase(String(family)), link = missing,
                reason = "only R family objects are screened in v1")
    end
    if _is_binomial_family(family)
        return _binomial_family_info(link)
    end
    if family isa Distribution
        fname, flink = _distribution_family(family)
        return (supported = false, family = fname, link = flink,
                reason = "only binomial(logit/probit/cloglog) is screened in v1")
    end
    tname = lowercase(string(nameof(typeof(family))))
    return (supported = false, family = tname, link = missing,
            reason = "only R family objects are screened in v1")
end

function _binomial_family_info(link)
    lname = _link_name(link)
    if lname in ("logit", "probit", "cloglog")
        return (supported = true, family = "binomial", link = lname, reason = missing)
    end
    return (supported = false, family = "binomial", link = lname,
            reason = "only binomial(logit/probit/cloglog) is screened in v1")
end

_distribution_family(::Poisson) = ("poisson", "log")
_distribution_family(::Normal) = ("gaussian", "identity")
function _distribution_family(x::Distribution)
    return (lowercase(string(nameof(typeof(x)))), missing)
end
_distribution_family(x::AbstractString) = (lowercase(String(x)), missing)

function _float_or_missing(x)
    if x === missing
        return missing
    end
    x isa Real || throw(ArgumentError("response values must be numeric or missing."))
    xf = Float64(x)
    isnan(xf) && return missing
    return xf
end

_unit_label(x::Integer) = string(x)
function _unit_label(x::Real)
    xf = Float64(x)
    isfinite(xf) || throw(ArgumentError("unit labels must be finite."))
    return isinteger(xf) ? string(Int(xf)) : string(xf)
end
_unit_label(x::AbstractString) = String(x)
_unit_label(x::Symbol) = String(string(x))
_unit_label(x) = string(x)

function _unit_levels_and_index(unit, n::Int)
    unit === nothing && return String[], Int[]
    length(unit) == n || throw(ArgumentError("unit must have one entry per unit (length $n)."))
    labels = String[_unit_label(unit[i]) for i in 1:n]
    if unit isa AbstractVector{<:Real}
        first_value = Dict{String,Float64}()
        for i in 1:n
            lab = labels[i]
            haskey(first_value, lab) || (first_value[lab] = Float64(unit[i]))
        end
        levels = collect(keys(first_value))
        sort!(levels; by = lab -> first_value[lab])
    else
        levels = sort!(unique(labels))
    end
    index_of = Dict(levels[i] => i for i in eachindex(levels))
    return levels, Int[index_of[lab] for lab in labels]
end

function _trait_levels(trait_names, p::Int)
    if trait_names === nothing
        return ["t$j" for j in 1:p]
    end
    length(trait_names) == p ||
        throw(ArgumentError("trait_names must have one name per trait."))
    levels = String[_unit_label(trait_names[j]) for j in 1:p]
    allunique(levels) || throw(ArgumentError("trait names must be unique."))
    return levels
end

function _qr_rank(A::AbstractMatrix{<:Real}, tol::Real)
    m, n = size(A)
    (m == 0 || n == 0) && return 0
    F = qr(Matrix{Float64}(A), ColumnNorm())
    R = F.R
    nd = min(size(R, 1), size(R, 2))
    nd == 0 && return 0
    pivot = abs(R[1, 1])
    pivot == 0 && return 0
    thresh = Float64(tol) * pivot
    return count(i -> abs(R[i, i]) > thresh, 1:nd)
end

function _check_slice_limits(control::ScreenControl; known_groups, Xcoef_fixed)
    control isa ScreenControl ||
        throw(ArgumentError("control must come from screen_control()."))
    control.separation == "fixed" &&
        throw(ArgumentError(
            "separation = \"fixed\" is not implemented in this slice " *
            "(detectseparation certificates). Use separation = \"none\"."))
    known_groups === nothing ||
        throw(ArgumentError("known_groups is not implemented in this slice."))
    Xcoef_fixed === nothing ||
        throw(ArgumentError("Xcoef_fixed is not implemented in this slice."))
    return nothing
end

function _latent_values(latent_rank)
    latent_rank === nothing && return Float64[]
    raw = latent_rank isa Real ? [latent_rank] : collect(latent_rank)
    out = Float64[]
    for v in raw
        v isa Real || throw(ArgumentError("latent_rank must be a number or a vector of numbers."))
        vf = Float64(v)
        if isfinite(vf)
            push!(out, Float64(trunc(Int, vf)))
        else
            push!(out, NaN)
        end
    end
    return out
end

function _trait_status(invalid_n, total_trials, n_success, n_failure, minority_count, prevalence, control)
    if invalid_n > 0
        return ("FAIL", "invalid", "unsupported", "invalid binomial values were found")
    end
    if !isfinite(total_trials) || total_trials <= 0
        return ("FAIL", "invalid", "unsupported", "no usable binomial denominator was available")
    end
    if n_success <= 0 || n_failure <= 0
        return ("FAIL", "constant", "exclude_from_latent_block", "all observed outcomes are on one side")
    end
    if minority_count < control.rare_strong_n
        return ("WARN", "strong", "inspect", "the minority outcome has very few observed trials")
    end
    if minority_count < control.rare_warn_n
        return ("WARN", "moderate", "inspect", "the minority outcome has few observed trials")
    end
    if prevalence < control.prevalence_strong[1] || prevalence > control.prevalence_strong[2]
        return ("INFO", "extreme_imbalance", "keep",
                "prevalence is very imbalanced but denominator support is not sparse")
    end
    if prevalence < control.prevalence_warn[1] || prevalence > control.prevalence_warn[2]
        return ("INFO", "imbalance", "keep",
                "prevalence is imbalanced but denominator support is not sparse")
    end
    return ("PASS", "none", "keep", "no pre-fit prevalence warning for this trait")
end

function _pair_status(n_pair, discordant, hamming, phi, jaccard, control)
    if n_pair == 0
        return ("NOT_CHECKED", "no_overlap", "unsupported", "no paired observations were available")
    end
    if discordant == 0
        return ("FAIL", "duplicate", "collapse_or_recode",
                "the two traits are exact duplicates on paired rows")
    end
    concordant = n_pair - discordant
    if concordant == 0
        return ("FAIL", "complement", "collapse_or_recode",
                "the two traits are exact complements on paired rows")
    end
    if discordant < control.discordant_strong_n
        return ("WARN", "strong", "inspect", "the two traits have very few discordant paired rows")
    end
    if discordant < control.discordant_warn_n || (isfinite(hamming) && hamming <= control.hamming_rate_warn)
        return ("WARN", "moderate", "inspect", "the two traits are near-duplicates on paired rows")
    end
    if isfinite(phi) && abs(phi) >= control.phi_strong
        return ("WARN", "strong_association", "inspect",
                "the two traits have extremely high pairwise association")
    end
    if isfinite(jaccard) && jaccard >= control.phi_strong
        return ("WARN", "strong_association", "inspect",
                "the two traits have extremely high co-presence overlap")
    end
    if isfinite(phi) && abs(phi) >= control.phi_warn
        return ("WARN", "association", "inspect", "the two traits have very high pairwise association")
    end
    if isfinite(jaccard) && jaccard >= control.phi_warn
        return ("WARN", "association", "inspect", "the two traits have very high co-presence overlap")
    end
    return ("PASS", "none", "keep", "no pairwise warning")
end

_empty_str() = String[]
_empty_mstr() = Union{Missing,String}[]
_empty_int() = Int[]
_empty_mint() = Union{Missing,Int}[]
_empty_mf() = Union{Missing,Float64}[]
_empty_mbool() = Union{Missing,Bool}[]

function _empty_pairs()
    return (
        trait_i = _empty_mstr(), trait_j = _empty_mstr(),
        status = _empty_str(), severity = _empty_str(),
        n_pair = _empty_mint(), n_00 = _empty_mint(), n_01 = _empty_mint(),
        n_10 = _empty_mint(), n_11 = _empty_mint(), discordant_n = _empty_mint(),
        hamming_rate = _empty_mf(), phi = _empty_mf(), jaccard = _empty_mf(),
        action = _empty_str(), message = _empty_str(),
    )
end

function _pairs_not_checked(message::AbstractString)
    return (
        trait_i = Union{Missing,String}[missing],
        trait_j = Union{Missing,String}[missing],
        status = String["NOT_CHECKED"],
        severity = String["not_checked"],
        n_pair = Union{Missing,Int}[missing],
        n_00 = Union{Missing,Int}[missing],
        n_01 = Union{Missing,Int}[missing],
        n_10 = Union{Missing,Int}[missing],
        n_11 = Union{Missing,Int}[missing],
        discordant_n = Union{Missing,Int}[missing],
        hamming_rate = Union{Missing,Float64}[missing],
        phi = Union{Missing,Float64}[missing],
        jaccard = Union{Missing,Float64}[missing],
        action = String["unsupported"],
        message = String[message],
    )
end

function _empty_dependencies()
    return (
        scope = _empty_str(), group = _empty_mstr(), type = _empty_str(),
        status = _empty_str(), severity = _empty_str(), traits = _empty_mstr(),
        certificate = _empty_mstr(), n_rows = _empty_mint(),
        action = _empty_str(), message = _empty_str(),
    )
end

function _empty_recommendations()
    return (
        scope = _empty_str(), status = _empty_str(), action = _empty_str(),
        trait = _empty_mstr(), evidence = _empty_str(),
        model_implication = _empty_str(),
    )
end

function _empty_separation()
    return (
        block_id = _empty_str(), traits = _empty_str(), n_traits = _empty_int(),
        link = _empty_str(), n_observed = _empty_int(),
        n_columns_total = _empty_int(), n_columns_active = _empty_int(),
        rank = _empty_mint(), status = _empty_str(), severity = _empty_str(),
        separated = _empty_mbool(), complete = _empty_mbool(), has_offset = _empty_mbool(),
        infinite_terms = _empty_str(), structural_zero_terms = _empty_str(),
        pinned_zero_terms = _empty_str(), action = _empty_str(), message = _empty_str(),
    )
end

function _design_row(component, status, severity, value, threshold, message, action)
    return (
        component = String[component],
        status = String[status],
        severity = String[severity],
        value = Union{Missing,Float64}[value],
        threshold = Union{Missing,Float64}[threshold],
        action = String[action],
        message = String[message],
    )
end

function _vcat_frames(frames, empty)
    isempty(frames) && return empty()
    cols = keys(frames[1])
    out = Dict{Symbol,Any}()
    for col in cols
        out[col] = reduce(vcat, (getproperty(fr, col) for fr in frames))
    end
    return NamedTuple{Tuple(cols)}(Tuple(out[c] for c in cols))
end

function _binomial_cells(success, failure, trials, mode::AbstractString)
    n = length(success)
    valid = falses(n)
    binary = falses(n)
    if mode == "cbind"
        for i in 1:n
            s = success[i]
            f = failure[i]
            tr = trials[i]
            valid[i] = isfinite(s) && isfinite(f) && s >= 0 && f >= 0 && tr > 0 &&
                       abs(s - round(s)) < 1e-8 && abs(f - round(f)) < 1e-8
            binary[i] = tr == 1 && (s == 0 || s == 1)
        end
    elseif mode == "weights"
        for i in 1:n
            y = success[i]
            tr = trials[i]
            valid[i] = isfinite(y) && isfinite(tr) && tr > 0 && y >= 0 && y <= tr &&
                       abs(y - round(y)) < 1e-8 && abs(tr - round(tr)) < 1e-8
            binary[i] = tr == 1 && (y == 0 || y == 1)
        end
    else
        for i in 1:n
            y = success[i]
            valid[i] = isfinite(y) && (y == 0 || y == 1)
            binary[i] = valid[i]
        end
    end
    return valid, binary
end

function _traits_table(trait_levels, trait_idx, unit_level_idx, has_unit,
                       success, failure, trials, valid, mode, control, supported, reason)
    p = length(trait_levels)
    trait = String[]
    response_mode = String[]
    status = String[]
    severity = String[]
    n_obs = Int[]
    n_valid = Union{Missing,Int}[]
    n_units = Union{Missing,Int}[]
    n_success = Union{Missing,Float64}[]
    n_failure = Union{Missing,Float64}[]
    total_trials = Union{Missing,Float64}[]
    prevalence = Union{Missing,Float64}[]
    minority_rate = Union{Missing,Float64}[]
    minority_count = Union{Missing,Float64}[]
    info_fraction = Union{Missing,Float64}[]
    invalid_n = Union{Missing,Int}[]
    action = String[]
    message = String[]
    for j in 1:p
        idx = findall(isequal(j), trait_idx)
        push!(trait, trait_levels[j])
        push!(n_obs, length(idx))
        if !supported
            push!(response_mode, "unsupported")
            push!(status, "NOT_CHECKED")
            push!(severity, "not_checked")
            push!(n_valid, missing)
            if has_unit
                push!(n_units, length(unique(unit_level_idx[idx])))
            else
                push!(n_units, missing)
            end
            push!(n_success, missing)
            push!(n_failure, missing)
            push!(total_trials, missing)
            push!(prevalence, missing)
            push!(minority_rate, missing)
            push!(minority_count, missing)
            push!(info_fraction, missing)
            push!(invalid_n, missing)
            push!(action, "unsupported")
            push!(message, String(reason))
            continue
        end
        vmask = valid[idx]
        nval = count(vmask)
        ns = sum(success[idx][vmask]; init = 0.0)
        nf = sum(failure[idx][vmask]; init = 0.0)
        tt = sum(trials[idx][vmask]; init = 0.0)
        prev = tt > 0 ? ns / tt : missing
        mc = min(ns, nf)
        mr = prev === missing ? missing : min(prev, 1 - prev)
        ifr = prev === missing ? missing : 4 * prev * (1 - prev)
        inv = count(!, vmask)
        if has_unit
            nu = length(unique(unit_level_idx[idx][vmask]))
        else
            nu = missing
        end
        st, sev, act, msg = _trait_status(inv, tt, ns, nf, mc, prev === missing ? NaN : prev, control)
        push!(response_mode, String(mode))
        push!(status, st)
        push!(severity, sev)
        push!(n_valid, nval)
        push!(n_units, nu)
        push!(n_success, ns)
        push!(n_failure, nf)
        push!(total_trials, tt)
        push!(prevalence, prev)
        push!(minority_rate, mr)
        push!(minority_count, mc)
        push!(info_fraction, ifr)
        push!(invalid_n, inv)
        push!(action, act)
        push!(message, msg)
    end
    return (;
        trait, response_mode, status, severity, n_obs, n_valid, n_units,
        n_success, n_failure, total_trials, prevalence, minority_rate,
        minority_count, info_fraction, invalid_n, action, message,
    )
end

function _pair_records(trait_levels, unit_levels, trait_idx, unit_level_idx, success, valid, binary, control)
    if isempty(unit_levels)
        return _pairs_not_checked("no unit column was available for pairwise screening")
    end
    if !all(valid .& binary)
        return _pairs_not_checked("pairwise duplicate screening is implemented for Bernoulli rows only")
    end
    p = length(trait_levels)
    u = length(unit_levels)
    counts = zeros(Int, u, p)
    values = zeros(Float64, u, p)
    for r in eachindex(trait_idx)
        counts[unit_level_idx[r], trait_idx[r]] += 1
        values[unit_level_idx[r], trait_idx[r]] = success[r]
    end
    if any(counts .> 1)
        return _pairs_not_checked("duplicate unit-trait rows were present")
    end
    p < 2 && return _empty_pairs()
    trait_i = Union{Missing,String}[]
    trait_j = Union{Missing,String}[]
    status = String[]
    severity = String[]
    n_pair = Union{Missing,Int}[]
    n_00 = Union{Missing,Int}[]
    n_01 = Union{Missing,Int}[]
    n_10 = Union{Missing,Int}[]
    n_11 = Union{Missing,Int}[]
    discordant_n = Union{Missing,Int}[]
    hamming_rate = Union{Missing,Float64}[]
    phi = Union{Missing,Float64}[]
    jaccard = Union{Missing,Float64}[]
    action = String[]
    message = String[]
    for i in 1:(p - 1), j in (i + 1):p
        n11 = n10 = n01 = n00 = 0
        np = 0
        for s in 1:u
            (counts[s, i] > 0 && counts[s, j] > 0) || continue
            np += 1
            x = values[s, i]
            y = values[s, j]
            if x == 1 && y == 1
                n11 += 1
            elseif x == 1 && y == 0
                n10 += 1
            elseif x == 0 && y == 1
                n01 += 1
            elseif x == 0 && y == 0
                n00 += 1
            end
        end
        if np == 0
            ham = phi_v = jac = missing
            disc = 0
        else
            disc = n10 + n01
            ham = disc / np
            n11d = Float64(n11)
            n10d = Float64(n10)
            n01d = Float64(n01)
            n00d = Float64(n00)
            denom = sqrt((n11d + n10d) * (n01d + n00d) * (n11d + n01d) * (n10d + n00d))
            phi_v = denom > 0 ? ((n11d * n00d) - (n10d * n01d)) / denom : missing
            jden = n11d + n10d + n01d
            jac = jden > 0 ? n11 / jden : missing
        end
        st, sev, act, msg = _pair_status(
            np, disc, ham === missing ? NaN : ham,
            phi_v === missing ? NaN : phi_v, jac === missing ? NaN : jac, control)
        push!(trait_i, trait_levels[i])
        push!(trait_j, trait_levels[j])
        push!(status, st)
        push!(severity, sev)
        push!(n_pair, np)
        push!(n_00, n00)
        push!(n_01, n01)
        push!(n_10, n10)
        push!(n_11, n11)
        push!(discordant_n, disc)
        push!(hamming_rate, ham)
        push!(phi, phi_v)
        push!(jaccard, jac)
        push!(action, act)
        push!(message, msg)
    end
    return (;
        trait_i, trait_j, status, severity, n_pair, n_00, n_01, n_10, n_11,
        discordant_n, hamming_rate, phi, jaccard, action, message,
    )
end

function _affine_wide(trait_levels, unit_levels, trait_idx, unit_level_idx, success, valid, binary)
    if isempty(unit_levels)
        return (ok = false, reason = "no unit column was available for response-dependency screening")
    end
    if !all(valid .& binary)
        return (ok = false, reason = "response-dependency screening is implemented for Bernoulli rows only")
    end
    p = length(trait_levels)
    u = length(unit_levels)
    counts = zeros(Int, u, p)
    values = zeros(Float64, u, p)
    for r in eachindex(trait_idx)
        counts[unit_level_idx[r], trait_idx[r]] += 1
        values[unit_level_idx[r], trait_idx[r]] = success[r]
    end
    if any(counts .> 1)
        return (ok = false, reason = "duplicate unit-trait rows were present")
    end
    if p < 2
        return (ok = false, reason = "fewer than two traits were available for response-dependency screening")
    end
    complete = [all(counts[s, :] .> 0) for s in 1:u]
    n_rows = count(complete)
    if n_rows < 2
        return (ok = false, reason = "fewer than two units had every screened trait observed")
    end
    Y = values[complete, :]
    M = [ones(n_rows) Y]
    tol = sqrt(eps(Float64)) * maximum(size(M))
    rank = _qr_rank(M, tol)
    return (
        ok = true, reason = "", M = M, Y = Y, traits = trait_levels,
        n_rows = n_rows, n_col = size(M, 2), rank = rank, tol = tol,
    )
end

function _known_null_vectors(info)
    Y = info.Y
    traits = info.traits
    n_col = info.n_col
    p = length(traits)
    is_constant0 = [all(Y[:, j] .== 0) for j in 1:p]
    is_constant1 = [all(Y[:, j] .== 1) for j in 1:p]
    is_constant = is_constant0 .| is_constant1
    vectors = Vector{Float64}[]
    types = String[]
    involved = Vector{String}[]
    certificates = String[]
    for j in 1:p
        if is_constant0[j]
            v = zeros(n_col)
            v[1 + j] = 1
            push!(vectors, v)
            push!(types, "deflated_constant")
            push!(involved, [traits[j]])
            push!(certificates, traits[j] * " = 0")
        elseif is_constant1[j]
            v = zeros(n_col)
            v[1] = -1
            v[1 + j] = 1
            push!(vectors, v)
            push!(types, "deflated_constant")
            push!(involved, [traits[j]])
            push!(certificates, traits[j] * " = 1")
        end
    end
    if p >= 2
        for i in 1:(p - 1)
            is_constant[i] && continue
            for j in (i + 1):p
                is_constant[j] && continue
                if all(Y[:, i] .== Y[:, j])
                    v = zeros(n_col)
                    v[1 + i] = 1
                    v[1 + j] = -1
                    push!(vectors, v)
                    push!(types, "deflated_duplicate")
                    push!(involved, [traits[i], traits[j]])
                    push!(certificates, traits[j] * " = " * traits[i])
                elseif all(Y[:, i] .== (1 .- Y[:, j]))
                    v = zeros(n_col)
                    v[1] = -1
                    v[1 + i] = 1
                    v[1 + j] = 1
                    push!(vectors, v)
                    push!(types, "deflated_complement")
                    push!(involved, [traits[i], traits[j]])
                    push!(certificates, traits[i] * " + " * traits[j] * " = 1")
                end
            end
        end
    end
    return (vectors = vectors, types = types, traits = involved, certificates = certificates)
end

function _one_hot_null_vector(n_col, traits, group_traits)
    v = zeros(n_col)
    v[1] = -1
    for name in group_traits
        j = findfirst(isequal(name), traits)
        v[1 + j] = 1
    end
    return v
end

function _affine_certificates(info; coef_tol = 1e-6)
    deficiency = info.n_col - info.rank
    deficiency <= 0 && return (certs = NamedTuple[], deflated = NamedTuple[])
    known = _known_null_vectors(info)
    deflated = NamedTuple[]
    drop_idx = Int[]
    tol = 1e-6 * max(1, maximum(abs, info.M))
    for j in eachindex(known.vectors)
        v = known.vectors[j]
        maximum(abs, info.M * v) >= tol && continue
        trait_coef_idx = findall(t -> abs(t) > coef_tol, v[2:end])
        isempty(trait_coef_idx) && continue
        drop_trait_idx = trait_coef_idx[end]
        drop_trait_idx in drop_idx && continue
        push!(drop_idx, drop_trait_idx)
        push!(deflated, (
            type = known.types[j],
            traits = known.traits[j],
            certificate = known.certificates[j],
            vector = v,
        ))
    end
    if !isempty(drop_idx)
        keep_idx = setdiff(1:length(info.traits), drop_idx)
        M_reduced = info.M[:, [1; 1 .+ keep_idx]]
        traits_reduced = info.traits[keep_idx]
    else
        M_reduced = info.M
        traits_reduced = info.traits
    end
    n_col_reduced = size(M_reduced, 2)
    tol_reduced = sqrt(eps(Float64)) * maximum(size(M_reduced))
    rank_reduced = n_col_reduced == 0 ? 0 : _qr_rank(M_reduced, tol_reduced)
    residual_deficiency = n_col_reduced - rank_reduced
    certs = NamedTuple[]
    if residual_deficiency > 0
        sv = svd(M_reduced)
        idx = (size(sv.V, 2) - residual_deficiency + 1):size(sv.V, 2)
        for i in idx
            v = sv.V[:, i]
            v0 = v[1]
            abs(v0) < coef_tol && continue
            coefs = (v ./ v0)[2:end]
            group_idx = findall(c -> abs(c - (-1)) < coef_tol, coefs)
            other_idx = setdiff(eachindex(coefs), group_idx)
            length(group_idx) < 2 && continue
            if !isempty(other_idx) && !all(c -> abs(c) < coef_tol, coefs[other_idx])
                continue
            end
            group_traits = traits_reduced[group_idx]
            push!(certs, (
                traits = group_traits,
                certificate = join(group_traits, " + ") * " = 1",
                vector = _one_hot_null_vector(info.n_col, info.traits, group_traits),
            ))
        end
    end
    return (certs = certs, deflated = deflated)
end

_deflated_phrase(type) = type == "deflated_constant" ? "a constant trait" :
                         type == "deflated_duplicate" ? "a duplicate pair" :
                         type == "deflated_complement" ? "a complement pair" :
                         "a known dependency"

function _dependency_row(scope, group, type, status, severity, traits, certificate, n_rows, action, message)
    return (
        scope = String[scope],
        group = Union{Missing,String}[group],
        type = String[type],
        status = String[status],
        severity = String[severity],
        traits = Union{Missing,String}[traits],
        certificate = Union{Missing,String}[certificate],
        n_rows = Union{Missing,Int}[n_rows],
        action = String[action],
        message = String[message],
    )
end

function _dependencies_table(info)
    if !info.ok
        return _dependency_row(
            "affine", missing, "not_checked", "NOT_CHECKED", "not_checked",
            missing, missing, missing, "unsupported", info.reason)
    end
    deficiency = info.n_col - info.rank
    if deficiency == 0
        return _dependency_row(
            "affine", missing, "none", "PASS", "none", missing, missing,
            info.n_rows, "keep",
            "no exact affine dependency was found among the screened traits")
    end
    found = _affine_certificates(info)
    rows = NamedTuple[]
    for cert in found.certs
        trait_txt = join(cert.traits, ", ")
        plus = join(cert.traits, " + ")
        msg = string(
            plus, " form an exact one-hot / simplex block on the screened rows (",
            cert.certificate, "): this is one categorical variable, not ",
            length(cert.traits), " independent binary traits")
        push!(rows, _dependency_row(
            "affine", missing, "one_hot_block", "FAIL", "exact_dependency",
            trait_txt, cert.certificate, info.n_rows, "collapse_or_recode", msg))
    end
    for defl in found.deflated
        trait_txt = join(defl.traits, ", ")
        msg = string(
            defl.certificate,
            ": this affine dependency is already reported at trait/pair level (",
            _deflated_phrase(defl.type),
            ") and was projected out before the one-hot certificate search")
        push!(rows, _dependency_row(
            "affine", missing, defl.type, "FAIL", "exact_dependency",
            trait_txt, defl.certificate, info.n_rows, "collapse_or_recode", msg))
    end
    all_vectors = Vector{Float64}[]
    for cert in found.certs
        push!(all_vectors, cert.vector)
    end
    for defl in found.deflated
        push!(all_vectors, defl.vector)
    end
    certified_rank = if isempty(all_vectors)
        0
    else
        V = reduce(hcat, all_vectors)
        tol_v = sqrt(eps(Float64)) * maximum(size(V))
        _qr_rank(V, tol_v)
    end
    if certified_rank > deficiency
        @warn "Internal inconsistency in screen_gllvmtmb(): the certified null-vector span (rank $certified_rank) exceeds the measured affine rank deficiency ($deficiency)."
    end
    unresolved = max(0, deficiency - certified_rank)
    if unresolved > 0
        word = unresolved == 1 ? "y" : "ies"
        msg = string(
            unresolved,
            " further exact affine dependenc", word,
            " beyond any certificate above could not be automatically resolved into a one-hot block; minimal-subset discovery is not attempted")
        push!(rows, _dependency_row(
            "affine", missing, "unresolved", "FAIL", "rank_deficient",
            missing, missing, info.n_rows, "inspect", msg))
    end
    return _vcat_frames(rows, _empty_dependencies)
end

function _affine_design_row(info)
    if !info.ok
        return _design_row(
            "response_affine_rank", "NOT_CHECKED", "not_checked",
            missing, missing, info.reason, "unsupported")
    end
    deficiency = info.n_col - info.rank
    rows_word = info.n_rows == 1 ? "row" : "rows"
    if deficiency > 0
        msg = "response matrix augmented with an intercept is rank deficient by $(deficiency) on $(info.n_rows) complete $(rows_word): at least one exact affine dependency exists among the screened traits"
        return _design_row(
            "response_affine_rank", "FAIL", "response_rank_deficient",
            Float64(info.rank), Float64(info.n_col), msg, "inspect")
    end
    msg = "response matrix augmented with an intercept has full column rank on $(info.n_rows) complete $(rows_word): no exact affine dependency among the screened traits"
    return _design_row(
        "response_affine_rank", "PASS", "none",
        Float64(info.rank), Float64(info.n_col), msg, "keep")
end

function _units_table(unit_levels, trait_idx, unit_level_idx, success, failure, valid, supported)
    if isempty(unit_levels)
        return (
            unit = Union{Missing,String}[missing],
            status = String["NOT_CHECKED"],
            n_traits_observed = Union{Missing,Int}[missing],
            n_success = Union{Missing,Float64}[missing],
            n_failure = Union{Missing,Float64}[missing],
            message = String["no unit column was available"],
        )
    end
    u = length(unit_levels)
    unit = String[]
    status = String[]
    n_traits_observed = Union{Missing,Int}[]
    n_success = Union{Missing,Float64}[]
    n_failure = Union{Missing,Float64}[]
    message = String[]
    if !supported
        for s in 1:u
            ntr = count(isequal(s), unit_level_idx)
            push!(unit, unit_levels[s])
            push!(status, "INFO")
            push!(n_traits_observed, ntr)
            push!(n_success, missing)
            push!(n_failure, missing)
            push!(message, "unit response support counted; family-specific outcomes were not screened")
        end
        return (; unit, status, n_traits_observed, n_success, n_failure, message)
    end
    for s in 1:u
        idx = findall(r -> unit_level_idx[r] == s && valid[r], eachindex(unit_level_idx))
        ns = sum(success[idx]; init = 0.0)
        nf = sum(failure[idx]; init = 0.0)
        one_side = ns == 0 || nf == 0
        push!(unit, unit_levels[s])
        push!(status, one_side ? "INFO" : "PASS")
        push!(n_traits_observed, length(idx))
        push!(n_success, ns)
        push!(n_failure, nf)
        push!(message, one_side ?
            "unit has outcomes on only one side across screened traits" :
            "unit has both outcome sides across screened traits")
    end
    return (; unit, status, n_traits_observed, n_success, n_failure, message)
end

function _fixed_design_row(design::AbstractMatrix)
    n_col = size(design, 2)
    if any(!isfinite, design)
        return _design_row(
            "fixed_effect_rank", "NOT_CHECKED", "non_finite_design",
            missing, Float64(n_col),
            "fixed-effect design contains missing or non-finite values", "inspect")
    end
    tol = sqrt(eps(Float64))
    rank = _qr_rank(design, tol)
    if rank < n_col
        return _design_row(
            "fixed_effect_rank", "FAIL", "rank_deficient",
            Float64(rank), Float64(n_col),
            "fixed-effect design is rank deficient", "inspect")
    end
    return _design_row(
        "fixed_effect_rank", "PASS", "none",
        Float64(rank), Float64(n_col),
        "fixed-effect design has full column rank", "keep")
end

function _unit_design_row(n_levels::Int)
    if n_levels < 2
        return _design_row(
            "unit_levels", "WARN", "one_level_group",
            Float64(n_levels), 2.0,
            "unit grouping has fewer than two levels", "inspect")
    end
    return _design_row(
        "unit_levels", "PASS", "none",
        Float64(n_levels), 2.0,
        "unit grouping has at least two levels", "keep")
end

function _latent_design_row(i::Int, d::Float64, n_traits::Int)
    finite = isfinite(d)
    warn = finite && d >= n_traits
    value = finite ? d : missing
    if warn
        return _design_row(
            "latent_rank_$i", "WARN", "rank_vs_traits",
            value, Float64(n_traits),
            "requested latent rank is not smaller than the number of traits", "inspect")
    end
    return _design_row(
        "latent_rank_$i", "PASS", "none",
        value, Float64(n_traits),
        "requested latent rank is smaller than the number of traits", "keep")
end

function _summary_table(frames)
    status = String[]
    for fr in frames
        hasproperty(fr, :status) || continue
        append!(status, String.(fr.status))
    end
    lev = ("FAIL", "WARN", "INFO", "NOT_CHECKED", "PASS")
    keep_status = String[]
    keep_n = Int[]
    for name in lev
        n = count(isequal(name), status)
        if n > 0
            push!(keep_status, name)
            push!(keep_n, n)
        end
    end
    return (status = keep_status, n = keep_n)
end

_implication_trait(status) = status in ("FAIL", "WARN") ?
    "inspect coding, missingness, and latent-response inclusion before fitting" :
    "fit as planned, then check the fitted model with check_gllvmTMB()"

_implication_pair(status) = status in ("FAIL", "WARN") ?
    "inspect whether both traits should enter the first latent-response block" :
    "no pairwise pre-fit action"

_implication_design(status) = status in ("FAIL", "WARN") ?
    "inspect the formula before fitting" :
    "no design pre-fit action"

_implication_dependency(status) = status in ("FAIL", "WARN") ?
    "this is one categorical variable coded as several binary columns; keep it out of the latent block as-is, and either recode it as multinomial() or fix a deliberate reference level" :
    "no response-dependency pre-fit action"

function _filter_pass(fr)
    keep = findall(s -> s != "PASS", fr.status)
    cols = keys(fr)
    filtered = NamedTuple{Tuple(cols)}(Tuple(getproperty(fr, c)[keep] for c in cols))
    return filtered
end

function _recommendations(traits, pairs, design, dependencies, supported, reason)
    if !supported
        n = length(traits.trait)
        return (
            scope = fill("trait", n),
            status = fill("NOT_CHECKED", n),
            action = fill("unsupported", n),
            trait = Union{Missing,String}[t for t in traits.trait],
            evidence = fill(String(reason), n),
            model_implication = fill("fit is not blocked, but this pre-fit recommendation is unavailable", n),
        )
    end
    scope = String[]
    status = String[]
    action = String[]
    trait = Union{Missing,String}[]
    evidence = String[]
    model_implication = String[]
    for i in eachindex(traits.trait)
        push!(scope, "trait")
        push!(status, traits.status[i])
        push!(action, traits.action[i])
        push!(trait, traits.trait[i])
        push!(evidence, traits.message[i])
        push!(model_implication, _implication_trait(traits.status[i]))
    end
    if !isempty(pairs.status)
        for i in eachindex(pairs.status)
            ti = pairs.trait_i[i]
            tj = pairs.trait_j[i]
            label = (ti === missing || tj === missing) ? "NA / NA" : string(ti, " / ", tj)
            push!(scope, "pair")
            push!(status, pairs.status[i])
            push!(action, pairs.action[i])
            push!(trait, label)
            push!(evidence, pairs.message[i])
            push!(model_implication, _implication_pair(pairs.status[i]))
        end
    end
    for i in eachindex(design.status)
        push!(scope, "design")
        push!(status, design.status[i])
        push!(action, design.action[i])
        push!(trait, missing)
        push!(evidence, design.message[i])
        push!(model_implication, _implication_design(design.status[i]))
    end
    for i in eachindex(dependencies.status)
        push!(scope, "response_dependency")
        push!(status, dependencies.status[i])
        push!(action, dependencies.action[i])
        push!(trait, dependencies.traits[i])
        push!(evidence, dependencies.message[i])
        push!(model_implication, _implication_dependency(dependencies.status[i]))
    end
    fr = (; scope, status, action, trait, evidence, model_implication)
    return _filter_pass(fr)
end

function _settings_table(control, fam, source_shape, n_input_rows, n_screen_rows)
    return (
        var"module" = String[control.screening_module],
        family = String[fam.family],
        link = Union{Missing,String}[fam.link],
        source_shape = String[source_shape],
        n_input_rows = Int[n_input_rows],
        n_screen_rows = Int[n_screen_rows],
    )
end

function _drop_unseen_units(levels::Vector{String}, idx::Vector{Int})
    isempty(levels) && return levels, idx
    seen = falses(length(levels))
    for j in idx
        if j > 0
            seen[j] = true
        end
    end
    all(seen) && return levels, idx
    remap = zeros(Int, length(levels))
    new_levels = String[]
    for j in eachindex(levels)
        if seen[j]
            push!(new_levels, levels[j])
            remap[j] = length(new_levels)
        end
    end
    return new_levels, Int[j == 0 ? 0 : remap[j] for j in idx]
end

function _assemble_screen(;
    trait_levels::Vector{String},
    unit_levels::Vector{String},
    trait_idx::Vector{Int},
    unit_level_idx::Vector{Int},
    success::Vector{Float64},
    failure::Vector{Float64},
    trials::Vector{Float64},
    valid::BitVector,
    binary::BitVector,
    mode::String,
    design_matrix::Matrix{Float64},
    fam,
    control::ScreenControl,
    latent::Vector{Float64},
    source_shape::String,
    n_input_rows::Int,
)
    unit_levels, unit_level_idx = _drop_unseen_units(unit_levels, unit_level_idx)
    has_unit = !isempty(unit_levels)
    supported = fam.supported
    traits = _traits_table(
        trait_levels, trait_idx, unit_level_idx, has_unit,
        success, failure, trials, valid, mode, control, supported, fam.reason)
    if supported
        pairs = _pair_records(
            trait_levels, unit_levels, trait_idx, unit_level_idx, success, valid, binary, control)
        info = _affine_wide(
            trait_levels, unit_levels, trait_idx, unit_level_idx, success, valid, binary)
        dependencies = _dependencies_table(info)
        affine_row = _affine_design_row(info)
    else
        pairs = _empty_pairs()
        dependencies = _empty_dependencies()
        affine_row = nothing
    end
    units = _units_table(
        unit_levels, trait_idx, unit_level_idx, success, failure, valid, supported)
    design_rows = Any[_fixed_design_row(design_matrix)]
    if has_unit
        push!(design_rows, _unit_design_row(length(unit_levels)))
    end
    for (i, d) in enumerate(latent)
        push!(design_rows, _latent_design_row(i, d, length(trait_levels)))
    end
    if affine_row !== nothing
        push!(design_rows, affine_row)
    end
    design = _vcat_frames(design_rows, () -> _design_row("", "", "", missing, missing, "", ""))
    separation = _empty_separation()
    recommendations = _recommendations(traits, pairs, design, dependencies, supported, fam.reason)
    summary = _summary_table((traits, pairs, design, separation, dependencies))
    settings = _settings_table(control, fam, source_shape, n_input_rows, length(success))
    return GllvmTMBScreen(
        summary, traits, pairs, dependencies, units, design, separation,
        recommendations, settings, control)
end

_design_number(x::Real) = Float64(x)
_design_number(::Missing) = NaN

function _per_trait_design(n_kept, p, trait_idx, unit_pos, intercept::Bool, X)
    k = X === nothing ? 0 : size(X, 2)
    nblock = (intercept ? 1 : 0) + k
    nblock == 0 && throw(ArgumentError(
        "the fixed design has no columns; pass intercept=true or a unit-level X."))
    M = zeros(n_kept, p * nblock)
    for r in 1:n_kept
        j = trait_idx[r]
        base = (j - 1) * nblock
        if intercept
            M[r, base + 1] = 1
        end
        if k > 0
            off = base + (intercept ? 1 : 0)
            i = unit_pos[r]
            for t in 1:k
                M[r, off + t] = _design_number(X[i, t])
            end
        end
    end
    return M
end

function _shared_design(n_kept, kept_rows, intercept::Bool, X)
    k = X === nothing ? 0 : size(X, 2)
    n_col = (intercept ? 1 : 0) + k
    n_col == 0 && throw(ArgumentError(
        "the fixed design has no columns; pass intercept=true or an observation-level X."))
    M = zeros(n_kept, n_col)
    for (r, src) in enumerate(kept_rows)
        if intercept
            M[r, 1] = 1
        end
        if k > 0
            off = intercept ? 1 : 0
            for t in 1:k
                M[r, off + t] = _design_number(X[src, t])
            end
        end
    end
    return M
end

"""
    screen_gllvmtmb(Y::AbstractMatrix; family=Binomial(), link=LogitLink(),
                    unit=nothing, trait_names=nothing, weights=nothing,
                    failure=nothing, control=screen_control(),
                    latent_rank=nothing, intercept=true, X=nothing,
                    known_groups=nothing, Xcoef_fixed=nothing)
    screen_gllvmtmb(y::AbstractVector, trait; unit=nothing, weights=nothing,
                    failure=nothing, kwargs...)
    screen_gllvmTMB(...)

EXPERIMENTAL: pre-fit binomial screen, the Julia twin of gllvmTMB's `screen_gllvmTMB()`
for the Bernoulli and binomial tables. `screen_gllvmTMB` is an exported
alias of `screen_gllvmtmb` (R spelling).

`Y` is a trait × unit matrix, the same orientation as [`fit_gllvm`](@ref).
That is the transpose of a gllvmTMB wide data frame, whose rows are units
and whose `traits()` columns are the responses. A shared column of ones in
R's long formula `y ~ 1` is the vector method. The matrix method's default
`intercept=true` is gllvmTMB's wide expansion of `traits(...) ~ 1`, which
is a separate intercept for each trait (`0 + trait`), not one shared intercept.

`unit` is a length-`n` vector of unit labels (matrix method) or a label per
long row (vector method). `latent_rank` records the requested latent
dimension `d` from `latent(1 | unit, d = ...)` and does not fit that model.
`X` is a unit-level covariate matrix (`n × k`) on the matrix method, expanded
as trait-specific slopes `(0 + trait):X`, or an observation-level matrix on
the vector method.

The screen flags constant and sparse traits, exact duplicate or complement
pairs, rank-deficient fixed designs, and exact affine relations such as a
one-hot block. It does not remove traits.

Not in this slice: a `traits() ~ latent()` formula parser, `known_groups`,
`Xcoef_fixed`, and `screen_control(separation = "fixed")`.

# Examples

```julia
a = [ones(10); 0; 0]
b = copy(a)
c = repeat([0.0, 1.0], 6)
Y = permutedims([a b c])          # 3 traits × 12 units
scr = screen_gllvmtmb(Y; trait_names = ["a", "b", "c"], unit = 1:12,
                       latent_rank = 2)
screen_table(scr, "traits")
```
"""
function screen_gllvmtmb(Y::AbstractMatrix;
    family = Binomial(),
    link = LogitLink(),
    unit = nothing,
    trait_names = nothing,
    weights = nothing,
    failure = nothing,
    control::ScreenControl = screen_control(),
    latent_rank = nothing,
    intercept::Bool = true,
    X = nothing,
    known_groups = nothing,
    Xcoef_fixed = nothing,
)
    _check_slice_limits(control; known_groups, Xcoef_fixed)
    p, n = size(Y)
    (p >= 1 && n >= 1) || throw(ArgumentError("Y must have at least one trait and one unit."))
    weights !== nothing && failure !== nothing &&
        throw(ArgumentError("pass weights or failure, not both."))
    trait_levels = _trait_levels(trait_names, p)
    unit_levels, unit_index = _unit_levels_and_index(unit, n)
    if weights !== nothing && size(weights) != (p, n)
        throw(ArgumentError("weights must have the same size as Y ($(p) × $(n))."))
    end
    if failure !== nothing && size(failure) != (p, n)
        throw(ArgumentError("failure must have the same size as Y ($(p) × $(n))."))
    end
    if X !== nothing && size(X, 1) != n
        throw(ArgumentError("X must have one row per unit (n = $n)."))
    end
    trait_idx = Int[]
    unit_level_idx = Int[]
    unit_pos = Int[]
    success = Float64[]
    failure_v = Float64[]
    trials = Float64[]
    mode = failure !== nothing ? "cbind" : weights !== nothing ? "weights" : "bernoulli"
    for i in 1:n
        for j in 1:p
            y = _float_or_missing(Y[j, i])
            y === missing && continue
            if failure !== nothing
                f = _float_or_missing(failure[j, i])
                f === missing && continue
                push!(success, y)
                push!(failure_v, f)
                push!(trials, y + f)
            elseif weights !== nothing
                w = _float_or_missing(weights[j, i])
                push!(success, y)
                tr = w === missing ? NaN : w
                push!(failure_v, tr - y)
                push!(trials, tr)
            else
                push!(success, y)
                push!(failure_v, 1 - y)
                push!(trials, 1.0)
            end
            push!(trait_idx, j)
            push!(unit_level_idx, isempty(unit_index) ? 0 : unit_index[i])
            push!(unit_pos, i)
        end
    end
    isempty(success) && throw(ArgumentError("All response rows are missing."))
    valid, binary = _binomial_cells(success, failure_v, trials, mode)
    design_matrix = _per_trait_design(length(success), p, trait_idx, unit_pos, intercept, X)
    fam = _family_info(family, link)
    return _assemble_screen(;
        trait_levels, unit_levels, trait_idx, unit_level_idx,
        success, failure = failure_v, trials, valid, binary, mode,
        design_matrix, fam, control, latent = _latent_values(latent_rank),
        source_shape = "wide_traits", n_input_rows = n,
    )
end

"""
    screen_gllvmTMB(Y; kwargs...)

Alias of [`screen_gllvmtmb`](@ref), spelled like gllvmTMB's `screen_gllvmTMB()`.
"""
const screen_gllvmTMB = screen_gllvmtmb

function screen_gllvmtmb(y::AbstractVector, trait::AbstractVector;
    family = Binomial(),
    link = LogitLink(),
    unit = nothing,
    weights = nothing,
    failure = nothing,
    control::ScreenControl = screen_control(),
    latent_rank = nothing,
    intercept::Bool = true,
    X = nothing,
    known_groups = nothing,
    Xcoef_fixed = nothing,
)
    _check_slice_limits(control; known_groups, Xcoef_fixed)
    n = length(y)
    n >= 1 || throw(ArgumentError("y must have at least one observation."))
    length(trait) == n || throw(ArgumentError("trait must have the same length as y."))
    weights !== nothing && failure !== nothing &&
        throw(ArgumentError("pass weights or failure, not both."))
    if weights !== nothing && length(weights) != n
        throw(ArgumentError("weights must have the same length as y."))
    end
    if failure !== nothing && length(failure) != n
        throw(ArgumentError("failure must have the same length as y."))
    end
    if X !== nothing && size(X, 1) != n
        throw(ArgumentError("X must have one row per observation (n = $n)."))
    end
    raw_traits = String[_unit_label(trait[i]) for i in 1:n]
    trait_levels = sort!(unique(raw_traits))
    trait_index_of = Dict(trait_levels[j] => j for j in eachindex(trait_levels))
    unit_levels, unit_index = _unit_levels_and_index(unit, n)
    trait_idx = Int[]
    unit_level_idx = Int[]
    kept = Int[]
    success = Float64[]
    failure_v = Float64[]
    trials = Float64[]
    mode = failure !== nothing ? "cbind" : weights !== nothing ? "weights" : "bernoulli"
    for i in 1:n
        yi = _float_or_missing(y[i])
        yi === missing && continue
        if failure !== nothing
            f = _float_or_missing(failure[i])
            f === missing && continue
            push!(success, yi)
            push!(failure_v, f)
            push!(trials, yi + f)
        elseif weights !== nothing
            w = _float_or_missing(weights[i])
            push!(success, yi)
            tr = w === missing ? NaN : w
            push!(failure_v, tr - yi)
            push!(trials, tr)
        else
            push!(success, yi)
            push!(failure_v, 1 - yi)
            push!(trials, 1.0)
        end
        push!(trait_idx, trait_index_of[raw_traits[i]])
        push!(unit_level_idx, isempty(unit_index) ? 0 : unit_index[i])
        push!(kept, i)
    end
    isempty(success) && throw(ArgumentError("All response rows are missing."))
    valid, binary = _binomial_cells(success, failure_v, trials, mode)
    design_matrix = _shared_design(length(success), kept, intercept, X)
    fam = _family_info(family, link)
    return _assemble_screen(;
        trait_levels, unit_levels, trait_idx, unit_level_idx,
        success, failure = failure_v, trials, valid, binary, mode,
        design_matrix, fam, control, latent = _latent_values(latent_rank),
        source_shape = "long", n_input_rows = n,
    )
end

"""
    screen_table(x::GllvmTMBScreen, table="summary") -> NamedTuple

EXPERIMENTAL: extract one table from a pre-fit screen. `table` is one of `"summary"`,
`"traits"`, `"pairs"`, `"response_dependencies"`, `"units"`, `"design"`,
`"separation"`, `"recommendations"`, or `"settings"`. Columns are vectors
in the same order as gllvmTMB's `screen_table()`.
"""
function screen_table(x::GllvmTMBScreen, table::Union{Symbol,AbstractString} = :summary)
    x isa GllvmTMBScreen ||
        throw(ArgumentError("x must be a screen from screen_gllvmtmb()."))
    key = Symbol(table)
    if key ∉ _SCREEN_TABLES
        names = join(_SCREEN_TABLES, ", ")
        throw(ArgumentError("table must be one of: $names."))
    end
    return getfield(x, key)
end
