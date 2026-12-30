# Names a fit keeps when it was made through the formula front door (#1189).
#
# `gllvm(@formula(...), ...)` knows the name of every fixed-effect coefficient, and its
# long-table form also knows the species labels. The result types of the default Gaussian
# route and of the covariate routes hold both in `coefficient_names` and `species_names`.
# Both are empty on a fit made any other way.

# A copy of `fit` that holds the names. A result type without the two fields, and a name
# list that does not match the coefficients, leave the fit as it is.
function _with_formula_names(fit::T, coefficient_names, species_names = nothing) where {T}
    hasfield(T, :coefficient_names) && hasfield(T, :species_names) || return fit
    coefs = coefficient_names === nothing ? getfield(fit, :coefficient_names) :
            String[string(s) for s in coefficient_names]
    length(coefs) in (0, _n_formula_coefficients(fit)) || return fit
    species = species_names === nothing ? getfield(fit, :species_names) :
              String[string(s) for s in species_names]
    return T((f === :coefficient_names ? coefs : f === :species_names ? species :
              getfield(fit, f) for f in fieldnames(T))...)
end

_n_formula_coefficients(fit) = hasfield(typeof(fit), :γ) ? length(fit.γ) : length(fit.γc)
_n_formula_coefficients(fit::GllvmFit) =
    get(fit.pars, :β, nothing) === nothing ? 0 : length(fit.pars.β)

const _FormulaCovFit = Union{GllvmCovFit, NBGroupedCovFit, BetaGroupedCovFit, GammaGroupedCovFit,
    NB1GroupedCovFit, BetaBinomialGroupedCovFit, OrdinalPerTraitCovFit, ZIPCovFit, ZINBCovFit}

# Row names of `coef_table`: the names `confint` gives, with the fixed effects of a formula
# fit renamed. An intercept row becomes `trait_<species label>` (`trait_<row number>` when the
# labels are not known) and a slope row takes its formula name.
_formula_terms(fit, terms) = collect(String, terms)
function _formula_terms(fit::GllvmFit, terms)
    names = fit.coefficient_names
    isempty(names) && return collect(String, terms)
    p = fit.model.p
    intercepts = length(names) >= p && all(names[t] == "trait_$t" for t in 1:p)
    return String[_formula_term(t, r"^(beta)\[(\d+)\]$",
        (_, j) -> intercepts && j <= p ? _species_term(fit, j) : names[j]) for t in terms]
end
function _formula_terms(fit::_FormulaCovFit, terms)
    isempty(fit.coefficient_names) && return collect(String, terms)
    return String[_formula_term(t, r"^(beta|gamma)([zc]?)\[(\d+)\]$",
        (m, j) -> string(m[1] == "beta" ? _species_term(fit, j) :
                                          fit.coefficient_names[j],
                         m[2] == "z" ? " (zero part)" : m[2] == "c" ? " (count part)" : ""))
        for t in terms]
end
function _formula_term(term, pattern, rename)
    m = match(pattern, term)
    return m === nothing ? String(term) : rename(m, parse(Int, m.captures[end]))
end

_species_term(fit, j) =
    string("trait_", j <= length(fit.species_names) ? fit.species_names[j] : j)
