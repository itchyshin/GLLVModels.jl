"""
    gllvmTMB_check_consistency(fit; n_sim=100, seed=nothing, rule=:native,
                               estimate=false, format=:native)

Run the native marginal-score diagnostic on an ordinary, complete
Gaussian fit with one unit latent tier and response-specific intercepts.
This simulates measurements at the fitted parameters and returns the
score matrix and centering report described for the positional method.
Use `format=:text` for the simulation count, p-values, flags, and
parameter mean scores. Julia flags standardized mean scores, using the
estimated standard error of each score mean. Fit a long formula with
`keep_data=true` to retain the complete training grid.

Use `rule=:gllvmtmb` for the pinned R template's admission behavior on the
ordinary Gaussian and Poisson routes. Its consistency check refuses
because the TMB template does not draw new data, even though public
simulation is available. The native Gaussian check does not refit
replicates and requires `estimate=false`.
"""
function gllvmTMB_check_consistency(fit::Union{WideGaussianFit{<:GllvmFit},GllvmFit,PoissonFit};
        n_sim=100, seed=nothing, rule=:native, estimate=false, format=:native)
    rule isa Union{Symbol,AbstractString} ||
        throw(ArgumentError("rule must be native or gllvmtmb."))
    rule = Symbol(rule)
    rule === :gllvmtmb && throw(ArgumentError(
        "The consistency check cannot run: simulation not available for this template. " *
        "Use gllvmTMB_diagnose to check convergence and the fitted gradient."))
    rule === :native || throw(ArgumentError("rule must be native or gllvmtmb."))
    layout = _sigma_choice(format, "format", ("native", "text"))
    fit isa PoissonFit && throw(ArgumentError("The native consistency check supports Gaussian fits."))
    estimate === false || throw(ArgumentError("The native consistency check requires estimate=false."))
    n_sim isa Integer && !(n_sim isa Bool) || throw(ArgumentError("n_sim must be an integer."))
    seed isa Union{Nothing,Integer} && !(seed isa Bool) ||
        throw(ArgumentError("seed must be an integer or nothing."))
    core = fit isa WideGaussianFit ? fit.fit : fit
    if fit isa GllvmFit
        haskey(fit.pars, :training_frame) || throw(ArgumentError(
            "Fit a long Gaussian formula with keep_data=true to retain the training grid."))
        if _has_gaussian_record(fit)
            record = fit.integration.data
            all(record.mask) && all(iszero, record.offset) && !_is_gaussian_aghq(fit) ||
                throw(ArgumentError("The native consistency check requires a complete Gaussian ML grid without offsets."))
        end
    end
    data = fit isa WideGaussianFit ? _gaussian_report_data(fit) : _ordinary_gaussian_report(fit)
    _require_complete_y("gllvmTMB_check_consistency", data.Y)
    report = _gaussian_check_consistency(core, data.Y;
        n_sim, seed, X=data.X, Σ_phy=nothing, retained_intercept=true)
    return layout == "native" ? report : sprint(_show_gaussian_consistency, report)
end

function _show_gaussian_consistency(io::IO, report)
    diagnostics = report.diagnostics
    singular = "information_matrix_singular" in diagnostics
    println(io, "GLLVModels Gaussian score-consistency check")
    println(io, "n_sim: ", report.n_sim)
    marginal = if isfinite(report.marginal_p_value)
        @sprintf("%.3g", report.marginal_p_value)
    elseif singular
        "NA (information matrix singular)"
    else
        "NA (unavailable)"
    end
    println(io, "Marginal-score p-value: ", marginal)
    println(io, "Joint-score p-value: NA (native check reports marginal scores)")
    if diagnostics == ["no_centring_warning"]
        println(io, "This finite simulation did not detect score non-centring.")
    else
        println(io, "Diagnostics: ", join(diagnostics, ", "))
        if !isempty(report.flagged_parameters)
            println(io, "Parameters with |standardized mean score| > ",
                    @sprintf("%g", report.threshold), ": ", join(report.flagged_parameters, ", "))
        end
        if singular
            println(io, "The information matrix could not be inverted.")
        end
    end
    println(io, "Score centering alone cannot establish likelihood accuracy or interval calibration.")
    if !isempty(report.marginal_bias)
        println(io, "Marginal bias per parameter")
        for name in sort!(collect(keys(report.marginal_bias)))
            println(io, "  ", name, "  ", @sprintf("%.4f", report.marginal_bias[name]))
        end
    end
end
