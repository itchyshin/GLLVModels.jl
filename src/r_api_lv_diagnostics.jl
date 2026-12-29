const _CountLVDiagnosticFit = _LVFormulaFit{<:_CountLVVarianceFit}
const _NB2_LV_SIZE_CEILING = 1e4

_loadings(fit::_CountLVDiagnosticFit) = _lv_loadings(fit.fit)
_implied_Sigma_y(fit::_CountLVDiagnosticFit) =
    Matrix(extract_Sigma(fit; link_residual=:none).Sigma)
_has_residual_tier(fit::_CountLVDiagnosticFit) = any(>(0), fit.fit.unique_sd)

function _count_lv_information_summary(fit::_CountLVDiagnosticFit)
    fit.se || return (; sdreport_ok=missing, pd_hessian=missing, max_se=missing)
    H, _, p, _, _ = _lv_formula_information(fit)
    all(isfinite, H) || return (; sdreport_ok=false, pd_hessian=false, max_se=missing)
    chol = cholesky(Symmetric((H + H') / 2); check=false)
    issuccess(chol) || return (; sdreport_ok=true, pd_hessian=false, max_se=missing)
    variances = diag(inv(chol))[1:p]
    max_se = all(v -> isfinite(v) && v > 0, variances) ? sqrt(maximum(variances)) : missing
    return (; sdreport_ok=true, pd_hessian=true, max_se)
end

function sanity_multi(fit::_CountLVDiagnosticFit; y::Nothing=nothing, X::Nothing=nothing,
                      Σ_phy::Nothing=nothing, grad_tol::Real=1e-3,
                      gradient_thresh::Real=1e-2, se_thresh::Real=100,
                      io::Union{Nothing,IO}=nothing)
    native = invoke(sanity_multi, Tuple{Any}, fit)
    model = fit.fit
    Y, X, K = Int.(fit.response_matrix), fit.design, size(model.loadings, 2)
    objective(t) = _count_lv_formula_nll(model, t, Y, X, K)
    θ = model.packed
    g = ForwardDiff.gradient(objective, θ)
    max_gradient = maximum(abs, g)
    relative_gradient = maximum(abs.(g) .* max.(abs.(θ), 1)) / max(abs(model.loglik), 1)
    gradient_norm = norm(g)
    gradient_ok = isfinite(gradient_norm) && gradient_norm < grad_tol
    information = _count_lv_information_summary(fit)
    messages = copy(native.messages)
    model.converged || push!(messages, "optimizer did not report convergence")
    gradient_ok || push!(messages, "gradient norm exceeds grad_tol")
    information.pd_hessian === false &&
        push!(messages, "observed-information Hessian is not positive definite")
    pass = native.loadings_finite && model.converged && gradient_ok &&
           information.pd_hessian !== false
    result = merge(native, information, (; converged=model.converged, gradient_norm, gradient_ok,
                   max_gradient, relative_gradient, messages, pass))
    if information.sdreport_ok === false
        result = merge(result, (; sdreport_error="observed-information Hessian is non-finite"))
    end
    io === nothing || _print_sanity_multi(io, result, gradient_thresh, se_thresh)
    return result
end

_count_lv_size_boundary(x, ceiling) = !isfinite(x) || x >= ceiling

function _count_lv_relative_collapse(sd, threshold)
    length(sd) < 2 && return false
    largest = maximum(sd)
    return largest > 0 && minimum(sd) / largest < threshold
end

function _count_lv_boundary_flags(fit)
    flags = String[]
    any(x -> abs(x) < 1e-3, diag(fit.loadings)) && push!(flags, "near_zero_B_loading")
    sd = filter(isfinite, fit.unique_sd)
    if any(<(1e-4), sd) || _count_lv_relative_collapse(sd, 1e-3)
        push!(flags, "near_zero_sd_B")
    end
    return flags
end

function _count_lv_convergence(fit, sanity, flags)
    if !sanity.converged || !isfinite(fit.loglik) || !(sanity.relative_gradient < 1e-4)
        return "not_converged"
    end
    if !isempty(flags) ||
       (fit.sizes !== nothing && any(x -> _count_lv_size_boundary(x, _NB2_LV_SIZE_CEILING), fit.sizes))
        return "boundary"
    end
    if sanity.pd_hessian === false || (sanity.sdreport_ok === true && ismissing(sanity.max_se)) ||
       abs(fit.loglik) <= floatmin(Float64)
        return "degenerate"
    end
    return "converged"
end

function gllvmTMB_diagnose(fit::_CountLVDiagnosticFit; y::Nothing=nothing, X::Nothing=nothing,
                            Σ_phy::Nothing=nothing, var_tol::Real=1e-4, corr_tol::Real=0.995)
    base = invoke(gllvmTMB_diagnose, Tuple{Any}, fit; var_tol, corr_tol)
    flags = _count_lv_boundary_flags(fit.fit)
    boundary_flags = [base.boundary_flags; flags]
    # Native variance_boundary compares variances. The R health flag above uses SDs.
    any(x -> abs2(x) < var_tol, fit.fit.unique_sd) && push!(boundary_flags, "variance_near_zero:unit")
    status = _count_lv_convergence(fit.fit, base.sanity, flags)
    messages = copy(base.messages)
    status == "converged" || push!(messages, "fitted convergence status: $status")
    return merge(base, (; pass=base.pass && isempty(boundary_flags) && status == "converged",
                         boundary_flags, convergence_status=status, messages))
end

_count_lv_health_value(value::Missing) = "NA"
_count_lv_health_value(value::Bool) = value ? "TRUE" : "FALSE"
_count_lv_health_value(value::Real) = string(round(value; sigdigits=4))
_count_lv_health_value(value::AbstractString) = value

function _count_lv_health_table(fit, diag; gradient_thresh, se_thresh, psi_thresh,
                                psi_rel_thresh, phi_nbinom2_ceiling_thresh)
    all(t -> isfinite(t) && t >= 0, (gradient_thresh, se_thresh, psi_thresh,
        psi_rel_thresh, phi_nbinom2_ceiling_thresh)) ||
        throw(ArgumentError("health thresholds must be finite and nonnegative"))
    row(name, status, value, threshold, message, action) =
        (; component=name, status, value=_count_lv_health_value(value),
           threshold=string(threshold), message, action)
    passwarn(test) = test === true ? "PASS" : "WARN"
    s = diag.sanity
    verdict = diag.convergence_status
    flags = _count_lv_boundary_flags(fit.fit)
    rows = [
        row("optimizer_convergence", s.converged ? "PASS" : "FAIL", s.converged, "TRUE",
            "Julia optimizer reported convergence", "Inspect the optimizer result"),
        row("convergence_status", passwarn(verdict == "converged"), verdict, "converged",
            "Fitted convergence verdict", "Inspect the gradient, curvature and boundary rows"),
        row("max_gradient", passwarn(isfinite(s.max_gradient) && s.max_gradient < gradient_thresh),
            s.max_gradient, gradient_thresh, "Largest absolute fitted objective gradient",
            "Check predictor scaling and the optimizer result"),
        row("sdreport", passwarn(s.sdreport_ok), s.sdreport_ok === true, "TRUE",
            "Observed information available", "Check whether standard errors were requested"),
        row("pd_hessian", passwarn(s.pd_hessian), s.pd_hessian, "TRUE",
            "Positive-definite observed information", "Inspect rank and boundary estimates"),
        row("max_fixed_se", passwarn(!ismissing(s.max_se) && s.max_se < se_thresh),
            s.max_se, se_thresh, "Largest response intercept standard error",
            "Check predictor scaling and model identification"),
        row("boundary_flags", passwarn(isempty(flags)),
            isempty(flags) ? "none" : join(flags, ", "), "none",
            "Unit loading and standard-deviation boundary flags", "Inspect fitted unit effects"),
    ]
    sd = filter(isfinite, fit.fit.unique_sd)
    if !isempty(sd)
        passes = minimum(sd) >= psi_thresh && !_count_lv_relative_collapse(sd, psi_rel_thresh)
        push!(rows, row("near_zero_psi_unit", passwarn(passes), minimum(sd),
                       "$psi_thresh absolute / $psi_rel_thresh relative",
                       "Smallest fitted response-specific unit standard deviation",
                       "Inspect small or weakly identified unit variances"))
    end
    if fit.fit.sizes !== nothing
        for (response, size) in zip(fit.response_names, fit.fit.sizes)
            at_ceiling = _count_lv_size_boundary(size, phi_nbinom2_ceiling_thresh)
            message = at_ceiling ? "NB2 size at the Poisson limit" : "NB2 size below the reporting ceiling"
            push!(rows, row("boundary_phi_nbinom2_$response", passwarn(!at_ceiling), size,
                           phi_nbinom2_ceiling_thresh, message,
                           "Inspect response-specific overdispersion"))
        end
    end
    return (; (key => getproperty.(rows, key) for key in keys(first(rows)))...)
end

"""
    check_gllvmTMB(fit::_CountLVDiagnosticFit; format=:native, gradient_thresh=0.01,
                   se_thresh=100, psi_thresh=1e-4, psi_rel_thresh=0.01,
                   phi_nbinom2_ceiling_thresh=1e4)

Check an ordinary Poisson or NB2 latent-predictor fit. The native report
includes the Julia optimizer flag and the fitted convergence verdict.
`format=:table` gives the shared R report columns for convergence, score,
observed information and the fitted unit and NB2 dispersion boundaries.
The optimizer row reports Julia's Boolean flag. Dispersion screen thresholds
change the warning rows while the fitted verdict uses the fixed ceiling.
"""
function check_gllvmTMB(fit::_CountLVDiagnosticFit; format::Symbol=:native,
                        y::Nothing=nothing, X::Nothing=nothing, Σ_phy::Nothing=nothing,
                        var_tol::Real=1e-4, corr_tol::Real=0.995, gradient_thresh::Real=1e-2, se_thresh::Real=100,
                        psi_thresh::Real=1e-4, psi_rel_thresh::Real=1e-2,
                        phi_nbinom2_ceiling_thresh::Real=_NB2_LV_SIZE_CEILING)
    format in (:native, :table) || throw(ArgumentError("format must be :native or :table"))
    if format === :table
        diag = gllvmTMB_diagnose(fit; var_tol, corr_tol)
        return _count_lv_health_table(fit, diag; gradient_thresh, se_thresh, psi_thresh,
                                      psi_rel_thresh, phi_nbinom2_ceiling_thresh)
    end
    return invoke(check_gllvmTMB, Tuple{Any}, fit; var_tol, corr_tol)
end

"""
    fit_diagnostic_table(fit::_CountLVDiagnosticFit; format=:native, kwargs...)

Return the native diagnostic table for an ordinary count latent predictor.
Use `format=:table` for the shared R report columns and count-fit boundary
options accepted by [`check_gllvmTMB`](@ref).
"""
function fit_diagnostic_table(fit::_CountLVDiagnosticFit; format::Symbol=:native, kwargs...)
    format === :native && return invoke(fit_diagnostic_table, Tuple{Any}, fit; kwargs...)
    return check_gllvmTMB(fit; format, kwargs...)
end
