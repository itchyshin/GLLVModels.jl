# rows_jl.jl -- Julia-side row definitions. JROW[id] = function(DATADIR) -> Dict{String,Any} of quantities.
# KEY CONVENTION identical to rows_r.R:  ll ; b.t<j> trait intercepts ; g.<name> ; se.<key> ;
# S.<i>.<j> (i<=j) implied covariance Lambda Lambda' ; d.<name> dispersion ; ".rule" integration rule.
const JROW = Dict{String, Function}()
function read_csv(path)
    ls = readlines(path); hdr = [strip(h, '"') for h in split(ls[1], ',')]
    cols = Dict(h => Float64[] for h in hdr)
    for l in ls[2:end]
        isempty(strip(l)) && continue
        for (h, v) in zip(hdr, split(l, ','))
            push!(cols[h], v == "NA" ? NaN : something(tryparse(Float64, v), NaN))
        end
    end
    cols, hdr
end
rdata(DATADIR, id) = read_csv(joinpath(DATADIR, id * ".csv"))[1]
ynames(W) = sort([h for h in keys(W) if occursin(r"^y[0-9]+$", h)], by = h -> parse(Int, h[2:end]))
Ymat(W) = permutedims(reduce(hcat, [W[h] for h in ynames(W)]))   # p x n (traits x units)

conv_j(f) = f.converged ? 1.0 : 0.0   # converged flag that compare.py checks against R
llof(f) = hasproperty(f, :loglik) ? f.loglik : hasproperty(f, :logLik) ? f.logLik : loglikelihood(f)
betaof(f) = hasproperty(f, :pars) ? f.pars.β : hasproperty(f, :β) ? f.β : f.βc
lamof(f) = hasproperty(f, :pars) ? f.pars.Λ : hasproperty(f, :Λ) ? f.Λ : f.Λc
function std_out(f, Y; N = nothing, se = true, xnames = String[], sigma = true, Xd = nothing)
    o = Dict{String, Any}()
    o["ll"] = llof(f)
    b = try betaof(f) catch; nothing end
    b === nothing || for (j, v) in enumerate(b); o["b.t$j"] = v; end
    if sigma
        L = try lamof(f) catch; nothing end
        L === nothing || (S = L * L'; for i in 1:size(S, 1), j in i:size(S, 2); o["S.$i.$j"] = S[i, j]; end)
    end
    if se
        try
            tab = f isa GllvmFit ? standard_errors(f, Y) :
                  (N === nothing ? (Xd === nothing ? confint(f, Y) : confint(f, Y; X = Xd)) : confint(f, Y; N = N))
            for (t, s) in zip(tab.term, tab.se)
                m = match(r"^beta\[(\d+)\]$", t)
                m !== nothing && (o["se.b.t$(m.captures[1])"] = s)
                m = match(r"^gamma\[(\d+)\]$", t)
                m !== nothing && (o["se.g.$(xnames[parse(Int, m.captures[1])])"] = s)
                m = match(r"^(?:gamma|γ)\[(\d+)\]$", t)
                m === nothing && (m = match(r"^(x\d+)$", t); m !== nothing && (o["se.g.$(m.captures[1])"] = s))
                o["#se_raw.$t"] = s
            end
        catch e
            o[".note"] = "SE_FAILED: " * first(sprint(showerror, e), 150)
        end
    end
    o["conv"] = f.converged ? 1.0 : 0.0
    try o["npar"] = Float64(dof(f)) catch e; o["#txt.npar_err"] = first(sprint(showerror, e), 100) end   # kept only for NPAR_ROWS
    o
end
function fitrow(id; fam, K = 1, N = nothing, disp = nothing, rule = "Laplace", kw = (;), se = true)
    function (DATADIR)
        W = rdata(DATADIR, id); Y = Ymat(W)
        Nm = N === nothing ? nothing : N(W, Y)
        f = Nm === nothing ? fit_gllvm(Y; family = fam, K = K, kw...) : fit_gllvm(Y; family = fam, K = K, N = Nm, kw...)
        o = std_out(f, Y; N = Nm, se = se)
        disp === nothing || merge!(o, disp(f))
        try o["npar"] = Float64(dof(f)) catch e; o["#txt.npar_err"] = first(sprint(showerror, e), 100) end   # kept only for NPAR_ROWS
        try Yf = all(isinteger, Y) ? Int.(Y) : Y; v = vec(Nm === nothing ? fitted(f, Yf) : fitted(f, Yf; N = Nm)); for i in 1:6; o["fv.$i"] = v[i]; end catch e; o["#txt.fv_err"] = first(sprint(showerror, e), 100) end   # kept only for FV_ROWS
        o[".rule"] = rule
        o
    end
end
vecd(nm, v) = Dict{String, Any}("d.$nm.$i" => x for (i, x) in enumerate(v))

JROW["fam_gaussian_identity"] = fitrow("gauss"; fam = Normal(), K = 1, rule = "exact",
    disp = f -> Dict{String, Any}("d.sigma_eps" => f.pars.σ_eps))
JROW["fam_gaussian_k2"] = fitrow("gauss_k2"; fam = Normal(), K = 2, rule = "exact",
    disp = f -> Dict{String, Any}("d.sigma_eps" => f.pars.σ_eps))
JROW["fam_poisson_log"] = fitrow("pois"; fam = Poisson(), K = 1)
JROW["fam_poisson_log_k2"] = fitrow("pois_k2"; fam = Poisson(), K = 2)
JROW["fam_binomial_logit"] = fitrow("bin_logit"; fam = Binomial(), K = 1, kw = (; link = LogitLink()))
JROW["fam_binomial_probit"] = fitrow("bin_probit"; fam = Binomial(), K = 1, kw = (; link = ProbitLink()))
JROW["fam_binomial_cloglog"] = fitrow("bin_cloglog"; fam = Binomial(), K = 1, kw = (; link = CLogLogLink()))
JROW["fam_binomial_trials"] = fitrow("bin_n10"; fam = Binomial(), K = 1, N = (W, Y) -> fill(10, size(Y)...))
JROW["fam_nbinom2"] = fitrow("nb2"; fam = NegativeBinomial(), K = 1, kw = (; disp_group = :species),
    disp = f -> vecd("phi", f.r_group))
JROW["fam_beta_logit"] = fitrow("beta"; fam = GLLVModels.Beta(), K = 1, disp = f -> vecd("phi", f.φ))
JROW["fam_gamma_log"] = fitrow("gamma"; fam = Gamma(), K = 1, disp = f -> vecd("phi", 1.0 ./ f.α))
JROW["fam_lognormal"] = fitrow("lognormal"; fam = GLLVModels.Lognormal(), K = 1, disp = f -> vecd("sigma", f.σ))

ints(M) = Int.(round.(M))
JROW["fam_gamma_log"] = fitrow("gamma"; fam = Gamma(), K = 1, kw = (; disp_group = :species), disp = f -> vecd("phi", f.α))
JROW["fam_lognormal"] = fitrow("lognormal"; fam = GLLVModels.Lognormal(), K = 1, disp = f -> Dict{String, Any}("d.sigma" => f.σ))
JROW["fam_nbinom1"] = fitrow("nb1"; fam = NB1(), K = 1, disp = f -> vecd("phi", f.φ))
JROW["fam_student_fixed_df"] = fitrow("student"; fam = StudentTFamily(4.0), K = 1, kw = (; disp_group = :species), disp = f -> vecd("sigma", f.σ))
JROW["fam_student_est_df"] = fitrow("student"; fam = StudentTFamily(), K = 1, kw = (; disp_group = :species),
    disp = f -> merge(vecd("sigma", f.σ), vecd("df", f.ν)))
JROW["fam_tweedie"] = function (DATADIR)
    W = rdata(DATADIR, "tweedie"); Y = Ymat(W)
    # conditional on power: power pinned at 1.5 (the simulation truth), matching R tweedie(p = 1.5)
    # (logit_p_tweedie mapped out), so SEs are like-for-like (neither side carries power in the Hessian)
    f = fit_tweedie_gllvm_grouped(Y; K = 1, power = 1.5)
    o = std_out(f, Y; se = true)
    merge!(o, vecd("phi", f.φ)); o[".rule"] = "Laplace"; o
end
JROW["fam_ordinal_probit"] = function (DATADIR)
    W = rdata(DATADIR, "ord_probit"); Y = ints(Ymat(W))
    f = fit_ordinal_gllvm_pertrait(Y; K = 1, link = ProbitLink())
    o = std_out(f, Y; se = true); o["#txt.tau"] = string(f.τ); merge!(o, vecd("cut", vec(permutedims(f.τ[:, 2:end])))); o[".rule"] = "Laplace"; o
end
JROW["fam_ordinal_logit"] = function (DATADIR)
    W = rdata(DATADIR, "ord_logit"); Y = ints(Ymat(W))
    f = fit_ordinal_gllvm_pertrait(Y; K = 1, link = LogitLink())
    o = std_out(f, Y; se = true); o["#txt.tau"] = string(f.τ); merge!(o, vecd("cut", vec(permutedims(f.τ[:, 2:end])))); o[".rule"] = "Laplace"; o
end
JROW["fam_betabinomial"] = fitrow("betabin"; fam = BetaBinom(), K = 1, N = (W, Y) -> fill(10, size(Y)...), disp = f -> vecd("phi", f.φ))
JROW["fam_truncated_poisson"] = fitrow("trpois"; fam = TruncatedPoisson(), K = 1)
JROW["fam_truncated_nbinom2"] = fitrow("trnb2"; fam = TruncatedNegBin2(), K = 1, kw = (; disp_group = :species), disp = f -> vecd("phi", f.r))
JROW["fam_censored_poisson"] = function (DATADIR)
    W = rdata(DATADIR, "cenpois"); Y = Ymat(W)
    C = permutedims(reduce(hcat, [W["c$j"] for j in 1:size(Y, 1)])) .== 1
    f = fit_censored_poisson_gllvm(Y; K = 1, censored = BitMatrix(C))
    o = std_out(f, Y; se = true); o[".rule"] = "Laplace"; o
end
for (id, d, fn) in (("fam_delta_gamma", "dgamma", fit_delta_gamma_gllvm), ("fam_delta_lognormal", "dlnorm", fit_delta_lognormal_gllvm))
    JROW[id] = function (DATADIR)
        W = rdata(DATADIR, d); Y = Ymat(W)
        f = fn(Y; K = 1, predictor = :shared, disp_group = :species)
        o = std_out(f, Y; se = true); o[".rule"] = "Laplace"; o
    end
end
JROW["fam_delta_beta"] = function (DATADIR)
    W = rdata(DATADIR, "dbeta"); Y = Ymat(W)
    f = fit_beta_hurdle_gllvm(Y; K = 1)
    o = std_out(f, Y; se = true); o[".rule"] = "Laplace"; o
end
JROW["fam_zi_poisson"] = function (DATADIR)
    W = rdata(DATADIR, "zip"); Y = Ymat(W); f = fit_zip_gllvm(Y; K = 1)
    o = std_out(f, Y; se = true); merge!(o, vecd("zi", 1 ./(1 .+ exp.(-f.βz)))); o[".rule"] = "Laplace"
    # ZIPFit confint names the count intercepts betac[j] (std_out matches beta[j] only): map them to se.b.t<j> (6 Dec PM, parity-ext2-1206)
    for (k, v) in collect(o); m = match(r"^#se_raw\.betac\[(\d+)\]$", k); m === nothing || (o["se.b.t$(m.captures[1])"] = v); end
    o
end
JROW["fam_zi_nbinom2"] = function (DATADIR)
    # R-twin route: per-trait phi, observed-curvature Laplace (matches gllvmTMB zi_nbinom2()); no SE on this route
    W = rdata(DATADIR, "zinb"); Y = Ymat(W); f = fit_zi_gllvm(Y; family = zi_nbinom2(), K = 1)
    o = std_out(f, Y; se = false); merge!(o, vecd("zi", f.zi), vecd("phi", f.phi)); o[".rule"] = "Laplace"; o
end
JROW["fam_zi_binomial"] = function (DATADIR)
    W = rdata(DATADIR, "zib"); Y = Ymat(W)
    Nm = haskey(W, "N") ? Int.(round.(permutedims(repeat(W["N"], 1, size(Y, 1))))) : fill(10, size(Y)...)   # per-row N (traits x units)
    f = fit_zi_gllvm(Y; family = zi_binomial(), K = 1, trials = Nm)
    o = std_out(f, Y; se = false); merge!(o, vecd("zi", f.zi)); o[".rule"] = "Laplace"; o
end

function xrow(id; fam, K = 1, fn = nothing, kw = (;), N = nothing, disp = nothing, rule = "Laplace", mask = false)
    function (DATADIR)
        W = rdata(DATADIR, id); Y = Ymat(W); p, n = size(Y)
        X = zeros(p, n, 1); for j in 1:p, i in 1:n; X[j, i, 1] = W["x1"][i]; end
        f = fn === nothing ? fit_gllvm_cov(Y; family = fam, K = K, X = X, kw...) : fn(Y, X)
        o = std_out(f, Y; N = N, se = true, xnames = ["x1"], Xd = X)
        if hasproperty(f, :γ)
            for (k, v) in enumerate(f.γ); o["g.x$k"] = v; end
        elseif hasproperty(f, :pars) && hasproperty(f.pars, :γ) && f.pars.γ !== nothing
            for (k, v) in enumerate(f.pars.γ); o["g.x$k"] = v; end
        end
        disp === nothing || merge!(o, disp(f))
        o[".rule"] = rule; o[".note"] = get(o, ".note", "") * " " * string(typeof(f)); o
    end
end

JROW["cov_poisson_x"] = xrow("pois_x"; fam = Poisson())
JROW["cov_binomial_x"] = xrow("bin_x"; fam = Binomial())
JROW["cov_nbinom2_x"] = xrow("nb2_x"; fam = NegativeBinomial(), fn = (Y, X) -> fit_nb_gllvm_grouped_cov(Y; X = X, K = 1), disp = f -> vecd("phi", f.r_group))
JROW["cov_ordinal_x"] = xrow("ord_x"; fam = nothing, fn = (Y, X) -> fit_ordinal_gllvm_pertrait_cov(ints(Y); X = X, K = 1, link = ProbitLink()))
JROW["fam_gaussian_missing_cells"] = function (DATADIR)
    W = rdata(DATADIR, "gauss_na"); Y = Ymat(W); mask = .!isnan.(Y); Y0 = ifelse.(mask, Y, 0.0)
    f = fit_gllvm(Y0; family = Normal(), K = 1, mask = mask)
    o = std_out(f, Y0; se = true); o["d.sigma_eps"] = f.pars.σ_eps; o[".rule"] = "exact"; o
end

JROW["cov_gaussian_x"] = function (DATADIR)
    W = rdata(DATADIR, "gauss_x"); Y = Ymat(W); p, n = size(Y)
    X = zeros(p, n, p + 1); for j in 1:p, i in 1:n; X[j, i, j] = 1.0; X[j, i, p + 1] = W["x1"][i]; end
    f = fit_gaussian_gllvm(Y; K = 1, X = X)
    o = Dict{String,Any}("ll" => f.logLik, "d.sigma_eps" => f.pars.σ_eps, "conv" => f.converged ? 1.0 : 0.0)
    for j in 1:p; o["b.t$j"] = f.pars.β[j]; end
    o["g.x1"] = f.pars.β[p + 1]
    L = f.pars.Λ; S = L * L'; for i in 1:p, j in i:p; o["S.$i.$j"] = S[i, j]; end
    try
        tab = standard_errors(f, Y; X = X)
        for (t, s) in zip(tab.term, tab.se)
            m = match(r"^beta\[(\d+)\]$", t)
            if m !== nothing; k = parse(Int, m.captures[1]); o[k <= p ? "se.b.t$k" : "se.g.x1"] = s; end
            o["#se_raw.$t"] = s
        end
    catch e; o[".note"] = "SE_FAILED: " * first(sprint(showerror, e), 150); end
    o[".rule"] = "exact"; o
end

## ---- structured rows ----------------------------------------------------------------------------
function smat!(o, S, key = "S"); for i in 1:size(S, 1), j in i:size(S, 2); o["$key.$i.$j"] = S[i, j]; end; o; end
function gen_extract(f; level = nothing)
    o = Dict{String, Any}()
    o["ll"] = llof(f)
    try; c = coef(f); for (j, v) in enumerate(c); o["b.t$j"] = v; end; catch e; o["#txt.coef_err"] = first(sprint(showerror, e), 100); end
    try
        S = if f isa GaussianSourcesFit
            first(values(f.trait_covariances))
        else level === nothing ? extract_Sigma(f).Sigma : extract_Sigma(f; level = level).Sigma end
        S isa NamedTuple && (S = S.Sigma)
        smat!(o, S)
    catch e; o["#txt.sigma_err"] = first(sprint(showerror, e), 150); end
    hasproperty(f, :sigma_eps) && f.sigma_eps isa Real && (o["d.sigma_eps"] = f.sigma_eps)
    o["#txt.fields"] = string(fieldnames(typeof(f)))
    hasproperty(f, :converged) && (o["conv"] = f.converged ? 1.0 : 0.0)
    o
end
function phy_jrow(id; unique = false, mode = :latent)
    function (DATADIR)
        W = rdata(DATADIR, id); Y = Ymat(W)
        sp = ["sp$(Int(u))" for u in W["unit"]]
        nwk = strip(read(joinpath(DATADIR, "phylo.nwk"), String))
        f = if mode == :latent
            fit_phylo_latent_gllvm(Y, sp; d = 1, tree = nwk, unique = unique)
        else
            error("mode not implemented")
        end
        o = gen_extract(f; level = :phy); o["d.sigma_eps"] = sqrt(f.residual_variance[1]); o[".rule"] = "exact"
        try   # beta block first (6 Dec PM, parity-ext2-1206); unique-Psi fits refuse vcov (invalid_curvature): SE left uncompared
            V = vcov(f); for j in 1:size(Y, 1); o["se.b.t$j"] = sqrt(V[j, j]); end
        catch e; o["#txt.se_skip"] = first(sprint(showerror, e), 120); end
        o
    end
end
JROW["str_phylo_latent_d1"] = phy_jrow("phylo")
JROW["str_phylo_latent_unique"] = phy_jrow("phylo"; unique = true)
# str_phylo_latent_poisson: Julia main has no exported multi-trait non-Gaussian phylo_latent fitter
# (phylo_poisson_xlv.jl is an internal S1 proof; fit_phylo_glm is a per-species intercept, a different model).
# PR #1658 added fit_phylo_latent_poisson_gllvm (Poisson, log link, d, tree, unique = FALSE). The JROW is
# defined only when that function exists, so on main jl_driver still raises NO_JULIA_ROW_DEFINED and compare.py
# keeps the row MISSING_IN_JULIA; with #1658 installed the row is scored (gllvm-build-1206, 6 Dec).
if isdefined(GLLVModels, :fit_phylo_latent_poisson_gllvm)
    JROW["str_phylo_latent_poisson"] = function (DATADIR)
        W = rdata(DATADIR, "phylo_pois"); Y = Ymat(W)
        sp = ["sp$(Int(u))" for u in W["unit"]]
        nwk = strip(read(joinpath(DATADIR, "phylo.nwk"), String))
        f = GLLVModels.fit_phylo_latent_poisson_gllvm(Y, sp; d = 1, tree = nwk)
        o = Dict{String, Any}("ll" => f.loglik)
        for (j, v) in enumerate(f.beta); o["b.t$j"] = v; end
        smat!(o, f.Sigma_phy)
        o["conv"] = f.converged ? 1.0 : 0.0
        o[".rule"] = "Laplace"; o
    end
end
JROW["str_kernel_latent"] = function (DATADIR)
    W = rdata(DATADIR, "animal"); Y = Ymat(W); n = size(Y, 2)
    A = readlines(joinpath(DATADIR, "animal_A.csv"))[2:end]; K = permutedims(reduce(hcat, [parse.(Float64, split(l, ',')) for l in A]))
    f = fit_kernel_latent_gllvm(Y, K + 1e-8I, collect(1:n), 1; name = :g)
    o = gen_extract(f; level = :g); o[".rule"] = "exact"; o
end
JROW["str_animal_latent"] = JROW["str_kernel_latent"]
JROW["str_twolevel_gaussian"] = function (DATADIR)
    W = rdata(DATADIR, "gauss_rep"); Y = Ymat(W); ind = Int.(W["unit"])
    f = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    o = Dict{String, Any}("ll" => f.loglik, "conv" => f.converged ? 1.0 : 0.0)
    for j in 1:size(Y, 1); o["b.t$j"] = mean(Y[j, :]); end   # fit_twolevel_gaussian centres on the trait means (no beta field)
    smat!(o, f.Σ_B, "SB"); smat!(o, f.Σ_W, "SW")
    o[".rule"] = "exact"; o
end
# unit-tier rows: R dep/indep/latent(unique) on unitf + shared observation-level sigma_eps
# == Julia explicit-grouping Gaussian fit (one GroupingTerm on :unit, one shared residual SD).
function unit_grouped_j(DATADIR, term)
    W = rdata(DATADIR, "gauss_rep"); Y = Ymat(W); ind = Int.(W["unit"])
    f = fit_gllvm(Y; family = Normal(), grouping = [term], unit = ind)
    o = Dict{String, Any}("ll" => f.loglik, "conv" => f.converged ? 1.0 : 0.0)
    for (j, v) in enumerate(f.beta); o["b.t$j"] = v; end
    smat!(o, f.term_covariances[1], "SB"); o["d.sigma_eps"] = f.sigma_eps
    try   # beta block first (6 Dec PM, parity-ext2-1206); unique-Psi fits refuse vcov (invalid_curvature): SE left uncompared
        V = vcov(f); for j in 1:size(Y, 1); o["se.b.t$j"] = sqrt(V[j, j]); end
    catch e; o["#txt.se_skip"] = first(sprint(showerror, e), 120); end
    o[".rule"] = "exact"; o
end
JROW["str_dep_unit_gaussian"] = DATADIR -> unit_grouped_j(DATADIR, GroupingTerm(:unit; mode = :dep))
JROW["str_indep_unit_gaussian"] = DATADIR -> unit_grouped_j(DATADIR, GroupingTerm(:unit; mode = :indep))
JROW["str_latent_unique_unit_gaussian"] = DATADIR -> unit_grouped_j(DATADIR, GroupingTerm(:unit; mode = :latent, rank = 1, unique = true))

## ---- feature rows ---------------------------------------------------------------------------------
function base_j(DATADIR; id = "pois", K = 1)
    W = rdata(DATADIR, id); Y = Int.(round.(Ymat(W))); (fit_gllvm(Float64.(Y); family = Poisson(), K = K), Y)
end
JROW["ext_logLik_AIC_BIC"] = function (DATADIR)
    f, Y = base_j(DATADIR); n = length(Y)
    Dict{String, Any}("ll" => loglikelihood(f), "aic" => aic(f), "bic" => bic(f, n), "nobs" => n, "df" => dof(f), ".rule" => "Laplace")
end
JROW["ext_vcov"] = function (DATADIR)
    f, Y = base_j(DATADIR); V = vcov(f, Float64.(Y)); o = Dict{String, Any}()
    for i in 1:5; o["V.$i.$i"] = V[i, i]; end; o["V.1.2"] = V[1, 2]; o
end
JROW["ext_standard_errors"] = function (DATADIR)
    f, Y = base_j(DATADIR); t = confint(f, Float64.(Y)); o = Dict{String, Any}("x.n_rows" => length(t.term), "n.fixed" => count(s -> startswith(s, "beta["), t.term))
    for (tm, s) in zip(t.term, t.se); m = match(r"^beta\[(\d+)\]$", tm); m === nothing || (o["se.b.t$(m.captures[1])"] = s); end   # 6 Dec PM
    o
end
JROW["ext_fitted"] = function (DATADIR)
    f, Y = base_j(DATADIR); v = vec(fitted(f, Y)); o = Dict{String, Any}("n.cells" => length(v)); for i in 1:10; o["f.$i"] = v[i]; end; o
end
JROW["ext_predict"] = function (DATADIR)
    f, Y = base_j(DATADIR); pr = predict(f, Y; type = :response); v = vec(pr isa NamedTuple ? first(values(pr)) : pr); o = Dict{String, Any}("n.cells" => length(v)); for i in 1:10; o["p.$i"] = v[i]; end; o
end
JROW["ext_residuals"] = function (DATADIR)
    f, Y = base_j(DATADIR); r = residuals(f, Y); Dict{String, Any}("n.cells" => length(r), "x.mean" => mean(r))
end
JROW["ext_simulate"] = function (DATADIR)
    f, Y = base_j(DATADIR); s = simulate(f, size(Y, 2); rng = MersenneTwister(1)); Dict{String, Any}("n.cells" => length(s), "x.n_sims" => 1, "x.mean" => mean(s))
end
function ci_pick(t, o, only1 = false)
    lo = hasproperty(t, :lower) ? t.lower : t.lo; hi = hasproperty(t, :upper) ? t.upper : t.hi
    for (term, l, h) in zip(t.term, lo, hi)
        m = match(r"^beta\[(\d+)\]$", term); m === nothing && continue
        o["lo.b.t$(m.captures[1])"] = l; o["hi.b.t$(m.captures[1])"] = h
    end
    o
end
JROW["ext_confint_wald"] = DATADIR -> (f_Y = base_j(DATADIR); ci_pick(confint(f_Y[1], Float64.(f_Y[2]); method = :wald), Dict{String, Any}()))
JROW["ext_confint_profile"] = DATADIR -> (f_Y = base_j(DATADIR); ci_pick(confint(f_Y[1], Float64.(f_Y[2]); method = :profile, parm = "beta[1]"), Dict{String, Any}()))
JROW["ext_extract_Sigma"] = function (DATADIR)
    f, Y = base_j(DATADIR); S = sigma_y_site(f, Y); smat!(Dict{String, Any}(), S)   # PoissonFit has no extract_Sigma method; sigma_y_site = Lambda Lambda' + diag(link residual)
end
JROW["ext_extract_correlations"] = function (DATADIR)
    f, Y = base_j(DATADIR); C = correlation(f, Y); C = C isa NamedTuple ? first(values(C)) : C; smat!(Dict{String, Any}(), C, "R")
end
JROW["ext_extract_communality"] = function (DATADIR)
    f, Y = base_j(DATADIR); c = communality(f, Y); Dict{String, Any}("c.$i" => v for (i, v) in enumerate(vec(c isa NamedTuple ? first(values(c)) : c)))
end
JROW["ext_extract_ordination_getLV"] = function (DATADIR)
    f, Y = base_j(DATADIR); Z = getLV(f, Y); L = getLoadings(f)
    size(Z, 1) == size(L, 2) || (Z = Z)
    P = size(Z, 2) == size(L, 2) ? Z * L' : permutedims(Z) * L'
    o = Dict{String, Any}(); for i in 1:2, j in 1:5; o["ZL.$i.$j"] = P[i, j]; end; o
end
JROW["ext_anova_lrt"] = function (DATADIR)
    f1, Y = base_j(DATADIR; K = 1); f2, _ = base_j(DATADIR; K = 2); a = gllvm_anova(f1, f2)
    Dict{String, Any}("n.rows" => 2, "ll1" => loglikelihood(f1), "ll2" => loglikelihood(f2), "npar.1" => a.npar[1], "npar.2" => a.npar[2],
        "dev.1" => a.deviance[1], "dev.2" => a.deviance[2], "df.2" => a.df[2], "lrt" => a.LRT[2], "lrt.p" => a.pvalue[2])
end

## ---- behaviour rows (Gaussian base) -----------------------------------------------------------------
function callany(fn, f, Y; kw...)
    last = nothing; real = nothing
    for thunk in (() -> fn(f; kw...), () -> fn(f, Y; kw...), () -> fn(f; y = Y, kw...), () -> fn(Y, f; kw...))
        try; return thunk(); catch e; last = e; e isa MethodError || (real = something(real, e)); end
    end
    throw(real === nothing ? last : real)
end
gbase_j(DATADIR; id = "gauss") = (W = rdata(DATADIR, id); Y = Ymat(W); (fit_gllvm(Y; family = Normal(), K = 1), Y))
behj(fn; kw...) = function (DATADIR)
    f, Y = gbase_j(DATADIR); r = callany(fn, f, Y; kw...)
    Dict{String, Any}("beh.ok" => 1.0, "x.class" => string(typeof(r)))
end
JROW["ext_coef_tidy"] = function (DATADIR); f, Y = gbase_j(DATADIR); callany(tidy, f, Y); coef(f); Dict{String, Any}("beh.ok" => 1.0); end
# ext_update: deliberately no JROW. GLLVModels.jl defines update only for TemporalGaussianFit (no update(::GllvmFit)),
# so jl_driver raises NO_JULIA_ROW_DEFINED and compare.py classes the row MISSING_IN_JULIA (same precedent as str_phylo_latent_poisson).
JROW["ext_extract_Sigma_table"] = behj(extract_Sigma_table)
JROW["ext_extract_residual_cov_cor"] = function (DATADIR); f, Y = gbase_j(DATADIR); callany(extract_residual_cov, f, Y); callany(extract_residual_cor, f, Y); Dict{String, Any}("beh.ok" => 1.0); end
JROW["ext_extract_proportions"] = behj(extract_proportions)
JROW["ext_extract_latent_scores"] = behj(extract_latent_scores)
JROW["ext_ordination_uncertainty"] = function (DATADIR)   # Julia method is defined for Poisson/NB/Beta/Gamma/Exponential/Binomial fits, not GllvmFit
    f, Y = base_j(DATADIR); r = ordination_uncertainty(f, Y; n_boot = 20, rng = MersenneTwister(1))
    Dict{String, Any}("beh.ok" => 1.0, "x.class" => string(typeof(r)), ".note" => "run on the Poisson base fit: Julia ordination_uncertainty has no Gaussian (GllvmFit) method")
end
JROW["ext_extract_loadings"] = behj(extract_loadings)
JROW["ext_getREsd"] = behj(getREsd)
JROW["ext_extract_rotated_loadings_table"] = behj(extract_rotated_loadings_table)
JROW["ext_loading_ci"] = behj(loading_ci)
JROW["ext_flag_unreliable_loadings"] = function (DATADIR)   # needs a confirmatory fit (like R, refuses an unpinned Lambda)
    W = rdata(DATADIR, "gauss"); Y = Ymat(W); Yc = Y .- mean(Y, dims = 2)
    M = fill(NaN, size(Y, 1), 1); M[1, 1] = 1.0
    f = fit_gaussian_gllvm(Yc; K = 1, lambda_constraint = M)
    r = flag_unreliable_loadings(f, Yc)
    Dict{String, Any}("beh.ok" => 1.0, "x.class" => string(typeof(r)))
end
JROW["ext_profile_targets_tmbprofile"] = behj(profile_targets)
JROW["ext_diagnostics"] = function (DATADIR); f, Y = gbase_j(DATADIR); callany(gllvmTMB_diagnose, f, Y); callany(check_gllvmTMB, f, Y); callany(sanity_multi, f, Y); Dict{String, Any}("beh.ok" => 1.0); end
JROW["ext_confint_inspect"] = behj(confint_inspect)
JROW["ext_select_lv"] = function (DATADIR); W = rdata(DATADIR, "gauss"); Y = Ymat(W); select_lv(Y; family = Normal(), Kmax = 2); Dict{String, Any}("beh.ok" => 1.0); end
JROW["ext_extract_cutpoints"] = function (DATADIR)
    W = rdata(DATADIR, "ord_probit"); Y = ints(Ymat(W)); f = fit_ordinal_gllvm_pertrait(Y; K = 1, link = ProbitLink()); extract_cutpoints(f); Dict{String, Any}("beh.ok" => 1.0)
end

## ---- seed-averaged Monte Carlo drivers (5 Dec, antigravity-1205-mc; rule approved by Shinichi 5 Dec 5:40 AM) --------------------
## Same rule as rows_r.R: fixed seed set, per-seed statistic, seed-average within MC_Z = 4 Monte Carlo standard errors (sd across seeds / sqrt(#seeds))
## of a deterministic target; emitted as 1/0 flags mc.ok.* (compared) with the seed-averaged mean and SE in x.* keys (ignored by compare.py).
const MC_Z = 4.0   # THE multiplier k (provisional, awaits Shinichi's approval): used for the band around a deterministic target AND for the R-vs-Julia |z| test
## Cross-engine test: z = (mean_R - mean_J) / sqrt(se_R^2 + se_J^2), |z| <= MC_Z for every seed-averaged quantity (x.<name>.mean.<idx> / x.<name>.se.<idx> pairs).
## R and Julia run as separate processes, so this driver waits (up to 420 s) for R's output file in OUTDIR, reads R's seed-averages and emits mc.zok.<name>.<idx>
## (1 when |z| <= MC_Z); R emits 1 under the same keys. The z values themselves go in x.z.* (ignored by compare.py).
function mc_cross!(o)
    rf = joinpath(OUTDIR, "$ROWID.R.tsv"); dn = joinpath(OUTDIR, "$ROWID.R.done"); t0 = time()
    while !isfile(dn) && time() - t0 < 420; sleep(2); end
    isfile(dn) && isfile(rf) || error("R output for $ROWID not available within 420 s (the cross-engine z test needs it)")
    R = Dict{String, Float64}()
    for l in eachline(rf); startswith(l, "#") && continue; kv = split(l, '\t'); length(kv) == 2 && (R[kv[1]] = parse(Float64, kv[2])); end
    any(startswith("x."), keys(R)) || error("R output for $ROWID has no seed-averaged x.* keys (R errored?)")
    for k in collect(keys(o))
        m = match(r"^x\.(.*)\.mean\.(.*)$", k); m === nothing && continue
        ks = "x.$(m[1]).se.$(m[2])"
        (haskey(R, k) && haskey(R, ks)) || error("R is missing $k or $ks")
        z = (R[k] - o[k]) / sqrt(R[ks]^2 + o[ks]^2)
        o["mc.zok.$(m[1]).$(m[2])"] = abs(z) <= MC_Z ? 1.0 : 0.0; o["x.z.$(m[1]).$(m[2])"] = z
    end
    o
end
mc_ok(v, target) = (m = mean(v); se = std(v) / sqrt(length(v)); (ok = abs(m - target) <= MC_Z * se ? 1.0 : 0.0, mean = m, se = se))
JROW["ext_predictive_check"] = function (DATADIR)    # 10 seeds x 200 replicates; replicate-mean centre (sim_mean) and spread (sim_sd) per trait
    f, Y = gbase_j(DATADIR); p, n = size(Y); a = betaof(f); Sg = sigma_y_site(f); th_sd = sqrt.(diag(Sg) ./ n); seeds = 1:10
    cen = zeros(length(seeds), p); spr = zeros(length(seeds), p); obs = zeros(p)
    for (k, s) in enumerate(seeds)
        r = predictive_check(f, Y; nsim = 200, rng = MersenneTwister(s)); im = findall(==("mean"), r.stat)
        cen[k, :] = r.sim_mean[im]; ids = findall(==("sd"), r.stat); obs = r.observed[im]; spr[k, :] = r.sim_sd[im]
    end
    o = Dict{String, Any}("obs" => obs, "th.cen" => a, "th.sd" => th_sd, ".rule" => "exact")
    for t in 1:p
        c1 = mc_ok(cen[:, t], a[t]); c2 = mc_ok(spr[:, t], th_sd[t])
        o["mc.ok.cen.$t"] = c1.ok; o["mc.ok.sd.$t"] = c2.ok
        o["x.cen.mean.$t"] = c1.mean; o["x.cen.se.$t"] = c1.se; o["x.sd.mean.$t"] = c2.mean; o["x.sd.se.$t"] = c2.se
    end
    mc_cross!(o)
end
JROW["ext_simulate_unit_trait"] = function (DATADIR)   # fully specified two-tier truth; 30 seeds; targets from the returned truth
    nu, m, p = 60, 3, 3; al = [0.5, -0.3, 0.2]; LB = reshape([0.8, 0.6, 0.4], p, 1); LW = reshape([0.5, -0.4, 0.3], p, 1)
    pB = [0.3, 0.2, 0.4]; pW = [0.25, 0.3, 0.2]; s2 = 0.5; seeds = 1:30; ests = []; tr = nothing
    for s in seeds
        r = simulate_unit_trait(MersenneTwister(s); n_units = nu, n_obs_per_unit = m, n_traits = p, alpha = al, Lambda_B = LB, Lambda_W = LW, psi_B = pB, psi_W = pW, sigma2_eps = s2)
        tr = r.truth; A = reshape(r.Y, p, m, nu); yb = dropdims(mean(A; dims = 2); dims = 2)
        Wm = zeros(p, p); for u in 1:nu, oo in 1:m; d = A[:, oo, u] .- yb[:, u]; Wm .+= d * d'; end; Wm ./= (nu * (m - 1))
        push!(ests, (alpha = vec(mean(yb; dims = 2)), SW = Wm, SB = cov(yb') .- Wm ./ m))
    end
    o = Dict{String, Any}("th.alpha" => tr.alpha, ".rule" => "exact")
    for t in 1:p
        c1 = mc_ok([e.alpha[t] for e in ests], tr.alpha[t]); o["mc.ok.alpha.$t"] = c1.ok; o["x.alpha.mean.$t"] = c1.mean; o["x.alpha.se.$t"] = c1.se
    end
    for i in 1:p, j in i:p, nm in ("B", "W")
        Tt = nm == "B" ? tr.Sigma_B : tr.Sigma_W; c1 = mc_ok([(nm == "B" ? e.SB : e.SW)[i, j] for e in ests], Tt[i, j])
        o["th.S$nm.$i.$j"] = Tt[i, j]; o["mc.ok.S$nm.$i.$j"] = c1.ok; o["x.S$nm.mean.$i.$j"] = c1.mean; o["x.S$nm.se.$i.$j"] = c1.se
    end
    mc_cross!(o)
end
JROW["ext_ordiplot"] = function (DATADIR)    # no random element: one deterministic evaluation of Z L' (rows 1..3)
    f, Y = gbase_j(DATADIR); od = ordiplot(f, Y); P = od.sites * od.species'; o = Dict{String, Any}(".rule" => "exact", "n.sites" => size(od.sites, 1))
    for u in 1:3, j in 1:5; o["ZL.$u.$j"] = P[u, j]; end
    o
end
JROW["ext_bootstrap_Sigma"] = function (DATADIR)    # 10 seeds x 40 replicates; off-diagonal Sigma entries; CI centre within the band around the estimate
    f, Y = gbase_j(DATADIR); seeds = 1:10; res = [bootstrap_Sigma(f; y = Y, n_boot = 40, seed = s) for s in seeds]; o = Dict{String, Any}(".rule" => "exact")
    for i in 1:4, j in (i + 1):5
        idx = findfirst(k -> res[1].i[k] == i && res[1].j[k] == j, eachindex(res[1].i)); est = res[1].estimate[idx]
        lo = [r.lower[idx] for r in res]; hi = [r.upper[idx] for r in res]; c1 = mc_ok((lo .+ hi) ./ 2, est)
        o["est.$i.$j"] = est; o["mc.ok.ctr.$i.$j"] = c1.ok; o["in.ci.$i.$j"] = (mean(lo) <= est <= mean(hi)) ? 1.0 : 0.0
        o["x.ctr.mean.$i.$j"] = c1.mean; o["x.ctr.se.$i.$j"] = c1.se; o["x.lo.mean.$i.$j"] = mean(lo); o["x.lo.se.$i.$j"] = std(lo) / sqrt(length(lo)); o["x.hi.mean.$i.$j"] = mean(hi); o["x.hi.se.$i.$j"] = std(hi) / sqrt(length(hi))
    end
    mc_cross!(o)
end
JROW["ext_confint_bootstrap"] = function (DATADIR)
    # R refuses a fixed-effect bootstrap (rows_r.R), so nothing is compared with R. Julia's own check stays as evidence in the x.* keys: 10 seeds x 100 replicates,
    # bootstrap bounds of the 5 intercepts vs the Wald bounds. real_bootstrap is 1 when the interval is a real bootstrap.
    f, Y = gbase_j(DATADIR); w = confint(f; y = Y); seeds = 1:10; bl = zeros(length(seeds), 5); bu = zeros(length(seeds), 5); real = true
    for (k, s) in enumerate(seeds)
        r = confint(f; y = Y, method = :bootstrap, n_boot = 100, seed = s); bl[k, :] = r.lower[1:5]; bu[k, :] = r.upper[1:5]
        real &= r.method == :bootstrap && all(r.n_converged .> 0)
    end
    real &= max(maximum(abs.(bl .- w.lower[1:5]')), maximum(abs.(bu .- w.upper[1:5]'))) > 1e-8
    o = Dict{String, Any}(".rule" => "exact", "real_bootstrap" => real ? 1.0 : 0.0)
    for t in 1:5
        c1 = mc_ok(bl[:, t], w.lower[t]); c2 = mc_ok(bu[:, t], w.upper[t])
        o["x.bootvswald.ok.lo.$t"] = c1.ok; o["x.bootvswald.ok.hi.$t"] = c2.ok; o["x.boot.lo.$t"] = c1.mean; o["x.boot.lo.se.$t"] = c1.se; o["x.boot.hi.$t"] = c2.mean; o["x.boot.hi.se.$t"] = c2.se
    end
    o
end

## ---- per-trait slopes, weights, offset, kernel dep/indep for phylo, repeatability ------------------------
JROW["cov_gaussian_pertrait_slope"] = function (DATADIR)
    W = rdata(DATADIR, "gauss_x"); Y = Ymat(W); p, n = size(Y)
    X = zeros(p, n, 2p); for j in 1:p, i in 1:n; X[j, i, j] = 1.0; X[j, i, p + j] = W["x1"][i]; end
    f = fit_gaussian_gllvm(Y; K = 1, X = X)
    o = Dict{String, Any}("ll" => f.logLik, "conv" => f.converged ? 1.0 : 0.0, ".rule" => "exact")
    for j in 1:p; o["b.t$j"] = f.pars.β[j]; o["g.t$j"] = f.pars.β[p + j]; end
    tab = standard_errors(f, Y; X = X)
    for (t, s) in zip(tab.term, tab.se)
        m = match(r"^beta\[(\d+)\]$", t); m === nothing && continue; k = parse(Int, m.captures[1])
        o[k <= p ? "se.b.t$k" : "se.g.t$(k - p)"] = s
    end
    o
end
JROW["cov_poisson_offset"] = function (DATADIR)
    W = rdata(DATADIR, "pois_x"); Y = Ymat(W); p, n = size(Y)
    O = [0.3 * W["x1"][i] for j in 1:p, i in 1:n]
    f = fit_gllvm(Y; family = Poisson(), K = 1, offset = O)
    o = std_out(f, Y; se = false); o[".rule"] = "Laplace"
    t = confint(f, Y; offset = O)   # Wald SEs with the same offset (6 Dec PM, parity-ext2-1206)
    for (tm, s) in zip(t.term, t.se); m = match(r"^beta\[(\d+)\]$", tm); m === nothing || (o["se.b.t$(m.captures[1])"] = s); end
    o
end
function kern_phy(DATADIR, fn)
    W = rdata(DATADIR, "phylo"); Y = Ymat(W); m = size(Y, 2)
    L = readlines(joinpath(DATADIR, "phylo_vcv.csv"))[2:end]; K = permutedims(reduce(hcat, [parse.(Float64, split(l, ',')) for l in L]))
    f = fn(Y, K + 1e-8I, collect(1:m)); o = gen_extract(f; level = :kernel); o[".rule"] = "exact"; o
end
JROW["str_phylo_dep"] = DATADIR -> kern_phy(DATADIR, (Y, K, g) -> fit_kernel_dep_gllvm(Y, K, g; name = :kernel))
JROW["str_phylo_indep"] = DATADIR -> kern_phy(DATADIR, (Y, K, g) -> fit_kernel_indep_gllvm(Y, K, g; name = :kernel))
JROW["str_repeatability_twolevel"] = function (DATADIR)
    W = rdata(DATADIR, "gauss_rep"); Y = Ymat(W); ind = Int.(W["unit"])
    f = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    r = repeatability(f); v = r isa NamedTuple ? first(values(r)) : r
    o = Dict{String, Any}("ll" => f.loglik, ".rule" => "exact"); for (i, x) in enumerate(vec(v)); o["rep.$i"] = x; end; o
end

JROW["ext_extract_repeatability"] = function (DATADIR)
    W = rdata(DATADIR, "gauss_rep"); Y = Ymat(W); ind = Int.(W["unit"])
    f = fit_twolevel_gaussian(Y, ind; K_B = 1, K_W = 1)
    o = Dict{String, Any}("ll" => f.loglik, ".rule" => "exact", "conv" => conv_j(f))
    for (i, x) in enumerate(vec(extract_repeatability(f))); o["rep.$i"] = x; end
    for (i, x) in enumerate(vec(extract_ICC_site(f))); o["icc.$i"] = x; end
    o
end

JROW["cov_gaussian_weights"] = function (DATADIR)
    W = rdata(DATADIR, "gauss"); Y = Ymat(W); p, n = size(Y)
    wts = [isodd(j + (i - 1) * p) ? 1.0 : 2.0 for j in 1:p, i in 1:n]
    f = fit_gllvm(Y; family = Normal(), K = 1, weights = wts)
    o = std_out(f, Y; se = false); o[".rule"] = "exact"; o
end
JROW["ext_extract_phylo_signal"] = function (DATADIR)
    W = rdata(DATADIR, "phylo"); Y = Ymat(W); sp = ["sp$(Int(u))" for u in W["unit"]]; nwk = strip(read(joinpath(DATADIR, "phylo.nwk"), String))
    f = fit_phylo_latent_gllvm(Y, sp; d = 1, tree = nwk, unique = true); extract_phylo_signal(f); Dict{String, Any}("beh.ok" => 1.0)
end

## numeric drivers (4 Dec, antigravity)
JROW["ext_coef_tidy"] = function (DATADIR)
    f, Y = gbase_j(DATADIR); cf = coef(f); td = tidy(f, Y)
    o = Dict{String, Any}(".rule" => "exact")
    for (j, v) in enumerate(cf); o["b.t$j"] = v; end
    for r in td
        m = match(r"^beta\[(\d+)\]$", r.term)
        m !== nothing && (o["se.b.t$(m.captures[1])"] = r.std_error)
    end
    o
end
JROW["ext_extract_Sigma_table"] = function (DATADIR)
    f, _ = gbase_j(DATADIR); tb = extract_Sigma_table(f)
    o = Dict{String, Any}(".rule" => "exact")
    for r in tb
        r.trait_i <= r.trait_j && (o["S.$(r.trait_i).$(r.trait_j)"] = r.value)
    end
    o
end
JROW["ext_extract_residual_cov_cor"] = function (DATADIR)
    f, _ = gbase_j(DATADIR)
    o = Dict{String, Any}(".rule" => "exact")
    smat!(o, extract_residual_cov(f), "S")
    smat!(o, extract_residual_cor(f), "R")
    smat!(o, getResidualCov(f), "gS"); smat!(o, getResidualCor(f), "gR")   # gllvm-style aliases (6 Dec PM)
    o
end
JROW["ext_extract_proportions"] = function (DATADIR)
    f, _ = gbase_j(DATADIR); pr = extract_proportions(f; level = :total)
    o = Dict{String, Any}(".rule" => "exact")
    for (j, v) in enumerate(pr); o["prop.shared.$j"] = v; end
    o
end
JROW["ext_extract_loadings"] = function (DATADIR)
    f, _ = gbase_j(DATADIR); L = extract_loadings(f)
    o = Dict{String, Any}(".rule" => "exact")
    smat!(o, L * L', "LL")
    o
end
JROW["ext_extract_latent_scores"] = function (DATADIR)
    f, Y = gbase_j(DATADIR)
    Z = extract_latent_scores(f, Y); L = extract_loadings(f; rotate = false)
    P = Z * L'; o = Dict{String, Any}("x.n_units" => Float64(size(Z, 1)), ".rule" => "exact")
    for u in 1:3, j in 1:5; o["ZL.$u.$j"] = P[u, j]; end
    o
end
JROW["ext_extract_rotated_loadings_table"] = function (DATADIR)
    f, Y = gbase_j(DATADIR); tb = extract_rotated_loadings_table(f, Y)
    o = Dict{String, Any}("axvar" => tb.axis_variance[1], "axshare" => tb.axis_share[1], ".rule" => "exact")
    for (j, v) in zip(tb.trait, tb.abs_loading); o["AL.$j"] = v; end
    o
end
JROW["ext_profile_targets_tmbprofile"] = function (DATADIR)
    f, Y = gbase_j(DATADIR); pt = profile_targets(f; y = Y)
    o = Dict{String, Any}("n.targets" => Float64(length(pt)),
                          "sigma_eps" => pt["sigma_eps"].estimate, ".rule" => "exact")
    for i in 1:5; o["b.t$i"] = pt["beta[$i]"].estimate; end
    o
end
JROW["ext_diagnostics"] = function (DATADIR)
    f, Y = gbase_j(DATADIR)
    d = gllvmTMB_diagnose(f; y = Y); c = check_gllvmTMB(f; y = Y); s = sanity_multi(f; y = Y)
    Dict{String, Any}("pass.conv" => s.converged ? 1.0 : 0.0,
                      "pd.hessian" => s.pd_hessian ? 1.0 : 0.0,
                      "rr_B_min_loading" => Float64(s.rr_B_min_loading),
                      "x.max_gradient" => Float64(s.max_gradient),
                      "x.max_se" => Float64(s.max_se),
                      "x.sdreport_ok" => s.sdreport_ok ? 1.0 : 0.0,
                      "x.diagnose_pass" => d.pass ? 1.0 : 0.0,
                      "x.check_pass" => c.pass ? 1.0 : 0.0,
                      ".rule" => "exact")
end
JROW["ext_select_lv"] = function (DATADIR)
    W = rdata(DATADIR, "gauss"); Y = Ymat(W)
    s = select_lv(Y; family = Normal(), Kmax = 2, criterion = :bic)
    i1 = findfirst(==(1), s.K); i2 = findfirst(==(2), s.K)
    Dict{String, Any}("ll.K1" => s.loglik[i1], "ll.K2" => s.loglik[i2],
                      "nsel" => Float64(s.best_k),
                      "x.nsel_bic_sites" => Float64(s.K[argmin(s.bic_sites)]),
                      "x.aic.K1" => s.aic[i1], "x.aic.K2" => s.aic[i2],
                      "x.bic.K1" => s.bic[i1], "x.bic.K2" => s.bic[i2],
                      ".rule" => "exact")
end
JROW["ext_extract_cutpoints"] = function (DATADIR)
    W = rdata(DATADIR, "ord_probit"); Y = ints(Ymat(W))
    f = fit_ordinal_gllvm_pertrait(Y; K = 1, link = ProbitLink())
    cp = extract_cutpoints(f)
    o = Dict{String, Any}(".rule" => "Laplace")
    for t in 1:size(cp.τ, 1), k in 2:(cp.C[t] - 1)
        o["cp.$t.$k"] = cp.τ[t, k]
    end
    o
end
JROW["ext_confint_inspect"] = function (DATADIR)
    f, Y = gbase_j(DATADIR); ci = confint_inspect(f, Y)
    o = Dict{String, Any}(".rule" => "exact")
    for (k, t) in enumerate(ci.term)
        m = match(r"^beta\[(\d+)\]$", t); m === nothing && continue
        j = m.captures[1]
        o["wl.b.t$j"] = ci.wald_lower[k]
        o["wu.b.t$j"] = ci.wald_upper[k]
        o["pl.b.t$j"] = ci.profile_lower[k]
        o["pu.b.t$j"] = ci.profile_upper[k]
        o["disagree.b.t$j"] = ci.disagree[k] ? 1.0 : 0.0
    end
    o
end

## numeric drivers (4 Dec, claude-lead2-1204)
JROW["ext_extract_phylo_signal"] = function (DATADIR)
    W = rdata(DATADIR, "phylo"); Y = Ymat(W); sp = ["sp$(Int(u))" for u in W["unit"]]; nwk = strip(read(joinpath(DATADIR, "phylo.nwk"), String))
    f = fit_phylo_latent_gllvm(Y, sp; d = 1, tree = nwk, unique = true); x = extract_phylo_signal(f)
    o = Dict{String, Any}(".rule" => "exact")
    for k in eachindex(x.H2); o["H2.$k"] = x.H2[k]; o["C2non.$k"] = x.C2_non[k]; o["Psi.$k"] = x.Psi[k]; o["Veta.$k"] = x.V_eta[k]; end
    o
end
function cross_mats_j(DATADIR)
    rm_(f) = (ls = readlines(joinpath(DATADIR, f))[2:end]; permutedims(reduce(hcat, [parse.(Float64, split(l, ',')) for l in ls])))
    (AH = rm_("cross_AH.csv"), AP = rm_("cross_AP.csv"), W = rm_("cross_W.csv"))
end
JROW["ext_make_cross_kernel"] = function (DATADIR)
    m = cross_mats_j(DATADIR); o = Dict{String, Any}(".rule" => "exact")
    smat!(o, make_cross_kernel(m.AH, m.AP, m.W; rho = 0.5), "K")
    smat!(o, make_cross_kernel(m.AH, m.AP, m.W; rho = -0.3), "Kn")
    o
end
JROW["ext_extract_lv_effects"] = function (DATADIR)
    W = rdata(DATADIR, "lvx"); Y = Ymat(W); Xlv = reshape(W["x1"], :, 1)
    f = fit_gaussian_gllvm(Y; K = 1, X_lv = Xlv)   # zero-mean Gaussian X_lv fit (data are centred); fit_gllvm would add trait intercepts, which confint_lv_effects refuses
    ci = confint_lv_effects(f, Y, Xlv); B = extract_lv_effects(f; type = :trait_effect)
    o = Dict{String, Any}("ll" => llof(f), ".rule" => "exact")
    for t in 1:size(B, 1); o["B_lv.$t"] = B[t, 1]; o["se.B_lv.$t"] = ci.se[t]; end
    o
end
conf_fit_j(DATADIR) = (W = rdata(DATADIR, "conf"); Y = Ymat(W); M = fill(NaN, 5, 1); M[5, 1] = 0.0; (fit_gaussian_gllvm(Y; K = 1, lambda_constraint = M), Y))
JROW["ext_loading_ci"] = function (DATADIR)
    f, Y = conf_fit_j(DATADIR); ci = loading_ci(f, Y; level = :unit, method = :wald)
    s = ci[1].estimate < 0 ? -1.0 : 1.0
    o = Dict{String, Any}("ll" => llof(f), ".rule" => "exact")
    for (k, r) in enumerate(ci)
        o["lc.est.$k"] = s * r.estimate; o["lc.se.$k"] = r.se
        o["lc.lo.$k"] = s > 0 ? r.lower : -r.upper; o["lc.hi.$k"] = s > 0 ? r.upper : -r.lower
    end
    o
end
JROW["ext_loading_profile"] = function (DATADIR)
    f, Y = conf_fit_j(DATADIR)
    pf = loading_profile(f; entries = reshape([2, 1], 1, 2), n_grid = 7, grid_extent = 3.0, y = Y)   # Julia grid_extent is the half-width in SEs; R's 6 is the total width
    est = pf.table[1].estimate; s = est < 0 ? -1.0 : 1.0
    ord = sortperm([s * r.profile_value for r in pf.table])
    o = Dict{String, Any}("est.2" => s * est, ".rule" => "exact")
    for (k, i) in enumerate(ord); o["pv.$k"] = s * pf.table[i].profile_value; o["dd.$k"] = pf.table[i].delta_deviance; end
    o
end
JROW["ext_compare_Sigma_table"] = function (DATADIR)
    f1, _ = gbase_j(DATADIR; id = "gauss"); f2, _ = gbase_j(DATADIR; id = "gauss_x")
    c = compare_fits_Sigma_table(f1, f2)
    Dict{String, Any}("frobenius" => c.frobenius_norm, "max_abs" => c.max_abs_diff, ".rule" => "exact")
end
JROW["ext_profile_cross_rho"] = function (DATADIR)
    m = cross_mats_j(DATADIR); W = rdata(DATADIR, "cross"); Y = Ymat(W); n = size(Y, 2)
    refit = (K, rho) -> fit_kernel_latent_gllvm(Y, Matrix(K) + 1e-8I, collect(1:n), 1; name = :g)
    pr = profile_cross_rho(m.AH, m.AP, m.W, refit; rho_grid = [-0.6, -0.3, 0.0, 0.3, 0.6])
    o = Dict{String, Any}("best_rho" => pr.best_rho, ".rule" => "exact")
    for k in eachindex(pr.table.rho); o["pll.$k"] = pr.table.logLik[k]; o["pdd.$k"] = pr.table.delta_deviance[k]; end
    ci = profile_cross_rho_ci(pr.table.rho, pr.table.delta_deviance); o["ci.est"] = ci.estimate; o["ci.lo"] = ci.lower; o["ci.hi"] = ci.upper
    o
end

## numeric drivers (4 Dec, gllvm-mij-1204 lane A)
JROW["ext_flag_unreliable_loadings"] = function (DATADIR)
    f, Y = conf_fit_j(DATADIR); r = flag_unreliable_loadings(f, Y; null_region = (-0.5, 0.5))
    s = r[1].estimate < 0 ? -1.0 : 1.0
    o = Dict{String, Any}("ll" => llof(f), ".rule" => "exact")
    for (k, x) in enumerate(r)
        o["fl.est.$k"] = s * x.estimate; o["fl.se.$k"] = x.se
        o["fl.lo.$k"] = s > 0 ? x.lower : -x.upper; o["fl.hi.$k"] = s > 0 ? x.upper : -x.lower
        o["fl.unrel.$k"] = ismissing(x.unreliable) ? -1.0 : (x.unreliable ? 1.0 : 0.0)   # -1 = NA (pinned entry)
    end
    o
end
JROW["ext_extract_Omega"] = function (DATADIR)   # single unit tier: Julia extract_Omega has no method for the phylo_latent fit type (PrecisionMultivariateFit)
    f, _ = gbase_j(DATADIR); o = Dict{String, Any}("ll" => llof(f), ".rule" => "exact", "conv" => conv_j(f)); smat!(o, extract_Omega(f), "Om"); o
end
## numeric drivers (4 Dec, gllvm-mij-1204 lane B): coevolution rows on the one-axis kernel_latent fit used by ext_profile_cross_rho (rho = 0.5)
function cross_fit_j(DATADIR)
    m = cross_mats_j(DATADIR); W = rdata(DATADIR, "cross"); Y = Ymat(W); n = size(Y, 2)
    K = make_cross_kernel(m.AH, m.AP, m.W; rho = 0.5)
    fit_kernel_latent_gllvm(Y, Matrix(K) + 1e-8I, collect(1:n), 1; name = :g)
end
JROW["ext_extract_Gamma"] = function (DATADIR)
    f = cross_fit_j(DATADIR); G = extract_Gamma(f; level = :g, row_traits = [1, 2], col_traits = [3, 4])
    o = Dict{String, Any}("ll" => llof(f), ".rule" => "exact", "conv" => conv_j(f))
    for i in 1:2, j in 1:2; o["G.$i.$j"] = G[i, j]; end   # Lambda Lambda' block: rotation- and sign-invariant
    o
end
JROW["ext_extract_coevolution_modules"] = function (DATADIR)
    f = cross_fit_j(DATADIR); M = extract_coevolution_modules(f; level = :g, row_traits = [1, 2], col_traits = [3, 4], n_modules = 1)
    s = M.row_axes.loading[1] < 0 ? -1.0 : 1.0   # the (U, V) axis pair is sign-ambiguous: orient so the first row loading is positive
    o = Dict{String, Any}("sv.1" => M.modules.singular_value[1], "share.1" => M.modules.squared_share[1], ".rule" => "exact", "conv" => conv_j(f))
    for k in 1:2; o["row.$k"] = s * M.row_axes.loading[k]; o["col.$k"] = s * M.col_axes.loading[k]; end
    for i in 1:2, j in 1:2; o["R.$i.$j"] = s * 0 + M.R[i, j]; end
    o
end
## numeric drivers (4 Dec, lane C)
JROW["ext_predict_missing_imputed"] = function (DATADIR)
    W = rdata(DATADIR, "mi"); Y = Ymat(W); x = W["x"]   # NaN = missing x
    r = fit_gaussian_mi_fiml(Y, x; K = 1)
    im = imputed(r, x)
    o = Dict{String, Any}("ll" => r.logLik, "bx" => r.b_x, "mux" => r.μ_x, "sdx" => r.σ_x, "sigeps" => r.σ_eps, ".rule" => "exact", "conv" => conv_j(r))
    for (j, v) in enumerate(r.a); o["b.t$j"] = v; end
    for (k, v) in enumerate(im.estimate); o["xhat.$k"] = v; end
    o
end
JROW["ext_temporal"] = function (DATADIR)
    W = rdata(DATADIR, "temporal"); n = length(W["series"]); tn = ["t1", "t2", "t3"]
    tbl = (series = repeat(string.(Int.(W["series"])), 3), occasion = repeat(W["occasion"], 3), trait = repeat(tn, inner = n),
           value = vcat(W["y1"], W["y2"], W["y3"]))
    o = Dict{String, Any}(".rule" => "exact", "conv" => 1.0)
    for (m, term) in (("indep", temporal_indep(:(0 + trait | series), :occasion)),
                      ("latent", temporal_latent(:(0 + trait | series), :occasion; d = 1, unique = true)))
        pre = m[1:3]
        f = fit_temporal_gllvm(tbl; formula = @formula(value ~ 0 + trait), temporal = term)
        ex = extract_temporal(f)
        o["$pre.ll"] = f.loglik
        for (i, v) in enumerate(f.beta); o["$pre.b.t$i"] = v; end
        o["$pre.phi"] = ex.time.value
        S = m == "indep" ? Matrix(Diagonal(ex.variance.value)) : ex.loadings * ex.loadings' + Diagonal(ex.variance.value)
        for i in 1:3, j in i:3; o["$pre.S.$i.$j"] = S[i, j]; end
        o["$pre.sigeps"] = f.sigma_eps
        o["conv"] = min(o["conv"], conv_j(f))
        m == "latent" && (o["ll"] = f.loglik)
    end
    o
end
JROW["ext_isdm"] = function (DATADIR)
    W = rdata(DATADIR, "isdm"); tn = ["sp1", "sp2", "sp3", "sp4"]; sn = ["gbif", "lit", "survey"]
    dat = (cell_id = ["c$(Int(c))" for c in W["cell"]], trait = tn[Int.(W["trait"])], isdm_source = sn[Int.(W["src"])],
           srclit = Float64.(W["src"] .== 2), srcsurvey = Float64.(W["src"] .== 3),
           env = W["env"], log_support = log.(W["support"]), value = W["value"])
    fam = isdm_sources(gbif = Poisson(), lit = Poisson(), survey = (Binomial(), CLogLogLink()))
    f = fit_isdm_gllvm(:(value ~ 0 + trait + trait & env + trait & srclit + trait & srcsurvey + offset(log_support) + latent(0 + trait | cell_id, d = 1, unique = false)),
                       dat; family = fam, trait = :trait, unit = :cell_id)
    o = Dict{String, Any}("ll" => f.loglik, "conv" => f.converged ? 1.0 : 0.0, "nfix" => Float64(length(f.b_fix)), ".rule" => "Laplace")
    for (n, v) in zip(f.b_names, f.b_fix); o["b." * replace(n, r"[^A-Za-z0-9]+" => "_")] = v; end
    S = f.Λ * f.Λ'
    for i in 1:4, j in i:4; o["S.$i.$j"] = S[i, j]; end
    o
end
## numeric driver (5 Dec, gllvm-red-1205d): native counterpart of R gllvm_julia_fit(Y, family = "poisson", num.lv = 1) (the R-to-Julia bridge)
JROW["ext_gllvm_julia_bridge"] = function (DATADIR)
    Y = Ymat(rdata(DATADIR, "pois"))
    f = fit_gllvm(Y; family = Poisson(), K = 1)
    o = std_out(f, Y; se = false); o[".rule"] = "Laplace"; o
end

## numeric drivers (6 Dec, gllvm-day-1206): Julia-only fitters whose R twin already exists in gllvmTMB c6a2bce (see rows_r.R).
Skeys!(o, S; pre = "S") = (for i in 1:size(S, 1), j in i:size(S, 2); o["$pre.$i.$j"] = S[i, j]; end; o)
JROW["jonly_va"] = function (DATADIR)
    Y = round.(Int, Ymat(rdata(DATADIR, "pois")))
    f = fit_poisson_gllvm_va(Y; K = 1)
    o = Dict{String, Any}("ll" => f.loglik, "conv" => f.converged ? 1.0 : 0.0, ".rule" => "VA-ELBO")
    Skeys!(o, f.Λ * f.Λ')
end
JROW["jonly_fourthcorner"] = function (DATADIR)
    W = rdata(DATADIR, "pois_x"); Y = round.(Int, Ymat(W))
    Xenv = hcat(W["x1"], W["x2"]); TR = reshape([-1.0, -0.5, 0.0, 0.5, 1.0], 5, 1)
    g = fit_fourthcorner_gllvm(Y; family = Poisson(), Xenv = Xenv, TR = TR, K = 1)
    C = vec(g.C)
    o = Dict{String, Any}("ll" => g.loglik, "g.x1_tr1" => C[1], "g.x2_tr1" => C[2], "conv" => g.converged ? 1.0 : 0.0, ".rule" => "Laplace")
    for (j, v) in enumerate(vec(g.β)); o["b.t$j"] = v; end
    Skeys!(o, g.Λ * g.Λ')
end
JROW["jonly_rrr_constrained"] = function (DATADIR)
    W = rdata(DATADIR, "pois_x"); Y = round.(Int, Ymat(W)); X = reshape(W["x1"], :, 1)
    c = fit_constrained_gllvm(Y; family = Poisson(), X = X, K = 1)
    o = Dict{String, Any}("ll" => c.loglik, ".rule" => "Laplace")
    for (j, v) in enumerate(vec(c.Λ * c.B')); o["g.lvx1.t$j"] = v; end
    Skeys!(o, c.Λ * c.Λ')
    r = fit_rrr_gllvm(Y; family = Poisson(), X = X, K = 1)
    o["m.rrr_ll"] = r.loglik
    for (j, v) in enumerate(vec(r.β)); o["m.rrr_b.t$j"] = v; end
    for (j, v) in enumerate(vec(r.Λ * r.B')); o["m.rrr_slope.t$j"] = v; end
    o["conv"] = (c.converged && r.converged) ? 1.0 : 0.0
    o
end
JROW["jonly_em_fa_ppca"] = function (DATADIR)
    Y = Ymat(rdata(DATADIR, "gauss")); Yc = Y .- sum(Y; dims = 2) ./ size(Y, 2); p, n = size(Yc)
    mvn_ll(S) = (C = cholesky(Symmetric(S)); -0.5 * (n * p * log(2π) + n * logdet(C) + sum(abs2, C.L \ Yc)))
    Λ, ψ, _, _, conv = em_fa(Yc, 1; tol = 1e-10, max_iter = 20000)
    o = Dict{String, Any}("ll" => mvn_ll(Λ * Λ' + Diagonal(ψ)), ".rule" => "exact", "conv" => conv ? 1.0 : 0.0)
    Skeys!(o, Λ * Λ'); for (j, v) in enumerate(ψ); o["d.psi.$j"] = v; end
    Λp, σ = ppca_init(Yc, 1)
    o["m.ppca_ll"] = mvn_ll(Λp * Λp' + σ^2 * I); Skeys!(o, Λp * Λp'; pre = "m.ppca_S"); o["d.ppca_sigma"] = σ
    o
end

## numeric drivers (6 Dec, gllvm-day-1206, second set): pervar Gaussian and unpenalised 9-node AGHQ.
JROW["jonly_pervar_gaussian"] = function (DATADIR)
    W = rdata(DATADIR, "gauss"); Y = Ymat(W)
    f = fit_gaussian_pervar_gllvm(Y; K = 1)
    o = std_out(f, Y; se = false)     # se=false: standard_errors(f, Y) is GllvmFit-only (R side SEs are not matched here)
    merge!(o, vecd("phi2", f.φ²))
    o[".rule"] = "exact"
    o
end
JROW["jonly_aghq"] = fitrow("pois"; fam = Poisson(), K = 1, rule = "AGHQ9", kw = (; aghq = 9))

# ---- miss rows with a Julia twin on a draft GLLVModels.jl PR (gllvm-build-1206, 6 Dec) ----
# Defined only when the Julia function exists: on main jl_driver raises NO_JULIA_ROW_DEFINED -> MISSING_IN_JULIA.
# miss_fixed_effect_priors and miss_screen: written for #1677 and #1678, which were closed; adapted 25 Dec to the functions that are on main.
if isdefined(GLLVModels, :fixed_effect_priors)
    JROW["miss_fixed_effect_priors"] = function (DATADIR)
        W = rdata(DATADIR, "bin_x"); Y = Ymat(W); p, n = size(Y); tn = ["t$j" for j in 1:p]
        X = zeros(p, n, 1); for j in 1:p, i in 1:n; X[j, i, 1] = W["x1"][i]; end
        pri = fixed_effect_priors("logit"; intercepts = tn .* "::(Intercept)", slopes = ["x1"],
            standardized = true, intercept_scale = 2, slope_scale = 0.5, additional_variance = 0.7)
        tab = (prior = ["normal($m, $sd)" for (m, sd) in zip(pri.mean, pri.sd)], class = fill("fixef", length(pri.sd)), coef = pri.coefficient,
            dpar = fill("mu", length(pri.sd)), scale = fill("link", length(pri.sd)))
        f = fit_gllvm_cov(Y; family = Binomial(), X = X, K = 1, priors = tab,
            coefficient_names = ["x1"], response_names = tn)
        md = f.prior_metadata
        o = Dict{String, Any}("ll" => md.penalized_loglik)    # penalised (MAP) log-likelihood
        for j in 1:p; o["b.t$j"] = f.β[j]; end
        o["g.x1"] = only(f.γ)
        o["d.prior_nll"] = md.fixed_effect_penalty; o["d.sd_intercept"] = pri.sd[1]; o["d.sd_slope"] = pri.sd[end]
        o["conv"] = f.converged ? 1.0 : 0.0
        o[".rule"] = "Laplace"; o
    end
end
if isdefined(GLLVModels, :screen_gllvmtmb)
    JROW["miss_screen"] = function (DATADIR)
        W = rdata(DATADIR, "bin_logit"); Y0 = Ymat(W); n = size(Y0, 2)       # p x n, 0/1
        Y = Matrix{Union{Missing,Float64}}(vcat(Y0, Y0[1:1, :], 1 .- Y0[2:2, :], reshape(Float64.((1:n) .<= 3), 1, :)))
        p = size(Y, 1)                                                       # y7 = y1, y8 = 1 - y2, y9 rare
        for j in 1:p, i in 1:n
            (i * 7 + j * 13) % 23 == 0 && (Y[j, i] = missing)
        end
        nm = ["y$j" for j in 1:p]
        s = screen_gllvmtmb(Y; family = Binomial(), trait_names = nm, latent_rank = 1)
        tr = screen_table(s, :traits); pr = screen_table(s, :pairs)
        sev = Dict("none" => 0, "imbalance" => 1, "extreme_imbalance" => 2, "moderate" => 3, "strong" => 4, "constant" => 5,
                   "invalid" => 6, "association" => 7, "strong_association" => 8, "duplicate" => 9, "complement" => 10, "no_overlap" => 11)
        o = Dict{String,Any}()
        put(k, v) = (!ismissing(v) && isfinite(v)) && (o[k] = Float64(v))
        for j in 1:p
            r = findfirst(==(nm[j]), tr.trait)
            put("q.prev.t$j", tr.prevalence[r]); put("q.nsucc.t$j", tr.n_success[r])
            put("q.minority.t$j", tr.minority_count[r]); put("q.nobs.t$j", tr.n_obs[r])
            put("q.sev.t$j", sev[tr.severity[r]])
        end
        for r in eachindex(pr.trait_i)
            i = parse(Int, pr.trait_i[r][2:end]); j = parse(Int, pr.trait_j[r][2:end]); k = "$i.$j"
            put("q.phi.$k", pr.phi[r]); put("q.disc.$k", pr.discordant_n[r])
            put("q.ham.$k", pr.hamming_rate[r]); put("q.npair.$k", pr.n_pair[r])
            put("q.psev.$k", sev[pr.severity[r]])
        end
        o[".rule"] = "exact"
        o
    end
end
# miss_plot_Sigma: draft #1680 (plot data, no plotting dependency; ordiplot precedent)
if isdefined(GLLVModels, :plot_Sigma_heatmap)
    # miss_plot_Sigma (Julia side); same keys as the R row.
    JROW["miss_plot_Sigma"] = function (DATADIR)
        W = rdata(DATADIR, "gauss_k2"); Y = Ymat(W)
        f = fit_gllvm(Y; family = Normal(), K = 2)
        tn = ["t$k" for k in 1:size(Y, 1)]
        trn(s) = parse(Int, s[2:end])
        tab = plot_Sigma_table(f; trait_names = tn).data
        hm = plot_Sigma_heatmap(f; trait_names = tn).data
        cr = plot_correlations(f; tier = :unit, trait_names = tn).data
        o = Dict{String, Any}()
        for (k, r) in enumerate(tab)
            o["q.tab.$k"] = r.estimate
            o["q.tabpair.$k"] = 10 * trn(r.trait_i) + trn(r.trait_j)
        end
        for r in hm
            o["q.hm.$(trn(r.trait_i)).$(trn(r.trait_j))"] = r.estimate
        end
        for (k, r) in enumerate(cr)
            o["q.cor.$k"] = r.correlation
        end
        o[".rule"] = "plot data"
        o
    end
end
# miss_categorical: draft #1681
if isdefined(GLLVModels, :fit_mi_discrete_gllvm)
    # miss_categorical: same data as the R driver (gauss_x; hab = cut(x1, (-0.5, 0.5)) -> a/b/c; missing at unit % 10 == 5).
    function mi_discrete_row(DATADIR, predictor)
        W = rdata(DATADIR, "gauss_x"); Y = Ymat(W); p, n = size(Y)
        x1 = W["x1"]; x2 = W["x2"]; units = Int.(W["unit"])
        lab(v) = v < -0.5 ? "a" : v < 0.5 ? "b" : "c"
        x = Union{Missing,String}[u % 10 == 5 ? missing : lab(v) for (u, v) in zip(units, x1)]
        Z = reshape(x2, :, 1)
        Xx = predictor === :categorical ? hcat(ones(n), x2) : reshape(x2, :, 1)
        f = fit_mi_discrete_gllvm(Y, x, Z, Xx; predictor = predictor, levels = ["a", "b", "c"])
        o = Dict{String, Any}("ll" => f.loglik)
        for j in 1:p; o["b.t$j"] = f.intercepts[j]; o["g.t$j"] = f.slopes[j, 1]; end
        o["g.habb"] = f.gamma[1]; o["g.habc"] = f.gamma[2]; o["d.sigma_eps"] = f.sigma
        if predictor === :categorical
            for (k, l) in enumerate(["b", "c"]), j in 1:2; o["d.beta_x.$l.$j"] = f.beta_x[j, k]; end
        else
            o["d.cutpoint.1"] = f.cutpoints[1]; o["d.cutpoint.2"] = f.cutpoints[2]; o["d.beta_x.1"] = f.beta_x[1]
        end
        o["conv"] = f.converged ? 1.0 : 0.0; o[".rule"] = "exact"; o
    end
    function mi_ord_rename(k)
        k == "ll" && return "m.ord_ll"
        occursin(r"^[bgd]\.", k) && return replace(k, r"^([bgd])\." => s"\1.ord_")
        return nothing
    end
    JROW["miss_categorical"] = function (DATADIR)
        o = mi_discrete_row(DATADIR, :categorical); q = mi_discrete_row(DATADIR, :cumulative_logit)
        for (k, v) in q; nk = mi_ord_rename(k); nk === nothing || (o[nk] = v); end
        o["conv"] = min(o["conv"], q["conv"]); o
    end
end

## ---- prior-table MAP routes on main (6 Dec, parity-ext-1206): fit_gllvm(Y; priors = table) ------------------
JROW["ext_prior_table_probit"] = function (DATADIR)
    W = rdata(DATADIR, "bin_probit"); Y = Ymat(W); p = size(Y, 1); tn = ["t$j" for j in 1:p]
    pt = (prior = ["normal(0, 2)", "student_t(0, 1.5, 4)"], class = ["fixef", "fixef"],
          coef = ["t1::(Intercept)", "t3::(Intercept)"], dpar = ["mu", "mu"], scale = ["link", "link"])
    f = fit_gllvm(Y; family = Binomial(), K = 1, link = ProbitLink(), priors = pt, response_names = tn)
    o = Dict{String, Any}("ll" => f.convergence.objective)   # objective = penalised (MAP) log-likelihood
    for j in 1:p; o["b.t$j"] = f.β[j]; end
    S = f.Λ * f.Λ'; for i in 1:p, j in i:p; o["S.$i.$j"] = S[i, j]; end
    o["d.prior_nll"] = -f.convergence.log_prior
    o["conv"] = f.converged ? 1.0 : 0.0
    o[".rule"] = "Laplace"; o
end
JROW["ext_prior_table_gaussian"] = function (DATADIR)
    W = rdata(DATADIR, "gauss"); Y = Ymat(W); p = size(Y, 1); tn = ["t$j" for j in 1:p]
    pt = (prior = ["normal(0, 2)", "gamma(0.8, 2)"], class = ["fixef", "residual_sd"],
          coef = ["t1::(Intercept)", "(Intercept)"], dpar = ["mu", "sigma"], scale = ["link", "natural_sd"])
    f = fit_gllvm(Y; family = Normal(), K = 0, priors = pt, response_names = tn)
    o = Dict{String, Any}("ll" => f.convergence.objective)   # objective = penalised (MAP) log-likelihood
    for (j, v) in enumerate(betaof(f)); o["b.t$j"] = v; end
    o["d.sigma_eps"] = f.pars.σ_eps
    o["d.prior_nll"] = -f.convergence.log_prior
    o["conv"] = f.converged ? 1.0 : 0.0
    o[".rule"] = "exact"; o
end

## ---- parity-ext2-1206 (6 Dec PM): boundary LRT, compare_loadings, rotate_loadings, temporal methods ------------
JROW["ext_boundary_lrt"] = function (DATADIR)
    o = Dict{String, Any}()
    for q in 1:3, s in (0.5, 2.0, 5.0, 11.0); o["p.q$q.$(s == round(s) ? Int(s) : s)"] = chibar2_pvalue(s, q); end
    f1, _ = base_j(DATADIR; K = 1); f2, _ = base_j(DATADIR; K = 2)
    v = variance_lrt(loglikelihood(f2), loglikelihood(f1); n_boundary = 2)
    o["lrt"] = v.LRT; o["lrt.p"] = v.pvalue; o[".rule"] = "Laplace"; o
end
JROW["ext_compare_loadings"] = function (DATADIR)
    A = reshape([0.9, 0.7, 0.2, -0.3, 0.5, 0.1, 0.4, 0.8, 0.6, -0.2], 5, 2)
    th = 0.6; Rt = [cos(th) -sin(th); sin(th) cos(th)]
    B = A * Rt + reshape([0.05, -0.02, 0.03, 0, 0.01, -0.04, 0.02, 0, 0.03, -0.01], 5, 2)
    cl = compare_loadings(A, B); o = Dict{String, Any}("fro" => cl.frobenius)
    for k in 1:2; o["cor.$k"] = cl.cor_per_factor[k]; end
    for i in 1:2, j in 1:2; o["R.$i.$j"] = cl.R[i, j]; end
    for i in 1:5, k in 1:2; o["Ar.$i.$k"] = cl.Lambda_a_rot[i, k]; end
    o[".rule"] = "exact"; o
end
JROW["ext_rotate_loadings"] = function (DATADIR)
    W = rdata(DATADIR, "gauss_k2"); Y = Ymat(W)
    f = fit_gllvm(Y; family = Normal(), K = 2)
    o = Dict{String, Any}("ll" => llof(f))
    for m in (:varimax, :promax)
        L = rotate_loadings(f, Y; method = m).Lambda
        for i in 1:size(L, 1), k in 1:2; o["$(string(m)[1:3]).L.$i.$k"] = L[i, k]; end
    end
    o[".rule"] = "exact"; o
end
JROW["ext_temporal_methods"] = function (DATADIR)
    W = rdata(DATADIR, "temporal"); n = length(W["series"]); tn = ["t1", "t2", "t3"]
    tbl = (series = repeat(string.(Int.(W["series"])), 3), occasion = repeat(W["occasion"], 3), trait = repeat(tn, inner = n),
           value = vcat(W["y1"], W["y2"], W["y3"]))
    ft(term) = fit_temporal_gllvm(tbl; formula = @formula(value ~ 0 + trait), temporal = term)
    fi = ft(temporal_indep(:(0 + trait | series), :occasion))
    fl = ft(temporal_latent(:(0 + trait | series), :occasion; d = 1, unique = true))
    fd = ft(temporal_dep(:(0 + trait | series), :occasion))
    o = Dict{String, Any}("ll" => fd.loglik, ".rule" => "exact")
    ex = extract_temporal(fd); o["dep.phi"] = ex.time.value; S = ex.loadings * ex.loadings'
    for i in 1:3, j in i:3; o["dep.S.$i.$j"] = S[i, j]; end
    nd = (trait = repeat(tn, 4), occasion = repeat([13.0, 13, 13, 14, 14, 14], 2), series = repeat(["1", "2"], inner = 6))
    fc = forecast_temporal(fi, nd; se_fit = true)
    for k in eachindex(fc.est); o["fc.est.$k"] = fc.est[k]; o["fc.se.$k"] = fc.se_fit[k]; end
    pt = profile_temporal(fi); o["pr.est"] = pt.estimate; o["pr.lo"] = pt.lower; o["pr.hi"] = pt.upper
    ct = compare_temporal(indep = fi, latent = fl)
    for k in 1:2; o["cmp.ll.$k"] = ct.logLik[k]; o["cmp.df.$k"] = ct.df[k]; o["cmp.aic.$k"] = ct.AIC[k]; end
    eo = extract_ordination(fl); for i in 1:3; o["ord.L.$i"] = eo.loadings[i, 1]; end; for i in 1:10; o["ord.z.$i"] = eo.scores[i, 1]; end
    o
end

JROW["ext_tmbprofile_wrapper"] = function (DATADIR)
    f, Y = gbase_j(DATADIR); o = Dict{String, Any}("ll" => llof(f), ".rule" => "exact")
    for k in 1:2
        tp = tmbprofile_wrapper(f, "beta[$k]"; y = Y); o["b$k.est"] = tp.estimate; o["b$k.lo"] = tp.lower; o["b$k.hi"] = tp.upper
    end
    ts = tmbprofile_wrapper(f, "sigma_eps"; y = Y); o["sig.lo"] = ts.lower; o["sig.hi"] = ts.upper
    o
end

## ---- second fixtures (night-gllvm-1206n, 6 Dec): see rows_r.R. Same Julia call as the base row on a second dataset; the
## missing-cell rows pass mask = observed cells (masked cells filled with a valid placeholder that the likelihood never reads)
## and take SEs from confint(...; mask).
JROW["fam_poisson_log_s2"] = fitrow("pois_s2"; fam = Poisson(), K = 1)
JROW["fam_binomial_logit_s2"] = fitrow("bin_logit_s2"; fam = Binomial(), K = 1, kw = (; link = LogitLink()))
JROW["fam_nbinom2_s2"] = fitrow("nb2_s2"; fam = NegativeBinomial(), K = 1, kw = (; disp_group = :species), disp = f -> vecd("phi", f.r_group))
JROW["fam_gamma_log_s2"] = fitrow("gamma_s2"; fam = Gamma(), K = 1, kw = (; disp_group = :species), disp = f -> vecd("phi", f.α))
JROW["fam_beta_logit_s2"] = fitrow("beta_s2"; fam = GLLVModels.Beta(), K = 1, disp = f -> vecd("phi", f.φ))
JROW["fam_gaussian_k2_s2"] = fitrow("gauss_k2_s2"; fam = Normal(), K = 2, rule = "exact", disp = f -> Dict{String, Any}("d.sigma_eps" => f.pars.σ_eps))
JROW["fam_ordinal_probit_s2"] = function (DATADIR)
    W = rdata(DATADIR, "ord_probit_s2"); Y = ints(Ymat(W))
    f = fit_ordinal_gllvm_pertrait(Y; K = 1, link = ProbitLink())
    o = std_out(f, Y; se = true); o["#txt.tau"] = string(f.τ); merge!(o, vecd("cut", vec(permutedims(f.τ[:, 2:end])))); o[".rule"] = "Laplace"; o
end
function narow(id; fam, fill = 0.0, kw = (;), disp = nothing, int = false)
    function (DATADIR)
        W = rdata(DATADIR, id); Y = Ymat(W); mask = .!isnan.(Y); Y0 = ifelse.(mask, Y, fill)
        Yf = int ? Int.(Y0) : Y0
        f = fit_gllvm(Yf; family = fam, K = 1, mask = mask, kw...)
        o = std_out(f, Yf; se = false)
        try
            tab = confint(f, Yf; mask = mask)
            for (t, s) in zip(tab.term, tab.se)
                m = match(r"^beta\[(\d+)\]$", t); m !== nothing && (o["se.b.t$(m.captures[1])"] = s)
                o["#se_raw.$t"] = s
            end
        catch e
            o[".note"] = "SE_FAILED: " * first(sprint(showerror, e), 150)
        end
        disp === nothing || merge!(o, disp(f))
        o["#txt.n_masked"] = string(count(!, mask)); o[".rule"] = "Laplace"; o
    end
end
JROW["fam_poisson_missing_cells"] = narow("pois_na"; fam = Poisson(), int = true)
JROW["fam_binomial_missing_cells"] = narow("bin_na"; fam = Binomial(), int = true, kw = (; link = LogitLink()))
JROW["fam_nbinom2_missing_cells"] = narow("nb2_na"; fam = NegativeBinomial(), int = true, kw = (; disp_group = :species), disp = f -> vecd("phi", f.r_group))
JROW["fam_gamma_missing_cells"] = narow("gamma_na"; fam = Gamma(), fill = 1.0, kw = (; disp_group = :species), disp = f -> vecd("phi", f.α))

## ---- second fixtures, batch B (night-gllvm-1206n, 6 Dec): see rows_r.R.
JROW["fam_nbinom1_s2"] = fitrow("nb1_s2"; fam = NB1(), K = 1, disp = f -> vecd("phi", f.φ))
JROW["fam_tweedie_s2"] = function (DATADIR)
    W = rdata(DATADIR, "tweedie_s2"); Y = Ymat(W)
    f = fit_tweedie_gllvm_grouped(Y; K = 1, power = 1.5)   # power pinned as in fam_tweedie
    o = std_out(f, Y; se = true); merge!(o, vecd("phi", f.φ)); o[".rule"] = "Laplace"; o
end
JROW["fam_lognormal_s2"] = fitrow("lognormal_s2"; fam = GLLVModels.Lognormal(), K = 1, disp = f -> Dict{String, Any}("d.sigma" => f.σ))
JROW["fam_truncated_poisson_s2"] = fitrow("trpois_s2"; fam = TruncatedPoisson(), K = 1)
JROW["fam_betabinomial_s2"] = fitrow("betabin_s2"; fam = BetaBinom(), K = 1, N = (W, Y) -> fill(10, size(Y)...), disp = f -> vecd("phi", f.φ))
JROW["fam_zi_poisson_s2"] = function (DATADIR)
    W = rdata(DATADIR, "zip_s2"); Y = Ymat(W); f = fit_zip_gllvm(Y; K = 1)
    o = std_out(f, Y; se = true); merge!(o, vecd("zi", 1 ./(1 .+ exp.(-f.βz)))); o[".rule"] = "Laplace"
    for (k, v) in collect(o); m = match(r"^#se_raw\.betac\[(\d+)\]$", k); m === nothing || (o["se.b.t$(m.captures[1])"] = v); end
    o
end
JROW["fam_student_fixed_df_s2"] = fitrow("student_s2"; fam = StudentTFamily(4.0), K = 1, kw = (; disp_group = :species), disp = f -> vecd("sigma", f.σ))
JROW["fam_binomial_probit_s2"] = fitrow("bin_probit_s2"; fam = Binomial(), K = 1, kw = (; link = ProbitLink()))
JROW["fam_binomial_cloglog_s2"] = fitrow("bin_cloglog_s2"; fam = Binomial(), K = 1, kw = (; link = CLogLogLink()))
JROW["fam_ordinal_logit_s2"] = function (DATADIR)
    W = rdata(DATADIR, "ord_logit_s2"); Y = ints(Ymat(W))
    f = fit_ordinal_gllvm_pertrait(Y; K = 1, link = LogitLink())
    o = std_out(f, Y; se = true); o["#txt.tau"] = string(f.τ); merge!(o, vecd("cut", vec(permutedims(f.τ[:, 2:end])))); o[".rule"] = "Laplace"; o
end
JROW["fam_poisson_log_k2_s2"] = fitrow("pois_k2_s2"; fam = Poisson(), K = 2)
JROW["fam_binomial_varying_trials"] = fitrow("bin_ntv"; fam = Binomial(), K = 1,
    N = (W, Y) -> Int.(round.(permutedims(repeat(W["N"], 1, size(Y, 1))))))   # per-unit N (traits x units)
function offrow_j(id; fam, kw = (;), disp = nothing)
    function (DATADIR)
        W = rdata(DATADIR, id); Y = Ymat(W); p, n = size(Y); Yi = Int.(Y)
        O = [0.3 * W["x1"][i] for j in 1:p, i in 1:n]
        f = fit_gllvm(Yi; family = fam, K = 1, offset = O, kw...)
        o = std_out(f, Yi; se = false); o[".rule"] = "Laplace"
        try
            t = confint(f, Yi; offset = O)
            for (tm, s) in zip(t.term, t.se); m = match(r"^beta\[(\d+)\]$", tm); m === nothing || (o["se.b.t$(m.captures[1])"] = s); end
        catch e; o[".note"] = "SE_FAILED: " * first(sprint(showerror, e), 150); end
        disp === nothing || merge!(o, disp(f)); o
    end
end
JROW["cov_nbinom2_offset"] = offrow_j("nb2_x"; fam = NegativeBinomial(), kw = (; disp_group = :species), disp = f -> vecd("phi", f.r_group))
JROW["cov_binomial_offset"] = offrow_j("bin_cloglog"; fam = Binomial(), kw = (; link = CLogLogLink()))

## ---- second fixtures, batch C (night-gllvm-1206n, 6 Dec): see rows_r.R.
JROW["cov_poisson_x_s2"] = xrow("pois_x_s2"; fam = Poisson())
JROW["cov_binomial_x_s2"] = xrow("bin_x_s2"; fam = Binomial())
JROW["cov_nbinom2_x_s2"] = xrow("nb2_x_s2"; fam = NegativeBinomial(), fn = (Y, X) -> fit_nb_gllvm_grouped_cov(Y; X = X, K = 1), disp = f -> vecd("phi", f.r_group))
JROW["cov_ordinal_x_s2"] = xrow("ord_x_s2"; fam = nothing, fn = (Y, X) -> fit_ordinal_gllvm_pertrait_cov(ints(Y); X = X, K = 1, link = ProbitLink()))
JROW["cov_gaussian_x_s2"] = function (DATADIR)   # as cov_gaussian_x on gauss_x_s2
    W = rdata(DATADIR, "gauss_x_s2"); Y = Ymat(W); p, n = size(Y)
    X = zeros(p, n, p + 1); for j in 1:p, i in 1:n; X[j, i, j] = 1.0; X[j, i, p + 1] = W["x1"][i]; end
    f = fit_gaussian_gllvm(Y; K = 1, X = X)
    o = Dict{String,Any}("ll" => f.logLik, "d.sigma_eps" => f.pars.σ_eps, "conv" => f.converged ? 1.0 : 0.0)
    for j in 1:p; o["b.t$j"] = f.pars.β[j]; end
    o["g.x1"] = f.pars.β[p + 1]
    L = f.pars.Λ; S = L * L'; for i in 1:p, j in i:p; o["S.$i.$j"] = S[i, j]; end
    try
        tab = standard_errors(f, Y; X = X)
        for (t, s) in zip(tab.term, tab.se)
            m = match(r"^beta\[(\d+)\]$", t)
            if m !== nothing; k = parse(Int, m.captures[1]); o[k <= p ? "se.b.t$k" : "se.g.x1"] = s; end
            o["#se_raw.$t"] = s
        end
    catch e; o[".note"] = "SE_FAILED: " * first(sprint(showerror, e), 150); end
    o[".rule"] = "exact"; o
end
JROW["fam_binomial_logit_k2"] = fitrow("bin_k2"; fam = Binomial(), K = 2, kw = (; link = LogitLink()))
JROW["fam_nbinom2_k2"] = fitrow("nb2_k2"; fam = NegativeBinomial(), K = 2, kw = (; disp_group = :species), disp = f -> vecd("phi", f.r_group))
JROW["fam_gamma_log_k2"] = fitrow("gamma_k2"; fam = Gamma(), K = 2, kw = (; disp_group = :species), disp = f -> vecd("phi", f.α))

## ---- second fixtures, batch D (night-gllvm-1206n, 6 Dec): see rows_r.R.
readK(path) = permutedims(reduce(hcat, [parse.(Float64, split(l, ',')) for l in readlines(path)[2:end]]))
function phy_jrow2(id, nwkfile; unique = false)
    function (DATADIR)
        W = rdata(DATADIR, id); Y = Ymat(W); sp = ["sp$(Int(u))" for u in W["unit"]]
        nwk = strip(read(joinpath(DATADIR, nwkfile), String))
        f = fit_phylo_latent_gllvm(Y, sp; d = 1, tree = nwk, unique = unique)
        o = gen_extract(f; level = :phy); o["d.sigma_eps"] = sqrt(f.residual_variance[1]); o[".rule"] = "exact"
        try; V = vcov(f); for j in 1:size(Y, 1); o["se.b.t$j"] = sqrt(V[j, j]); end
        catch e; o["#txt.se_skip"] = first(sprint(showerror, e), 120); end
        o
    end
end
JROW["str_phylo_latent_d1_s2"] = phy_jrow2("phylo2", "phylo2.nwk")
JROW["str_phylo_latent_unique_s2"] = phy_jrow2("phylo2", "phylo2.nwk"; unique = true)
function kern_phy2(DATADIR, fn)
    W = rdata(DATADIR, "phylo2"); Y = Ymat(W); m = size(Y, 2); K = readK(joinpath(DATADIR, "phylo2_vcv.csv"))
    f = fn(Y, K + 1e-8I, collect(1:m)); o = gen_extract(f; level = :kernel); o[".rule"] = "exact"; o
end
JROW["str_phylo_dep_s2"] = DATADIR -> kern_phy2(DATADIR, (Y, K, g) -> fit_kernel_dep_gllvm(Y, K, g; name = :kernel))
JROW["str_phylo_indep_s2"] = DATADIR -> kern_phy2(DATADIR, (Y, K, g) -> fit_kernel_indep_gllvm(Y, K, g; name = :kernel))
function unit_grouped_j2(DATADIR, id, term)
    W = rdata(DATADIR, id); Y = Ymat(W); ind = Int.(W["unit"])
    f = fit_gllvm(Y; family = Normal(), grouping = [term], unit = ind)
    o = Dict{String, Any}("ll" => f.loglik, "conv" => f.converged ? 1.0 : 0.0)
    for (j, v) in enumerate(f.beta); o["b.t$j"] = v; end
    smat!(o, f.term_covariances[1], "SB"); o["d.sigma_eps"] = f.sigma_eps
    try; V = vcov(f); for j in 1:size(Y, 1); o["se.b.t$j"] = sqrt(V[j, j]); end
    catch e; o["#txt.se_skip"] = first(sprint(showerror, e), 120); end
    o[".rule"] = "exact"; o
end
JROW["str_dep_unit_gaussian_unbal"] = DATADIR -> unit_grouped_j2(DATADIR, "gauss_rep_unbal", GroupingTerm(:unit; mode = :dep))
JROW["str_indep_unit_gaussian_unbal"] = DATADIR -> unit_grouped_j2(DATADIR, "gauss_rep_unbal", GroupingTerm(:unit; mode = :indep))
JROW["str_latent_unique_unit_gaussian_unbal"] = DATADIR -> unit_grouped_j2(DATADIR, "gauss_rep_unbal", GroupingTerm(:unit; mode = :latent, rank = 1, unique = true))
JROW["str_kernel_latent_s2"] = function (DATADIR)
    W = rdata(DATADIR, "kern2"); Y = Ymat(W); n = size(Y, 2); K = readK(joinpath(DATADIR, "kern2_K.csv"))
    f = fit_kernel_latent_gllvm(Y, K + 1e-8I, collect(1:n), 1; name = :g)
    o = gen_extract(f; level = :g); o[".rule"] = "exact"; o
end

## ---- second fixtures, batch E (night-gllvm-1206n, 6 Dec): see rows_r.R (same alias map, same row list).
const E2_MAP = Dict("gauss" => "gauss_e2", "pois" => "pois_e2", "gauss_k2" => "gauss_k2_e2", "gauss_x" => "gauss_x_e2", "pois_x" => "pois_x_e2",
                    "pois_k2" => "pois_k2_e2", "ord_probit" => "ord_probit_e2", "bin_logit" => "bin_logit_e2", "bin_probit" => "bin_probit_e2")
function e2_dir(DATADIR)
    src = abspath(DATADIR); d = mktempdir()
    for f in readdir(src); symlink(joinpath(src, f), joinpath(d, f)); end
    for (k, v) in E2_MAP; t = joinpath(d, k * ".csv"); rm(t; force = true); symlink(joinpath(src, v * ".csv"), t); end
    d
end
const E2_ROWS = ["ext_logLik_AIC_BIC", "ext_coef_tidy", "ext_vcov", "ext_standard_errors", "ext_fitted", "ext_predict", "ext_confint_wald", "ext_confint_profile", "ext_extract_Sigma", "ext_extract_Sigma_table", "ext_extract_communality", "ext_extract_correlations", "ext_extract_residual_cov_cor", "ext_extract_proportions", "ext_extract_ordination_getLV", "ext_extract_latent_scores", "ext_extract_loadings", "ext_extract_Omega", "ext_extract_cutpoints", "ext_extract_rotated_loadings_table", "ext_select_lv", "ext_anova_lrt", "ext_profile_targets_tmbprofile", "ext_diagnostics", "ext_confint_inspect", "ext_compare_Sigma_table", "ext_prior_table_probit", "ext_prior_table_gaussian", "jonly_va", "jonly_rrr_constrained", "jonly_fourthcorner", "jonly_pervar_gaussian", "jonly_em_fa_ppca", "jonly_aghq", "ext_boundary_lrt", "ext_tmbprofile_wrapper"]
for base in E2_ROWS
    JROW[base * "_e2"] = DATADIR -> JROW[base](e2_dir(DATADIR))
end

## ---- second fixtures, batch F (night-gllvm-1206n, 6 Dec): see rows_r.R (same directory rule, same row list).
function seed2_dir(DATADIR)
    src = abspath(DATADIR); s2 = joinpath(src, "seed2"); d = mktempdir()
    for f in readdir(src); f == "seed2" && continue; symlink(isfile(joinpath(s2, f)) ? joinpath(s2, f) : joinpath(src, f), joinpath(d, f)); end
    d
end
const SEED2_ROWS = ["ext_extract_repeatability", "ext_extract_phylo_signal", "ext_extract_lv_effects", "ext_extract_Gamma", "ext_extract_coevolution_modules", "ext_loading_ci", "ext_loading_profile", "ext_flag_unreliable_loadings", "ext_profile_cross_rho", "ext_make_cross_kernel", "ext_predict_missing_imputed", "ext_temporal", "ext_temporal_methods", "str_animal_latent", "str_repeatability_twolevel"]
for base in SEED2_ROWS
    JROW[base * "_seed2"] = DATADIR -> JROW[base](seed2_dir(DATADIR))
end

## ---- second fixtures, batch G (night-gllvm-1206n, 6 Dec): see rows_r.R.
for base in ["fam_gaussian_identity", "fam_binomial_trials", "fam_truncated_nbinom2", "fam_delta_gamma", "fam_delta_lognormal", "fam_zi_binomial", "cov_gaussian_pertrait_slope"]
    JROW[base * "_seed2"] = DATADIR -> JROW[base](seed2_dir(DATADIR))
end

## ---- parameter count (6 Dec PM, parity-ext2-1206): see rows_r.R NPAR_ROWS; other rows drop the key.
const NPAR_ROWS = Set(["cov_binomial_x", "cov_nbinom2_x", "cov_ordinal_x", "cov_poisson_x", "fam_censored_poisson", "fam_gaussian_missing_cells", "fam_ordinal_logit", "fam_ordinal_probit", "fam_tweedie", "fam_zi_poisson", "fam_betabinomial", "fam_beta_logit", "fam_binomial_cloglog", "fam_binomial_logit", "fam_binomial_probit", "fam_binomial_trials", "fam_gamma_log", "fam_gaussian_identity", "fam_gaussian_k2", "fam_lognormal", "fam_nbinom1", "fam_nbinom2", "fam_poisson_log_k2", "fam_poisson_log", "fam_student_est_df", "fam_student_fixed_df", "fam_truncated_nbinom2", "fam_truncated_poisson"])
const FV_ROWS = Set(["fam_beta_logit", "fam_binomial_cloglog", "fam_binomial_logit", "fam_binomial_probit", "fam_binomial_trials", "fam_gamma_log", "fam_gaussian_identity", "fam_gaussian_k2", "fam_poisson_log_k2", "fam_poisson_log"])   # fitted values fv.1-6, 6 Dec PM
union!(NPAR_ROWS, ["fam_poisson_log_s2", "fam_binomial_logit_s2", "fam_nbinom2_s2", "fam_gamma_log_s2", "fam_beta_logit_s2", "fam_gaussian_k2_s2", "fam_ordinal_probit_s2", "fam_poisson_missing_cells", "fam_binomial_missing_cells", "fam_nbinom2_missing_cells", "fam_gamma_missing_cells"])   # night-gllvm-1206n second fixtures (see rows_r.R)
union!(FV_ROWS, ["fam_poisson_log_s2", "fam_binomial_logit_s2", "fam_gamma_log_s2", "fam_beta_logit_s2", "fam_gaussian_k2_s2"])
union!(NPAR_ROWS, ["fam_nbinom1_s2", "fam_tweedie_s2", "fam_lognormal_s2", "fam_truncated_poisson_s2", "fam_betabinomial_s2", "fam_zi_poisson_s2", "fam_student_fixed_df_s2", "fam_binomial_probit_s2", "fam_binomial_cloglog_s2", "fam_ordinal_logit_s2", "fam_poisson_log_k2_s2", "fam_binomial_varying_trials"])   # night-gllvm-1206n batch B
union!(FV_ROWS, ["fam_binomial_probit_s2", "fam_binomial_cloglog_s2", "fam_poisson_log_k2_s2"])
union!(NPAR_ROWS, ["cov_poisson_x_s2", "cov_binomial_x_s2", "cov_nbinom2_x_s2", "cov_ordinal_x_s2", "fam_binomial_logit_k2", "fam_nbinom2_k2", "fam_gamma_log_k2"])   # night-gllvm-1206n batch C
union!(FV_ROWS, ["fam_binomial_logit_k2", "fam_gamma_log_k2"])
for nm in collect(keys(JROW))
    keep_np = nm in NPAR_ROWS; keep_fv = nm in FV_ROWS
    (keep_np && keep_fv) && continue
    let g = JROW[nm], keep_np = keep_np, keep_fv = keep_fv
        JROW[nm] = DATADIR -> (o = g(DATADIR); if o isa AbstractDict; keep_np || delete!(o, "npar"); keep_fv || filter!(kv -> !startswith(kv.first, "fv."), o); end; o)
    end
end

## ---- rows of rows5.tsv (22 Dec): see the same block in rows_r.R
include(joinpath(@__DIR__, "rows5_jl.jl"))
for base in ("ext_predict_cross_covariance", "ext_diagnose_kernel_separability", "ext_extract_cross_correlations_formula", "ext_slope_sd_ci", "ext_profile_ci_total_variance")
    haskey(JROW, base) || continue
    JROW[base * "_seed2"] = DATADIR -> JROW[base](joinpath(DATADIR, "seed2"))
end
