# Issue #1290: shared-cutpoint, per-trait-covariate and phylo X_lv ordinal
# routes follow the interior-optimum convergence rule (finite-difference
# gradient and Hessian; bound and Heywood fits keep their own status).
using Test, GLLVModels, LinearAlgebra, Random

const _I1290 = GLLVModels

function _i1290_literal(s)
    rows = split(strip(s), '\n')
    return reduce(hcat, [[parse(Int, c) for c in r] for r in rows])
end

function _i1290_cov_design(Y)
    p, n = size(Y)
    X = zeros(p, n, 1)
    for t in 1:p, i in 1:n
        X[t, i, 1] = sin(0.17 * i + 0.03 * t)
    end
    return X
end

function _i1290_pack_shared_tau(τ)
    ψ = similar(collect(Float64, τ))
    ψ[1] = τ[1]
    for c in 2:length(τ)
        ψ[c] = log(max(τ[c] - τ[c - 1], 1e-16))
    end
    return ψ
end

function _i1290_shared_objective(fit, Y)
    p, K = size(fit.Λ)
    rr = _I1290.rr_theta_len(p, K)
    C = fit.C
    function negll(θ)
        Λ = _I1290.unpack_lambda(θ[1:rr], p, K)
        τ = _I1290._unpack_cutpoints(θ[(rr + 1):(rr + C - 1)])
        v = try
            -_I1290.ordinal_marginal_loglik_laplace(Y, Λ, τ; link = fit.link)
        catch
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    θ = vcat(_I1290.pack_lambda(fit.Λ), _i1290_pack_shared_tau(fit.τ))
    return negll, θ
end

function _i1290_cov_objective(fit, Y, X)
    p, n = size(Y)
    obs = trues(p, n)
    X_std, x_centre, x_scale = _I1290._standardise_cov_design(X, obs)
    q = size(X_std, 3)
    K = size(fit.Λ, 2)
    rr = _I1290.rr_theta_len(p, K)
    ncut = sum(fit.C .- 2)
    γ_opt = fit.γ .* x_scale
    β_opt = fit.β .+ x_centre * fit.γ
    ψ = _I1290._ord_psi_from_tau(fit.τ, fit.C)
    θ = vcat(β_opt, γ_opt, _I1290.pack_lambda(fit.Λ), ψ)
    function negll(θ)
        β = θ[1:p]
        γ = θ[(p + 1):(p + q)]
        Λ = _I1290.unpack_lambda(θ[(p + q + 1):(p + q + rr)], p, K)
        τ = _I1290._unpack_cutpoints_pertrait(θ[(p + q + rr + 1):(p + q + rr + ncut)], fit.C)
        O = _I1290._build_offset(X_std, γ)
        v = try
            -_I1290.ordinal_marginal_loglik_laplace_pertrait(Y, Λ, β, τ, fit.C;
                link = fit.link, offset = O)
        catch
            return 1e12
        end
        return isfinite(v) ? v : 1e12
    end
    return negll, θ
end

function _i1290_status(objective, θ, g_tol, boundary)
    g = _I1290._fit_fd_gradient(objective, θ)
    H = _I1290._fit_fd_hessian(objective, θ)
    nll = objective(θ)
    ll = -Float64(nll)
    return _I1290._fit_convergence(optimizer_finished = true, objective = ll, logLik = ll,
        gradient = g, hessian = H, boundary_params = boundary,
        boundary_check_available = true, relative_gradient_tol = g_tol)
end

const _I1290_CONTROL_60x10 = _i1290_literal("""
4331111123
1344134211
4121413124
1121422244
2431343214
4432311314
3313421213
1121421423
1141442341
1342124442
2431441313
2214211112
4213242114
1442112412
3111213114
1214312114
4411331242
2224131114
3113111124
2441223343
2311241123
1314144432
1441424424
1433432314
1434114414
4114141214
1144211242
2134431332
4323141424
1242444414
3111121113
4223123421
1314212123
1432434114
1314413443
4123324213
3314321142
4311111343
4214241123
4134111343
1231341244
1123234332
3432231414
4333311342
1331112141
3232423214
4242233212
1231114311
3323441124
4314421114
1442413442
4121113124
1312141242
1411114413
1322413244
4211421134
1124141112
2111313332
3434141311
3324412412
""")

const _I1290_SHORT_60x10 = _i1290_literal("""
4123211421
4142231134
1423411341
3131412214
1344324322
4331131122
3412222121
3111331144
2212123112
1412413424
1111341122
1134413114
4232311424
1414444112
3311221134
3411331211
2233221341
4444321211
2214142141
3321112223
2422321311
3431131111
4422321314
2233443424
4311212423
4241131324
1424244443
3141141341
2124334342
4241332443
1313444334
1423412114
2211142341
1314134331
1234314222
4421411233
1212343133
4111413214
2143221224
4441141234
4411341324
1444333211
2421231444
2243112112
1114114341
1112112312
3441111114
4111121314
1244413242
1412122112
4111114423
4411141342
4314124441
4412423333
4431412234
4211223232
4123122241
3421311224
2141211144
1114421434
""")

const _I1290_SHORT_40x25 = _i1290_literal("""
1444412422421114141331434
1121244224434421423121133
3444331114142322441231323
2211122112411433122131311
3143322332113312321243232
2124432213441241121134111
1233311123444113111121312
4142442421314114441113432
4334324212423321143442432
4314231232112112343134441
1241111142114121341144413
4313244234433312121444323
1323321121123143312344431
1212313211422122121442414
4114424221121413321111141
1242314111321312144311243
2111424134413433231441432
1144212432311243143411333
1343244142213214141224443
2311333242421421111121411
2124411224131122143114142
4122124312244421413411134
2344421144113144313414241
1111444343423424422311421
1141244412144441234144442
2241124144211241434331434
4333211114114114143111142
2413411211112334144123244
2131214114423322123412423
3233122112321144114314323
2114412124431211112424221
4131242134412124241141141
3344211111111432142114421
2412123441224211422411424
1113311213214444431411142
4112434313421431441432333
1121122111231324144434143
1413422324244131144334344
2214411131411234141231411
4224211244121424332431241
""")

@testset "issue 1290 public ordinal structs stay backwards compatible" begin
    @test fieldnames(OrdinalFit) ==
        (:Λ, :τ, :C, :link, :loglik, :converged, :iterations, :alpha_lv, :theta_packed,
         :gradient_norm, :n_sites)   # n_sites: #1479, appended last
    # The positional form from before `n_sites` still builds a fit.
    old = OrdinalFit(zeros(1, 1), [0.0], 2, GLLVModels.LogitLink(), -1.0, true, 3,
                     nothing, Float64[], 0.5)
    @test old.gradient_norm == 0.5 && old.n_sites === nothing
    @test fieldnames(OrdinalPerTraitCovFit) ==
        (:β, :γ, :γ_fixed, :Λ, :τ, :C, :link, :loglik, :converged, :iterations,
         :gradient_norm, :coefficient_names, :species_names)
end

@testset "issue 1290 shared-cutpoint interior optimum is converged" begin
    Y = _I1290_CONTROL_60x10
    fit = fit_ordinal_gllvm(Y; K = 1)
    @test isfinite(fit.loglik)
    @test fit.converged
    negll, θ = _i1290_shared_objective(fit, Y)
    boundary = _I1290._ordinal_boundary_params(fit.Λ, fit.τ, Y, fit.C, nothing)
    diag = _i1290_status(negll, θ, 1e-5, boundary)
    @test isempty(boundary)
    @test diag.pd_hessian
    @test diag.status === :converged
    @test diag.relative_gradient <= 1e-5
end

@testset "issue 1290 shared-cutpoint X_lv interior optimum is converged" begin
    Y = _I1290_CONTROL_60x10
    n = size(Y, 2)
    X_lv = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    fit = fit_ordinal_gllvm(Y; K = 1, X_lv = X_lv)
    @test isfinite(fit.loglik)
    @test fit.converged
    @test fit.alpha_lv !== nothing
end

@testset "issue 1290 unobserved category stays a boundary fit" begin
    Y = copy(_I1290_CONTROL_60x10)
    Y[Y .== 2] .= 3
    fit = fit_ordinal_gllvm(Y; K = 1)
    @test fit.converged
    @test convergence_status(fit) === :boundary
    boundary = _I1290._ordinal_boundary_params(fit.Λ, fit.τ, Y, fit.C, nothing)
    @test any(p -> occursin("unobserved", p), boundary)
end

@testset "issue 1290 mode check uses the fit's own intercepts (shifted covariate)" begin
    Y = _I1290_CONTROL_60x10
    X = _i1290_cov_design(Y) .+ 100.0
    fit = @test_logs min_level = Base.CoreLogging.Warn fit_ordinal_gllvm_pertrait_cov(
        Y; X = X, K = 1)
    @test fit.converged
end

@testset "issue 1290 per-trait-covariate Optim.converged alone is not enough" begin
    Y = _I1290_SHORT_60x10
    X = _i1290_cov_design(Y)
    # Before #1290 this route copied Optim.converged, which stayed true at
    # g_tol = 1e-14 even though the relative FD gradient is about 2e-9.
    fit = fit_ordinal_gllvm_pertrait_cov(Y; X = X, K = 1, g_tol = 1e-14)
    @test isfinite(fit.loglik)
    @test !fit.converged
    negll, θ = _i1290_cov_objective(fit, Y, X)
    g = _I1290._fit_fd_gradient(negll, θ)
    nll = negll(θ)
    rel = maximum(abs, g) / max(1.0, abs(nll))
    @test rel > 1e-14
end

@testset "issue 1290 per-trait-covariate interior optimum is converged" begin
    Y = _I1290_CONTROL_60x10
    X = _i1290_cov_design(Y)
    fit = fit_ordinal_gllvm_pertrait_cov(Y; X = X, K = 1)
    @test isfinite(fit.loglik)
    @test fit.converged
    negll, θ = _i1290_cov_objective(fit, Y, X)
    boundary = _I1290._ordinal_boundary_params(fit.Λ, fit.τ, Y, fit.C, nothing)
    diag = _i1290_status(negll, θ, 1e-5, boundary)
    @test isempty(boundary)
    @test diag.pd_hessian
    @test diag.status === :converged
end

@testset "issue 1290 per-trait-covariate Heywood fit is not interior-converged" begin
    Y = _I1290_SHORT_40x25
    X = _i1290_cov_design(Y)
    fit = fit_ordinal_gllvm_pertrait_cov(Y; X = X, K = 1)
    @test isfinite(fit.loglik)
    runaway = _I1290._binomial_runaway_loadings(fit.Λ)
    @test !isempty(runaway)
    @test !fit.converged
    boundary = _I1290._ordinal_boundary_params(fit.Λ, fit.τ, Y, fit.C, nothing)
    @test any(p -> occursin("heywood", p), boundary)
    negll, θ = _i1290_cov_objective(fit, Y, X)
    diag = _i1290_status(negll, θ, 1e-5, boundary)
    @test diag.status === :boundary || diag.status === :not_converged
end

@testset "issue 1290 phylo X_lv bound sigma2_phy is not interior-converged" begin
    phy = _I1290.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    p = phy.n_leaves
    n = 32
    Random.seed!(20260746)
    Y = rand(1:4, p, n)
    X_lv = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    fit = _I1290._fit_phylo_ordinal_xlv(Y, phy; K = 1, X_lv = X_lv,
                                       iterations = 200, g_tol = 1e-5)
    @test isfinite(fit.loglik)
    @test fit.sigma2_phy <= sqrt(eps(Float64))
    @test !fit.converged
    @test fit.status === :boundary || fit.status === :not_converged ||
          fit.status === :degenerate
    @test hasproperty(fit, :status)
end

# 6 species x 32 sites drawn with a phylogenetic intercept of variance 0.5, one string per species.
const _I1290_PHY_6x32 = _i1290_literal(join(split(
    "43241341114413132221411342231242 44244121124314244433341411313322 " *
    "21313314214214121141411421142132 21133111232213112221112142314111 " *
    "11312111222122121112412211133121 44232412331243422423232124123432"), '\n'))

@testset "issue 1290 phylo X_lv interior sigma2_phy returns one consistent fit" begin
    phy = _I1290.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    Y = permutedims(_I1290_PHY_6x32)     # the helper reads one string per column
    p, n = size(Y)
    @test (p, n) == (6, 32)
    X_lv = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    fit = _I1290._fit_phylo_ordinal_xlv(Y, phy; K = 1, X_lv = X_lv)
    @test fit.sigma2_phy > 0.1
    @test fit.converged
    @test fit.status === :converged
    @test fit.stop_reason === :converged
    @test fit.convergence.status === :converged
    @test fit.convergence.pd_hessian
    @test fit.convergence.relative_gradient <= 1e-6
    # `loglik` is the likelihood of the returned estimates, which the profile routine relies on.
    nll = _I1290._phylo_ordinal_xlv_nll_packed(fit.theta_packed, Y, p, 1, fit.C, phy, X_lv;
                                               q_lv = 1)
    @test fit.loglik ≈ -nll
end

# 6 species x 32 sites (one string per species) at an interior optimum where the
# finite-difference gradient (about 5e-6, relative) is above `g_tol = 1e-6`: that is its noise,
# since the search's predicted logLik gain is spent. The fit must stay converged (#1290).
const _I1290_PHY_NOISY_6x32 = _i1290_literal(join(split(
    "44142344444441434433444444442344 43311322121431111324313112131122 " *
    "34133233324422144314344124411311 43334243314241423312422111112412 " *
    "14141313411124342122321443421333 42244424121311243132341242421241"), '\n'))

@testset "issue 1290 phylo X_lv interior optimum is not refused on finite-difference noise" begin
    phy = _I1290.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    Y = permutedims(_I1290_PHY_NOISY_6x32)
    @test size(Y) == (6, 32)
    X_lv = reshape(collect(range(-1.0, 1.0; length = 32)), 32, 1)
    fit = _I1290._fit_phylo_ordinal_xlv(Y, phy; K = 1, X_lv = X_lv)
    @test fit.sigma2_phy > sqrt(eps(Float64))
    @test fit.convergence.optimizer_finished
    @test fit.convergence.pd_hessian
    @test fit.converged
    @test fit.status === :converged
    @test fit.stop_reason === :converged
end

# 6 species x 60 sites with a small, non-zero `sigma2_phy`: the profile log-likelihood peaks
# near 7e-4, above its value at zero. The flattest direction has curvature about 2e-4; a
# finite-difference step of 1e-4 reads it as negative.
const _I1290_PHY_FLAT_6x60 = _i1290_literal(join(split(
    "441431113412323411324241112223334242212232243113333441133131 " *
    "121112323121124342243233423323123213231324421122213324332422 " *
    "434211233343211424244324313313412413422324344422423213113412 " *
    "224331241123223234114441432143232144423233243222341444324143 " *
    "422422444142442332442443423411224411221224223421242112313411 " *
    "243343331421223141312221434231313321342224412213432413433444"), '\n'))

@testset "issue 1290 phylo X_lv flat curvature is not read as indefinite" begin
    phy = _I1290.augmented_phy("(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);")
    Y = permutedims(_I1290_PHY_FLAT_6x60)
    @test size(Y) == (6, 60)
    X_lv = reshape(collect(range(-1.0, 1.0; length = 60)), 60, 1)
    fit = _I1290._fit_phylo_ordinal_xlv(Y, phy; K = 1, X_lv = X_lv)
    @test 1e-4 < fit.sigma2_phy < 1e-3
    @test fit.convergence.pd_hessian
    @test fit.converged
    @test fit.status === :converged
end

# 6 species x 60 sites for the covariate-units check below.
const _I1290_UNITS_6x60 = _i1290_literal(join(split(
    "441431113412323411324241112223334243232232243113333441133131 " *
    "121112323121124342243233423323123213231324421122213324332422 " *
    "434211233343211424244324313313412413422324344422423213113412 " *
    "224331241123223234114441432143232144423213243222341444324143 " *
    "422422444142442332442443423411224411221224223421242112313411 " *
    "243343331421121141312421434231313321342224412213432413433444"), '\n'))

@testset "issue 1290 shared-cutpoint X_lv verdict does not depend on covariate units" begin
    Y = permutedims(_I1290_UNITS_6x60)
    x = reshape(collect(range(-1.7, 1.7; length = 60)), 60, 1)
    base = _I1290.fit_ordinal_gllvm(Y; K = 1, X_lv = x)
    @test base.converged
    for s in (1e-3, 1e3, 5e3)
        fit = _I1290.fit_ordinal_gllvm(Y; K = 1, X_lv = x .* s)
        @test fit.converged
        @test fit.loglik ≈ base.loglik
        @test fit.alpha_lv .* s ≈ base.alpha_lv rtol = 1e-4
        # `theta_packed` is in the units of the covariate that was passed.
        @test -_I1290.ordinal_lv_nll_packed(fit.theta_packed, Y, 6, 1, _I1290.LogitLink(), fit.C;
                                            X_lv = x .* s, q_lv = 1) ≈ fit.loglik
        # A start given in the covariate's units is accepted as such.
        again = _I1290.fit_ordinal_gllvm(Y; K = 1, X_lv = x .* s, Λ_init = fit.Λ,
                                         alpha_lv_init = fit.alpha_lv)
        @test again.loglik ≈ base.loglik
    end
end

@testset "issue 1290 phylo X_lv verdict does not depend on tree height units" begin
    tree(h) = "(((A:$(0.3h),B:$(0.3h)):$(0.2h),(C:$(0.3h),D:$(0.3h)):$(0.2h)):$(0.2h)," *
              "(E:$(0.4h),F:$(0.4h)):$(0.2h));"
    Y = permutedims(_I1290_PHY_NOISY_6x32)
    X_lv = reshape(collect(range(-1.0, 1.0; length = 32)), 32, 1)
    fitat(h) = _I1290._fit_phylo_ordinal_xlv(Y, _I1290.augmented_phy(tree(h)); K = 1, X_lv = X_lv)
    base = fitat(1.0)
    @test base.converged
    # At heights of 1e9 (a tree dated in years) `sigma2_phy` is about 2e-9.
    for h in (1e-2, 1e4, 1e9)
        fit = fitat(h)
        @test fit.converged
        @test fit.status === :converged
        # Loose: the search stops within a small predicted gain of the same optimum.
        @test fit.loglik ≈ base.loglik atol = 0.05
        @test fit.sigma2_phy * h ≈ base.sigma2_phy rtol = 0.1
    end
end
