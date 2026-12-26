using Test
using LinearAlgebra
using Statistics
using GLLVModels

# Regression for the phylogenetic unique-variance restarts in
# `_fit_gaussian_gllvm_exact` (refs #2067, #1649).
#
# Reference log-likelihoods are from gllvmTMB 0.9.3 (R 4.6.1) on the same
# numbers, with `value ~ 0 + phylo_latent(sp, d = 1, vcv = A, unique = FALSE) +
# latent(0 + trait | site, d = 1, unique = FALSE)` and nlminb at
# rel.tol = 1e-14. The data are written out because a seeded draw differs
# between Julia versions. In the two 40-site blocks (`permutedims`) the rows are
# the sites and the columns the 3 traits; the small blocks are traits by
# sites, as the fitter takes them.

# Scorecard tolerance for a log-likelihood: 1e-6 + 1e-6 * max(|R|, |Julia|).
_restart_ll_tol(a, b) = 1e-6 + 1e-6 * max(abs(a), abs(b))
_restart_cs(r) = [1.0 r r; r 1.0 r; r r 1.0]

@testset "phylogenetic unique variance: restart from a closed-form start" begin
    # The primary run stops where Λ_B carries the trait means. σ_phy is small in
    # every trait (below 0.06) but not below the 1e-3 that the first restart
    # requires, so the fit used to come back converged at logLik -29.8319,
    # 19.29 below the optimum.
    Y = permutedims([
        0.2767806278860152  1.6795174674810185  -1.2815644428259334
        0.656131578168029  2.6134916205353433  -2.2370321469345997
        0.28647741142704947  1.3641775271176575  -1.0050186000797252
        0.21816784706542558  1.6460529164341242  -1.2898087525601964
        0.4266897861586861  1.962442255180337  -1.8440416380128877
        0.7733741114005093  3.3603934187376403  -3.3971319661831094
        -0.005091482135465064  -0.29274779956449803  0.3774398351465791
        0.2199882443715676  1.675868483146809  -1.297125985182244
        1.2086124071522082  5.151947260632548  -4.604243967317128
        0.9244826992586561  3.2452746601402858  -3.123778308839535
        0.48279247678101794  1.3404322720783104  -1.323309425865967
        0.7277100585276084  2.24741495895028  -2.080653291806347
        0.28574225657091434  0.7956177778992295  -0.7462123987639081
        0.36707757377999645  1.5246058123725366  -1.2242560617634477
        0.3377914401939649  1.2273824772562563  -1.0935011769156104
        0.5831410741042145  3.1394215200571365  -2.8241800650559803
        0.7391342213069301  2.7149713446717385  -2.2884006723363273
        0.8923652429351104  3.3487636636259737  -2.974634713492618
        1.0406494681775063  3.8379068632671482  -3.5069421510305516
        0.6319228528263957  2.7063290248585323  -2.6298098174702735
        0.6041534646349072  2.2272053546704598  -2.1953878707757055
        0.492487577847722  2.0368706203279134  -1.717572154438212
        -0.056605250514287275  0.427720610616807  -0.5149943352404405
        0.6519549343419675  2.544881199376008  -2.352387854444584
        0.7412047128840425  2.7282882987832484  -2.6183370366527896
        0.32597221337883686  1.2672686353275617  -1.3046453880101965
        0.251339640996909  0.9158104837472382  -0.7788238041767501
        0.3490168072797464  0.7753063375654454  -0.6929749975261044
        0.8676565976571469  3.593488919221972  -3.366998495792739
        0.17330373022361528  0.47226082135810454  -0.32728474952011477
        0.2858062726652768  1.1833739648657426  -1.2627570792408567
        0.3303547891575293  0.798842652889881  -0.6618218558149827
        0.1932251582043181  1.467832739509792  -1.4104906658781557
        0.7584009612122404  2.9880449438050367  -2.790306874846073
        0.09418354881922403  0.7446127523644737  -0.5835758846427253
        0.49853529808418656  1.8965109502263764  -1.6554662331526475
        0.4637895523186721  2.142527176917613  -1.833752401400997
        0.33704994175686076  0.931943179751183  -0.9148798394523115
        0.8960275009125714  3.4324980785913644  -3.1447942347618745
        0.702986295746263  3.2497903606905387  -2.9218706912696986
    ])
    p, n = size(Y)
    @test (p, n) == (3, 40)
    A = _restart_cs(0.5324279626792441)
    ll_R = -10.542108817256796

    @testset "a partly collapsed fit is repaired and matches gllvmTMB" begin
        fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = A)
        @test fit.converged
        @test abs(fit.logLik - ll_R) ≤ _restart_ll_tol(fit.logLik, ll_R)
        @test minimum(abs, fit.pars.σ_phy) > 0.2
        stages = optimizer_info(fit).stages
        @test count(st -> st.name === :phy_saddle_escape && st.accepted, stages) == 1
        @test fit.optim_result === last(filter(st -> st.accepted, collect(stages))).result
    end

    @testset "a constant added to the data does not change the fit" begin
        # With a shared intercept in X the closed-form start is built from
        # y - Xβ₀, so the fit must not move with the constant.
        X1 = ones(p, n, 1)
        f0 = fit_gaussian_gllvm(Y; K = 1, X = X1, has_phy_unique = true, Σ_phy = A)
        @test f0.converged
        for c in (3.0, -7.0)
            fc = fit_gaussian_gllvm(Y .+ c; K = 1, X = X1, has_phy_unique = true, Σ_phy = A)
            @test fc.converged
            @test abs(fc.logLik - f0.logLik) ≤ _restart_ll_tol(fc.logLik, f0.logLik)
            @test isapprox(fc.pars.β[1], f0.pars.β[1] + c; atol = 1e-4)
            @test isapprox(abs.(fc.pars.σ_phy), abs.(f0.pars.σ_phy); atol = 1e-4)
        end
    end

    @testset "the restart start is built from y - Xβ₀ and scaled by Σ_phy" begin
        # Four traits, 14 sites, shared intercept. Without the restart the fit
        # stops 0.745 below gllvmTMB. Using the means of y, a PPCA of the
        # uncentred residual, or the marginal SD as the scale also stops there.
        Y4 = [
            0.94 2.13 3.3 1.2 0.61 1.82 2.48 1.67 1.5 2.94 2.06 0.51 2.69 2.83
            0.93 1.12 2.01 1.24 1.33 1.64 1.42 1.51 1.63 1.22 1.33 0.65 1.85 1.96
            2.1 2.31 1.83 1.81 1.33 1.79 1.9 1.97 1.81 2.62 1.94 1.4 2.14 2.25
            1.3 0.96 1.57 1.47 0.95 1.36 1.76 1.5 1.9 1.88 1.46 1.57 1.22 1.53
        ]
        A4 = 0.6 .* ones(4, 4) .+ 0.4 .* Matrix(1.0I, 4, 4)
        ll_R4 = -24.7811192841   # same R call with `value ~ 1 + ...`
        for c in (0.0, 3.0, -7.0)
            fit = fit_gaussian_gllvm(Y4 .+ c; K = 1, X = ones(4, 14, 1),
                                     has_phy_unique = true, Σ_phy = A4)
            @test fit.converged
            @test abs(fit.logLik - ll_R4) ≤ _restart_ll_tol(fit.logLik, ll_R4)
            @test count(st -> st.name === :phy_saddle_escape && st.accepted,
                        optimizer_info(fit).stages) == 1
        end
    end

    @testset "the sign flips run again after the restart" begin
        # Σ_phy has negative entries, so the signs of the trait means need not be
        # the best signs for σ_phy. The restart alone stops at logLik -4.8579;
        # one more sign flip reaches the gllvmTMB value (n_init = 1 and 10 agree).
        Y3 = [
            0.56 1.01 0.7 0.95 0.81 0.74 1.31 1.02 0.92 0.6 1.0 0.38
            1.79 -0.26 1.62 0.55 0.84 1.12 -1.14 0.32 -0.26 1.48 0.65 2.39
            -1.39 -0.71 -1.52 -1.28 -1.2 -1.31 -0.68 -1.15 -0.92 -1.39 -1.42 -1.89
        ]
        A3 = [1.0 0.88 -0.65; 0.88 1.0 -0.33; -0.65 -0.33 1.0]
        ll_R3 = -3.45853157023
        fit = fit_gaussian_gllvm(Y3; K = 1, has_phy_unique = true, Σ_phy = A3)
        @test fit.converged
        @test abs(fit.logLik - ll_R3) ≤ _restart_ll_tol(fit.logLik, ll_R3)
        accepted = [st.name for st in optimizer_info(fit).stages if st.accepted]
        @test last(accepted, 2) == [:phy_saddle_escape, :sign_flip]
    end

    @testset "the restart start is laid out correctly with has_diag = true" begin
        # Three traits, 12 sites, shared intercept. The two diagonal blocks sit
        # before Λ_B in the parameter vector. Without the restart, or with Λ_B
        # written to the wrong place, the fit stops at logLik -38.5188.
        Yd = [
            0.3 -0.8 1.3 -1.0 -1.0 -0.6 1.1 0.9 0.2 0.2 0.8 -0.5
            -1.7 -2.6 -1.2 -2.2 -1.8 -2.2 -1.8 -0.6 -1.4 -1.9 -1.6 -1.7
            1.7 3.6 2.0 3.6 3.8 3.4 2.9 1.2 2.8 3.2 1.6 2.7
        ]
        ll_Rd = -33.2781864907   # `value ~ 1 + ...`, `latent(..., unique = TRUE)`
        fit = fit_gaussian_gllvm(Yd; K = 1, X = ones(3, 12, 1), has_diag = true,
                                 has_phy_unique = true, Σ_phy = _restart_cs(0.1))
        @test fit.converged
        @test abs(fit.logLik - ll_Rd) ≤ _restart_ll_tol(fit.logLik, ll_Rd)
        @test count(st -> st.name === :phy_saddle_escape && st.accepted,
                    optimizer_info(fit).stages) == 1
    end

    @testset "a restart that is not better leaves the fit alone" begin
        Y6 = permutedims([
            3.752980366209939  -1.2989672936320658  1.1827245672867808
            4.140607453649071  2.703117554896113  0.8504132365566772
            3.783745360623832  0.6063390669412266  1.1682166388713064
            3.8138362859661603  -1.9696089274987412  1.3659209911014014
            4.143482802716019  3.38171944718726  1.003965634663744
            4.244190639835171  4.356739208787567  0.7311361239699509
            3.833202388940318  1.3903339140371591  0.8582554935811564
            4.259801678428234  5.9192204021605335  0.8599840798691877
            4.277061992218269  2.774101829762123  0.999441928870227
            4.082455459563781  2.7973433547426696  0.9367183212697753
            4.386674670290623  6.509870003226451  0.5785742204512714
            4.182082388185035  2.4128088575507096  0.9897995580544198
            3.5417622021117636  -2.3850460918447345  1.214112134894376
            3.959840070826141  1.97146119595313  1.0642378100787138
            4.037270945633461  2.4190860847056372  0.786679802429505
            3.8605123686250513  1.1802125807685715  1.2065019458949182
            3.6898935866638127  -0.8188650298445046  1.0997455784797037
            3.515750888475155  -2.3882198568122  1.23325632828565
            4.055533965507896  4.048216592556907  0.7257695676515878
            4.220179648471237  5.039091248244843  0.9723816278166101
            3.705901929168476  -0.18693484384254333  1.0493201108392152
            4.343677980111776  5.900765131805996  0.8127155585207022
            4.14392376338696  4.129598780244439  0.9204435226721756
            3.9624408472988115  0.7554572276732456  1.005592068259027
            4.171475207888039  3.6726902940546875  0.8344589021316644
            3.543244834609799  -2.4902209680121574  1.2918578012967203
            3.3838256627430927  -5.261326771875284  1.4586860516936917
            3.937645996728609  -0.8049346346116919  1.1396262617012813
            3.9766965336549998  -0.5560421005676417  1.2025510194617401
            3.6105878627739605  -1.9642829995257924  1.210394584563073
            3.7891257927769235  -1.2115498571311016  1.2524107230339663
            3.5229945008240935  -2.219894935376023  1.2843287492844515
            4.426746235093332  3.60595162347915  0.877819764978374
            4.085998126447323  0.34039943113075444  1.0213891863836464
            4.124098697087461  3.1529381036760933  0.761598420949182
            3.8742479685841746  -0.06855113817536085  1.2096745877384814
            3.9795498779060927  -1.1593683812353068  1.3868677816363393
            3.634264735609749  -1.8063255785769272  1.099339975304908
            3.8474613218156235  -1.0474128254810398  1.1911485948479712
            4.090489815214087  1.7604404566344511  1.0318769661993044
        ])
        A6 = _restart_cs(0.1337354106838299)
        ll_R6 = -40.82405502242613
        fit = fit_gaussian_gllvm(Y6; K = 1, has_phy_unique = true, Σ_phy = A6)
        @test fit.converged
        @test abs(fit.logLik - ll_R6) ≤ _restart_ll_tol(fit.logLik, ll_R6)
        # The restart is run and recorded, but its result is not better, so the
        # primary result is the one returned.
        stages = optimizer_info(fit).stages
        @test [st.name for st in stages] == [:primary, :phy_saddle_escape]
        @test [st.accepted for st in stages] == [true, false]
        @test fit.optim_result === stages[1].result
    end

    @testset "no phylogenetic effect: every restart falls back to zero and the fit says so" begin
        # Each trait mean is zero, so the best σ_phy is zero for every trait. The restart is
        # still run, and the fit keeps its numbers but is not converged (#1163).
        Y0 = [
            0.9 -0.4 1.3 -1.1 0.2 -0.7 0.5 -0.6 0.1 -0.8 1.0 -0.2
            0.4 -0.9 0.8 -0.6 -0.3 0.1 0.7 -0.5 0.6 -0.4 0.3 0.2
            -0.5 0.3 -0.7 0.9 0.4 -0.2 -0.6 0.8 -0.1 0.5 -0.9 0.6
        ]
        Y0 = Y0 .- mean(Y0; dims = 2)
        fit = @test_logs (:warn, r"the phylogenetic effect ended at zero") match_mode = :any begin
            fit_gaussian_gllvm(Y0; K = 1, has_phy_unique = true, Σ_phy = _restart_cs(0.3))
        end
        @test !fit.converged
        @test convergence_status(fit) === :boundary
        @test maximum(abs, fit.pars.σ_phy) < 1e-3
        @test fit.logLik ≈ fit_gaussian_gllvm(Y0; K = 1).logLik atol = 1e-5
        stages = optimizer_info(fit).stages
        @test count(st -> st.name === :phy_saddle_escape, stages) ≥ 1
    end

    @testset "scale of one phylogenetic draw" begin
        # v .* (Σ \ v) = 1 at the solution.
        Σ = [1.3 0.5 0.2 0.1; 0.5 0.9 0.3 0.2; 0.2 0.3 1.1 0.6; 0.1 0.2 0.6 2.0]
        v = GLLVModels._phy_unique_mean_scale(Σ)
        @test all(>(0), v)
        @test v .* (Σ \ v) ≈ ones(4) rtol = 1e-8
        # Diagonal Σ: the scale is the marginal SD.
        @test GLLVModels._phy_unique_mean_scale(Diagonal([4.0, 0.25, 1.0])) ≈ [2.0, 0.5, 1.0]
        # Equal correlation r among p rows: v = sqrt(1 + (p - 1) r).
        @test GLLVModels._phy_unique_mean_scale(_restart_cs(0.4)) ≈ fill(sqrt(1.8), 3) rtol = 1e-8
        # Many highly correlated rows, and a singular Σ (identical tips).
        @test GLLVModels._phy_unique_mean_scale(0.9 .* ones(20, 20) .+ 0.1 .* Matrix(1.0I, 20, 20)) ≈ fill(sqrt(18.1), 20) rtol = 1e-8
        @test GLLVModels._phy_unique_mean_scale(ones(3, 3)) ≈ fill(sqrt(3.0), 3) rtol = 1e-8
    end
end

@testset "phylogenetic unique variance: Σ_phy not positive definite after rounding" begin
    # A correlation matrix rounded to one decimal can lose positive definiteness.
    # The closed-form restart then meets a covariance that cannot be factorised;
    # the fit in hand must come back, not a PosDefException.
    read_csv(name) = reduce(vcat, [permutedims(parse.(Float64, split(l, ',')))
        for l in eachline(joinpath(@__DIR__, "..", "fixtures", "phy_unique_modes", name))])
    Y = read_csv("round_y.csv")
    S = read_csv("round_S.csv")
    @test eigmin(Symmetric(S)) < 0
    fit = fit_gaussian_gllvm(Y; K = 2, has_phy_unique = true, Σ_phy = S)
    @test fit.converged
    # The value of the fitter before the restarts were added.
    ll_before = -192.0836298248
    @test abs(fit.logLik - ll_before) ≤ _restart_ll_tol(fit.logLik, ll_before)
end
