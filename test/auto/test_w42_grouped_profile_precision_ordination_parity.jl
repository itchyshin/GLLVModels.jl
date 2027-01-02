using Test, GLLVModels, LinearAlgebra, SparseArrays, DelimitedFiles
import Optim

@testset "Wave 42 grouped profiles, multivariate precision and ordination" begin
    G = GLLVModels
    @testset "Rank gates, crossed sources and packed coordinates" begin
        # The rank gate is relative to the largest singular value.
        for scale in (1e-100, 1.0, 1e100), (δ, r) in ((eps(), 1), (8eps(), 2))
            d = G._grouped_indep_profile_design_svd(scale .* [1.0 0; 0 δ; 0 0])
            @test d.rank == r
            @test d.threshold ≈ 3eps() * scale
        end
        @test_throws ArgumentError G._grouped_indep_profile_design_svd(fill(big"1e10000", 2, 1))
        terms = [GroupingTerm(s; mode=:indep) for s in (:unit, :cluster)]
        Z = [G._grouped_incidence(g, 6) for g in ([1,1,1,2,2,2], [1,2,3,1,2,3])]
        D = G._trait_mean_design(2, 6)
        Y = reshape(collect(1:12) ./ 10, 2, 6)
        gram = G._grouped_indep_variance_basis_gram(D, terms, Z)
        @test gram.valid && gram.rank == 5
        @test gram.gram == [18 0 6 0 6; 0 18 0 6 6; 6 0 12 0 6; 0 6 0 12 6; 6 6 6 6 12]
        @test gram.condition ≈ cond(gram.normalizedGram) rtol=1e-12
        alias = G._grouped_indep_variance_basis_gram(D, terms, [Z[1], Z[1]])
        @test !alias.valid && alias.rank == 3 && isinf(alias.condition)
        @test_throws ArgumentError G._grouped_indep_variance_profile_objective(
            Y, D[:, [1,1]], terms, Z; selected=(1,1), fixed_variance=0.0)

        θ = [0.2, -0.3, log(0.2), log(0.3), log(0.4), log(0.5), log(0.6)]
        full = G._grouped_gaussian_objective(Y, D, terms, Z)
        for j in eachindex(θ)
            reduced = G._grouped_profile_drop_coordinate(θ, j)
            @test G._grouped_profile_evaluator_vector(reduced, length(θ), j,
                exp(2θ[j])) ≈ θ atol=1e-15 rtol=0
        end
        for source in 1:2, trait in 1:2
            j = 2 + 2(source - 1) + trait
            reduced = G._grouped_profile_drop_coordinate(θ, j)
            adapter = G._grouped_indep_variance_profile_objective(Y, D, terms, Z;
                selected=(source, trait), fixed_variance=exp(2θ[j]), evaluator_placeholder=500.0)
            @test adapter.selected_full_index == j
            @test adapter.selected_label == "$(terms[source].name).log_sd[$trait]"
            @test adapter.objective(reduced) ≈ full(θ) atol=1e-12 rtol=0
        end
        @test_throws BoundsError G._grouped_profile_drop_coordinate(θ, 0)
        @test_throws ArgumentError G._grouped_indep_variance_profile_objective(
            Y, D, terms, Z; selected=(true, 1), fixed_variance=0.0)
        for (index, v, x) in ((0, 1.0, 0.0), (3, 1.0, 0.0), (1, NaN, 0.0),
                              (1, -1.0, 0.0), (1, Inf, 0.0), (1, 0.0, Inf))
            @test G._grouped_profile_evaluator_vector([x], 2, index, v) === nothing
        end
    end

    @testset "Balanced random intercept, likelihood and refit history" begin
        # Four group means, each with within-group deviations (-0.5, 0, 0.5).
        # Within and between sums of squares are 2 and 15. The corresponding
        # covariance eigenvalues are a = residual variance and b = a + 3v.
        unit = repeat(1:4; inner=3)
        Y = reshape(unit .- 2.5 .+ repeat([-0.5, 0, 0.5], 4), 1, :)
        terms = [GroupingTerm(:unit; mode=:indep)]
        fit = G.fit_grouped_gaussian(Y; terms, unit, start=[0.0, log(7/6)/2, log(0.5)])
        @test fit.converged
        adapter(v) = G._grouped_indep_variance_profile_objective(Y, fit.mean_design,
            terms, fit.incidences; selected=(1,1), fixed_variance=v)
        for v in (0.0, nextfloat(0.0), 1e-30, 7/6, 19/12)
            a, β = 0.36, 0.2
            b = a + 3v
            x = [β, log(a)/2]
            obj = adapter(v)
            @test obj.selected_covariance(x) == v
            @test isequal(obj.selected_coordinate(x), iszero(v) ? missing : log(v)/2)
            @test obj.objective(x) ≈ (12log(2π) + 8log(a) + 4log(b) +
                2/a + (15 + 12β^2)/b)/2 atol=1e-12 rtol=0
            grad = G._grouped_profile_gradient(obj.objective, x)
            @test grad.steps == cbrt(eps()) .* max.(1, abs.(x))
            @test grad.components ≈ [12β/b, 8 - 2/a + a*(4/b - (15 + 12β^2)/b^2)] atol=1e-8 rtol=0
        end
        failed = G._grouped_profile_gradient(x -> x[1] > 0 ? G._NLL_SENTINEL : 0.0, [0.0])
        @test isnan(only(failed.components)) && isinf(failed.maximum)

        # R dense references from chol(a*I + v*tcrossprod(Z)), profiled over a.
        # gllvmTMB R/fit-multi.R integrates b_fix for Gaussian REML. Julia's
        # grouped fit is ML. Integrate its intercept here using 1'V^-1 1 = 12/b.
        @test -fit.loglik ≈ 14.125596633941148 atol=1e-12 rtol=0
        function reml(v)
            obj = adapter(v).objective
            return a -> obj([0.0, log(a)/2]) + log(12 / ((a + 3v)*2π))/2
        end
        @test reml(19/12)(0.25) ≈ 13.719756614316985 atol=1e-12 rtol=0
        @test reml(0.0)(17/11) ≈ 19.24502658206355 atol=1e-12 rtol=0
        restricted = map(0.8:0.1:1.2) do scale
            v = scale * 19/12
            opt = Optim.optimize(reml(v), 0.01, 5.0, Optim.Brent())
            @test Optim.converged(opt)
            Optim.minimum(opt)
        end
        @test restricted[3] ≈ 13.719756614316985 atol=1e-12 rtol=0
        @test restricted[1] > restricted[2] > restricted[3] < restricted[4] < restricted[5]
        @test all(>(0), diff(diff(restricted)))

        ref = G._grouped_profile_refitter(fit, Y)
        @test ref.vhat ≈ 7/6 atol=1e-12 rtol=0
        @test ref.baseline_nll == -fit.loglik
        @test adapter(ref.vhat).objective(ref.full_projection) == ref.baseline_nll
        saved = copy(ref.full_projection)
        ref.full_projection .= NaN
        ref.provenance.response .= NaN
        center = ref.refit(ref.vhat, :center)
        @test center.accepted && center.provenance.response == Y
        @test center.attempts[2].start == saved
        @test center.objective_nll ≈ ref.baseline_nll atol=1e-12 rtol=0
        # Local concavity on this grid only. Variance profiles need not be
        # globally concave. Each side has a separate warm-start history.
        for direction in (-1, 1)
            first = ref.refit((1 + 0.1direction)*ref.vhat, :probe)
            @test first.accepted && !first.attempts[1].attempted
            @test first.provenance.side === (direction < 0 ? :lower : :upper)
            first_min = copy(first.reduced_minimizer)
            first.reduced_minimizer .= NaN
            second = ref.refit((1 + 0.2direction)*ref.vhat, :probe)
            @test second.accepted && second.attempts[1].start == first_min
            @test center.objective_nll < first.objective_nll < second.objective_nll
            @test second.objective_nll - first.objective_nll > first.objective_nll - center.objective_nll
            @test second.objective_nll == minimum(a.objective_nll for a in second.attempts if a.accepted)
        end
        for v in (0.0, nextfloat(0.0), 1e-30)
            point = ref.refit(v, :boundary)
            @test point.accepted && point.provenance.fixed_variance == v
            @test point.objective_nll ≈ 19.117102564065366 atol=1e-10 rtol=0
            @test ismissing(point.selected_coordinate) == iszero(v)
            @test all(isfinite, point.evaluator_vector)
        end
        @test G._grouped_profile_refitter(fit, Y; selected=(UInt(1), UInt(1))).selected_full_index === 2
        for field in (:beta, :parameter_labels, :term_covariances)
            stale = deepcopy(fit)
            if field == :beta
                stale.beta[1] += 1
            elseif field == :parameter_labels
                stale.parameter_labels[2] = "cluster.log_sd[1]"
            else
                stale.term_covariances[1][1,1] *= 2
            end
            @test_throws ArgumentError G._grouped_profile_refitter(stale, Y)
        end
    end

    @testset "Sparse marginal and conditional mean versus dense Kronecker" begin
        phy(Q, ld, nodes) = PrecisionPhy(length(nodes), size(Q,1), sparse(Q),
            ld, 1.0, nodes, string.(axes(Q,1)))
        Y = [0.3 -0.4; 0.1 0.6; -0.7 0.2; 0.3 0.1]
        L = [0.8 0.0; -0.35 0.45]
        ψ, U = [0.45, 0.81], [0.0, 0.17]
        function check_marginal(pp, ids, σ², C)
            shared = kron(L*L' + Diagonal(U), σ² .* C[ids,ids])
            V = cholesky(Symmetric(shared + kron(Diagonal(ψ), I(4))))
            α = V \ vec(Y)
            ll = -(length(Y)*log(2π) + logdet(V) + dot(vec(Y), α))/2
            args = (; species_id=ids, sigma2_phy=σ², phylo_unique_variance=U)
            result = G._multivariate_phylo_precision_evaluate(Y, pp, L, ψ; args..., return_fitted=true)
            @test result.loglik ≈ ll atol=1e-10 rtol=0
            @test vec(result.fitted) ≈ shared*α atol=1e-10 rtol=0
            @test G.multivariate_phylo_precision_loglik(Y, pp, L, ψ; args...) == result.loglik
            return result
        end

        # gllvmTMB 0a46dda92, R/phylo-tree-precision.R, correlation=FALSE,
        # tree ((a:h,b:h):1,c:0.5). Path sums avoid inverting the stiff Q.
        for h in (0.25, 2.0^-40)
            w = 1/h
            Q = [1+2w -w -w 0; -w w 0 0; -w 0 w 0; 0 0 0 2]
            pp = phy(Q, log(2.0) - 2log(h), [2,3,4])
            result = check_marginal(pp, [2,1,2,3], 0.73, [1+h 1 0; 1 1+h 0; 0 0 0.5])
            if h == 2.0^-40
                # R dense determinant and solve with the same tip paths.
                @test result.loglik ≈ -7.738883028590422 atol=1e-10 rtol=0
                @test result.fitted[1,1] ≈ -0.08452886784348448 atol=1e-10 rtol=0
            end
            @test Matrix(pp.Q) == Q
        end
        δ = 2.0^-34
        ρ = 1 - δ
        pair = phy([1.0 -ρ; -ρ 1.0], log(δ) + log(2-δ), [1,2])
        check_marginal(pair, [1,2,2,1], δ, [1.0 ρ; ρ 1.0] ./ (δ*(2-δ)))

        # Small skew is rounded symmetrically. A singular prior must fail
        # even when adding the observation precision would hide it.
        rounded = map((-4e-11, 4e-11)) do skew
            pp = phy([2.0 -1+skew; -1-skew 2.0], log(3.0), [1,2])
            check_marginal(pp, [1,1,2,2], 1.0, [2.0 1; 1 2] ./ 3)
        end
        @test rounded[1] == rounded[2]
        for Q in ([2.0 -1; -0.9 2], [1.0 -1; -1 1], [1.0 NaN; NaN 1], [1.0 0; 0 -0.01])
            @test_throws ArgumentError G.multivariate_phylo_precision_loglik(
                Y[1:2,:], phy(Q, 0.0, [1,2]), L, ψ)
        end
        unit = phy(ones(1,1), 0.0, [1])
        @test G.multivariate_phylo_precision_loglik(fill(1e160,1,1), unit, zeros(1,1),
            [1e300]) ≈ -(log(2π) + log(1e300) + 1e20)/2 rtol=1e-14
        @test_throws ArgumentError G.multivariate_phylo_precision_loglik(
            ones(1,1), unit, ones(1,1), [big"1e-10000"])
        @test_throws ArgumentError G.multivariate_phylo_precision_loglik(
            ones(1,1), unit, ones(1,1), [1.0]; phylo_unique_variance=[big"1e-10000"])

        # With a nearly exact observation it is the original tip coordinate
        # that is well determined. A sum of two increments would lose rank.
        strong = phy([2.0 -1; -1 1], 0.0, [2])
        @test G.multivariate_phylo_precision_loglik(ones(1,1), strong, ones(1,1),
            [1e-20]) ≈ -(log(4π) + 0.5)/2 atol=1e-12 rtol=0
    end

    @testset "R ordiplot scores at fixed Gaussian parameters" begin
        # Reuse the R outputs in fixtures/parity_ext_ordination_pins_1208
        # (generate.R). Holding the parameters fixed isolates the score solve.
        for (id, k) in (("gauss", 1), ("gauss_k2", 2))
            csv(name; skip=0) = readdlm(joinpath(@__DIR__, "..", "fixtures",
                "parity_ext_ordination_pins_1208", id * "_" * name * ".csv"),
                ',', Float64; skipstart=skip)
            Y = permutedims(csv("Y"; skip=1))
            S, L = csv("ordiplot_scores"), csv("ordiplot_loadings")
            lb, σ = vec(csv("loglik_beta")), only(csv("sigma_eps"))
            model(A) = G.GaussianPerVarFit(lb[2:end], A, fill(σ^2,size(Y,1)), lb[1], false, 0)
            fit = model(L)
            raw = ordiplot(fit, Y; rotate=false)
            @test raw.species == L
            @test maximum(abs, raw.sites - S) < 1e-12
            @test raw.axis_prop ≈ vec(csv("axis_prop")) atol=1e-12 rtol=0
            o = ordination(fit, Y)
            @test size(o.rotation) == (k,k)
            @test o.rotation' * o.rotation ≈ I atol=1e-12
            @test o.sites * o.species' ≈ S*L' atol=1e-11 rtol=0
            @test G._procrustes_align(o.sites, S) ≈ S atol=1e-12 rtol=0
            flip = Diagonal([(-1.0)^j for j in 1:k])
            flipped = ordination(model(L*flip), Y; rotate=false)
            @test flipped.sites ≈ S*flip atol=1e-12 rtol=0
            @test flipped.sites * flipped.species' ≈ S*L' atol=1e-11 rtol=0
            rotated, T = G._varimax_rotation(L)
            @test T'T ≈ I atol=1e-12
            @test (raw.sites*T)*rotated' ≈ S*L' atol=1e-11 rtol=0
            # stats::varimax(L, normalize=TRUE), the gllvmTMB loading rotation.
            expected = k == 1 ? ones(1,1) : [0.7640298609878000 -0.6451808827909914;
                                              0.6451808827909914  0.7640298609878000]
            @test T ≈ expected atol=1e-12 rtol=0

            mask = trues(size(Y))
            mask[:,1] .= false
            mask[1,2] = false
            Ym = Matrix{Union{Missing,Float64}}(Y)
            Ym[.!mask] .= missing
            Y[.!mask] .= NaN
            masked = ordiplot(fit, Y; mask, rotate=false)
            @test masked.sites[1,:] == zeros(k)
            A = L[2:end,:]
            @test masked.sites[2,:] ≈ (A'A + σ^2*I) \ (A'*(Y[2:end,2] - lb[3:end])) atol=1e-12
            @test ordiplot(fit, Ym; rotate=false).sites == masked.sites
            @test ordination(fit, Ym).sites == ordination(fit, Y; mask).sites
            @test all(isfinite, ordiplot(fit, Ym).axis_prop)
        end
    end

    @testset "Axis shares are invariant to common changes of units" begin
        fit = G.GaussianPerVarFit(zeros(2), Matrix{Float64}(I,2,2), ones(2), 0.0, false, 0)
        Y = [2.0 -2 0 0; 0 0 1 -1]
        for scale in (1e-200, 1.0, 1e200), rotate in (false, true)
            out = ordiplot(fit, scale .* Y; rotate, biplot=false)
            @test out.axis_prop ≈ [0.8, 0.2] atol=1e-14 rtol=0
            @test size(out.species) == (0,2) && isempty(out.species_labels)
        end
        for rotate in (false, true)
            @test ordiplot(fit, fill(0.2, 2, 3); rotate).axis_prop == [0.5, 0.5]
            large = [1.0e308 1.2e308 1.4e308 1.6e308; 0.0 0 0 0]
            @test ordiplot(fit, large; rotate).axis_prop == [1.0, 0.0]
        end
        @test ordiplot(fit, Y[:,1:1]).axis_prop == [0.5, 0.5]
    end

    @testset "Three axes, including fewer sites than axes" begin
        fit = G.GaussianPerVarFit(zeros(3), Matrix{Float64}(I,3,3), ones(3), 0.0, false, 0)
        Y = [1.0 3 1 -2 0; -2 1 0 0 1; 0 2 1 -1 3]
        for n in (1, 2, 5)
            data = Y[:, 1:n]
            o = ordination(fit, data)
            @test size(o.rotation) == (3,3)
            @test o.rotation' * o.rotation ≈ I atol=1e-12
            @test o.sites * o.species' ≈ data'/2 atol=1e-12 rtol=0
            shares = ordiplot(fit, data).axis_prop
            @test length(shares) == 3 && sum(shares) ≈ 1
            @test issorted(shares; rev=true)
        end
        # The alignment removes translation and admits reflections. Recover
        # its transform from the full-rank scores to check orthogonality.
        sites = ordination(fit, Y).sites
        aligned = G._procrustes_align(sites .+ 5, Y'/2)
        R = sites \ aligned
        @test R'R ≈ I atol=1e-12
        @test aligned ≈ Y'/2 atol=1e-12 rtol=0
    end
end
