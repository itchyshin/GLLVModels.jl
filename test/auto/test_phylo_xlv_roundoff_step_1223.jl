using GLLVModels, Test, LinearAlgebra

# refs #1623. The mode search of the phylogenetic xlv Laplace marginals halves a Newton step
# until the log posterior q does not fall (`q1 >= q0`). Near the mode the gain of a step is
# below the rounding error of q while the step is still above `tol`, so the comparison is
# decided by rounding. When it refused all 30 lengths the search returned `nothing`, the
# marginal was -Inf and the packed objective returned its failure value 1e12 at a point
# where the mode exists. A finite-difference gradient that touches such a point is about
# 1e12 / h, and a fit that meets one stops there.
#
# Everything below is fixed: data from integer formulas or stored integers, parameter points
# as literals. No random draw, so Julia versions and processors see the same inputs. The
# reference values are an independent evaluation of the same Laplace marginal in 256-bit
# BigFloat (Newton with the exact Hessian to a step below 1e-55).

const _XR23_TREE = "(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);"
_xr23_bits(h) = reinterpret(Float64, h)

@testset "phylo xlv mode search: the step taken when every length was refused (refs #1623)" begin
    step = GLLVModels._phylo_xlv_roundoff_step
    z = zeros(2, 1); u = zeros(1)
    # grad' delta / 2 = 3.25e-7; the rounding level used is sqrt(eps) * |q0| = 1.5e-6.
    delta = [1e-7, -2e-7, 3e-7]; grad = [1.0, -2.0, 0.5]; q0 = -100.0
    small = (zz, vv) -> [0.1, -0.2, 0.05]
    # The predicted gain is at rounding level, q fell by rounding only, the score shrank:
    # the full step.
    out = step((zz, vv) -> q0 - 1e-13, small, z, u, delta, q0, grad)
    @test out !== nothing
    @test out[1] == reshape([1e-7, -2e-7], 2, 1)
    @test out[2] == [3e-7]
    @test z == zeros(2, 1) && u == zeros(1)                 # inputs are not changed
    @test step((zz, vv) -> q0 + 1.0, small, z, u, delta, q0, grad) !== nothing
    # The step predicts a gain that q can resolve (3.25e-3), yet no length raised q: a
    # real failure, whatever the trial values say.
    @test step((zz, vv) -> q0 - 1e-13, small, z, u, 1e4 .* delta, q0, grad) === nothing
    # q really fell: still a failed search.
    @test step((zz, vv) -> q0 - 1e-3, small, z, u, delta, q0, grad) === nothing
    # The score did not shrink: still a failed search.
    @test step((zz, vv) -> q0 - 1e-13, (zz, vv) -> [1.0, -2.0, 0.5], z, u, delta, q0, grad) === nothing
    @test step((zz, vv) -> q0 - 1e-13, (zz, vv) -> [3.0, 0.0, 0.0], z, u, delta, q0, grad) === nothing
    # Non-finite values never pass.
    @test step((zz, vv) -> -Inf, small, z, u, delta, q0, grad) === nothing
    @test step((zz, vv) -> NaN, small, z, u, delta, q0, grad) === nothing
    @test step((zz, vv) -> q0, (zz, vv) -> [NaN, 0.0, 0.0], z, u, delta, q0, grad) === nothing
    # Two latent columns: delta is ordered site by site, as the mode searches fill it.
    out2 = step((zz, vv) -> q0, (zz, vv) -> zeros(5), zeros(2, 2), zeros(1),
                1e-8 .* [1.0, 2.0, 3.0, 4.0, 5.0], q0, ones(5))
    @test out2[1] == 1e-8 .* [1.0 2.0; 3.0 4.0]
    @test out2[2] == 1e-8 .* [5.0]
end

@testset "NB2 phylo xlv objective: 200 fixed points, none at the failure value (refs #1623)" begin
    # Large overdispersed counts (240 to 1.2 million): each NB2 log-density term then carries
    # a rounding error near 1e-10, so the comparison is decided by rounding from a step of
    # about 1e-5. Before the repair the objective returned 1e12 at 36 to 72 of these 200
    # points, in each of ten configurations (Julia 1.10.12 and 1.13.1, five OpenBLAS core
    # types, x86-64 Linux). Which points fail depends on the configuration; that some do
    # does not.
    phy = GLLVModels.augmented_phy(_XR23_TREE)
    p, n = 6, 30
    Y = [(100_000 + 20_000t) * (1 + mod(37t + 101s + 13t * s, 53))^2 ÷ 500 for t in 1:p, s in 1:n]
    @test sum(Y) == 59215880
    X = reshape([(2s - 31) / 29 for s in 1:n], n, 1)
    nll = th -> GLLVModels._phylo_nb_xlv_nll_packed(th, Y, p, 1, phy, X; q_lv = 1)
    # theta = (beta[1:6], alpha_lv, Lambda[1:6], log r, log sigma2_phy)
    th0 = vcat([12.31, 12.64, 12.57, 12.78, 12.8, 12.99], 0.5, fill(0.3, p), 0.7, -0.7)
    ref0 = 2548.8224978565406                      # BigFloat value at th0
    vals = [nll(th0 .+ 1e-7 .* [mod(k * (i + 2), 11) - 5 for i in eachindex(th0)]) for k in 1:200]
    @test count(==(1e12), vals) == 0
    @test all(isfinite, vals)
    # The BigFloat values over the grid lie within 1.02e-4 of ref0.
    @test maximum(abs, vals .- ref0) < 5e-4
    @test nll(th0) ≈ ref0 atol = 1e-4
    ll0 = GLLVModels._phylo_nb_xlv_marginal_loglik(
        Y, th0[1:p], reshape(th0[(p + 2):(2p + 1)], p, 1), fill(th0[p + 1], 1, 1),
        exp(th0[2p + 2]), exp(th0[2p + 3]), phy, X)
    @test ll0 == -nll(th0)
end

@testset "NB2 phylo xlv objective: the two points of the test_phylo_xlv_verdict.jl:77 failure (refs #1623)" begin
    # Found by repeating test_phylo_xlv_verdict.jl with the starting intercepts moved by
    # 1e-13 (relative): one finite-difference point beside a converged optimum returned
    # 1e12 on Julia 1.10.12 (x86-64 Linux), so the central difference was 5e17. Before the
    # repair the second point fails in all ten configurations named above. The first fails
    # on Julia 1.10.12, and on 1.13.1 only under `--check-bounds=yes`. After it both must
    # be finite everywhere.
    phy = GLLVModels.augmented_phy(_XR23_TREE)
    p, n = 6, 30
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    Y1 = reshape([1,0,0,0,0,0,2,0,0,2,2,0,0,0,0,5,2,0,1,1,1,1,2,1,0,1,6,4,0,0,0,1,1,1,1,1,2,1,2,5,1,0,0,1,0,
                  1,2,2,1,3,1,2,0,0,0,1,0,2,5,0,0,0,0,1,0,4,2,1,3,4,2,1,0,0,0,0,1,4,0,0,3,0,0,0,0,0,1,1,1,0,
                  2,0,1,3,0,0,1,0,0,12,0,1,2,0,0,0,0,0,1,1,0,0,0,0,1,1,0,0,0,1,0,0,2,4,1,2,0,0,0,2,1,0,0,0,1,
                  0,1,1,3,0,2,3,0,2,0,0,0,1,0,7,0,0,1,2,0,3,1,0,1,5,1,0,3,2,0,4,1,1,0,0,1,2,3,1,0,0,0,0,1,7],
                 p, n)
    th1 = _xr23_bits.([0xbfd86dea552824eb, 0xbfed99de70da2eee, 0xbfd231d841ccb863, 0x3fe568cecc36effb,
                       0xbfb3382fecb17d5a, 0xbfc4d2194ecfbacb, 0xbfe74deb5892f66e, 0x3fddcf4e1d61363d,
                       0x3fe16358dc8db8a7, 0x3fe1f89ce5532c11, 0x3fdfd548b28c224c, 0x3fba7fcaa64f2868,
                       0xbfea3c9ddbf44b59, 0x3ff3116c9644e25e, 0xc02f96ca03a80851])
    v1 = GLLVModels._phylo_nb_xlv_nll_packed(th1, Y1, p, 1, phy, X; q_lv = 1)
    @test v1 != 1e12
    @test v1 ≈ 242.53805911301143 atol = 1e-6       # BigFloat value

    Y2 = reshape([0,3,0,1,0,1,2,1,1,1,0,1,0,0,1,0,0,3,0,0,3,2,1,1,2,1,1,0,4,1,0,0,3,1,3,1,1,0,0,0,0,0,0,1,1,
                  1,2,0,1,0,2,0,0,0,0,0,1,0,1,0,0,0,1,4,2,0,1,3,0,3,0,0,1,1,1,0,0,0,2,1,2,1,1,3,1,3,1,0,0,1,
                  3,4,0,1,0,0,0,2,0,0,0,0,0,1,0,0,2,1,5,2,1,1,1,2,2,0,2,2,1,0,2,1,2,2,1,4,1,2,1,0,0,3,0,0,1,
                  1,2,2,1,0,1,2,0,1,6,1,1,7,1,0,2,0,0,9,0,1,0,0,0,0,0,3,1,0,0,0,0,0,0,1,1,2,0,0,0,0,1,1,0,0],
                 p, n)
    th2 = _xr23_bits.([0xbfa93c818e955688, 0xbfb538353c4cd8de, 0xbfa9787292968e2f, 0x3fa125f97fed5613,
                       0xbfd8c4843d66b576, 0xbfa40439f27b0ab1, 0x3fee938c49b917a3, 0x3fe00706f8dbf623,
                       0x3fc2c79ffb1b7903, 0xbfc3eb1fb5a8717c, 0x3fe4b794e16101b2, 0xbfd5e064daaea26e,
                       0xbfb6f6eb3fde246b, 0x3ff6a32106abcec5, 0xc02d5338b2988d1f])
    v2 = GLLVModels._phylo_nb_xlv_nll_packed(th2, Y2, p, 1, phy, X; q_lv = 1)
    @test v2 != 1e12
    @test v2 ≈ 242.98438265939495 atol = 1e-6       # BigFloat value
end

@testset "Poisson, ordinal and Beta phylo xlv objectives: stored points where the search stopped (refs #1623)" begin
    # Parameter points met on fit paths (Poisson, ordinal) or beside an optimum (Beta) of
    # fixed formula data, where the objective returned 1e12 before the repair although both
    # neighbours 1e-6 away in the first coordinate were finite. Which of them fail before
    # the repair depends on the configuration: all five on Julia 1.10.12 with the default
    # and SkylakeX core types, the Poisson and ordinal points on 1.13.1 with the same two,
    # none on 1.13.1 with Haswell, Zen or Sandybridge. Under `--check-bounds=yes` 1.13.1
    # fails in the same pattern as 1.10.12: at least one of the five in every
    # configuration. The check needs no stored value: the objective is smooth, so the value
    # must sit at the mean of its two neighbours.
    phy = GLLVModels.augmented_phy(_XR23_TREE)
    p, n = 6, 30
    X = reshape([(2s - 31) / 29 for s in 1:n], n, 1)
    h = (t, s) -> mod(37t + 101s + 13t * s, 53)
    function between(f, th)
        e = zeros(length(th)); e[1] = 1e-6
        v, vp, vm = f(th), f(th .+ e), f(th .- e)
        @test v != 1e12 && vp != 1e12 && vm != 1e12
        @test abs(v - (vp + vm) / 2) < 1e-6
    end

    Yp = [20 * (1 + h(t, s))^2 ÷ 500 + mod(t + s, 3) for t in 1:p, s in 1:n]
    fp = th -> GLLVModels._phylo_poisson_xlv_nll_packed(th, Yp, p, 1, phy, X; q_lv = 1)
    between(fp, _xr23_bits.([0x400d15534c1e502d, 0x40106784840a7784, 0x400c0c2fd992563a, 0x400f2263c755119a,
                             0x400b5759e731159d, 0x400e775818e181bc, 0xbfc5a7c96a4d034b, 0x401770dffdf21849,
                             0xbfefa68ec0d8d43a, 0x4015c04e03cd7374, 0xc01068d4456dbcb0, 0xc011de20cdb8131f,
                             0xc02262e53e2e6480, 0x4031fea8cae32ef0]))
    between(fp, _xr23_bits.([0x400bf4249ed76132, 0x4010a0f04b5e912b, 0x400b8e7602166719, 0x400fb200fd0310b3,
                             0x4009b264fae6dde1, 0x400ebf5a4087e277, 0xbfcb64f358bfe13c, 0x40392f168cff08ba,
                             0x4032e6c5e8d635b0, 0x401e59d916ae4e1c, 0xc029eab2532c429c, 0xc038dcd535a712f8,
                             0xc0369ab3c30f6050, 0xbff46e6257961dfa]))

    Yo = [1 + h(t, s) ÷ 14 for t in 1:p, s in 1:n]
    fo = th -> GLLVModels._phylo_ordinal_xlv_nll_packed(th, Yo, p, 1, 4, phy, X; q_lv = 1)
    between(fo, _xr23_bits.([0x3fba203ed07ea155, 0x3feea218eeeeb32c, 0x40023facf441b90f, 0xbfd3418ba5af7c5d,
                             0xbfd32ab2306703c9, 0xc00ca90d49140cd0, 0xbfcfee2ae0cae88b, 0xbff11f95e7b743b6,
                             0xc03154895635408b, 0x40177d3d55a90108, 0x40106f435e88ac4e]))

    Yb = [(1 + h(t, s)) / 55 for t in 1:p, s in 1:n]
    fb = th -> GLLVModels._phylo_beta_xlv_nll_packed(th, Yb, p, 1, phy, X; q_lv = 1)
    between(fb, _xr23_bits.([0xbfc185704d74516b, 0x3fc68112dfc7bf0c, 0xbfc30e8643b98060, 0x3f6a332e1b880084,
                             0xbfc2fce4374b3eb4, 0x3f870da714b7156d, 0xbfacc6deef1d6cbe, 0x3fdbe8a2f1282a84,
                             0x3fc9b818e5dbc8aa, 0x3fd6da619887a1f4, 0xbfd955fc014a217d, 0xbfdf485a746d43cd,
                             0xbfbf7513e219fb6c, 0x3ff01b3b23200547, 0xc03241d0fd8ae7a2]))
    between(fb, _xr23_bits.([0xbfc1842947d6f38e, 0x3fc67f024416395a, 0xbfc30a61ad8e9e95, 0x3f6a7aab9ba5c26b,
                             0xbfc2fa41200da677, 0x3f86d1ec586decba, 0xbfaccd2dbb78c2fb, 0x3fdbee18b4be132f,
                             0x3fc9b207666765f2, 0x3fd6db857c141a95, 0xbfd9567b223180ec, 0xbfdf4867c6ac4d4c,
                             0xbfbf7bb2be8dd425, 0x3ff01aa9ece29ea9, 0xc03241c7c4e9a077]))
end
