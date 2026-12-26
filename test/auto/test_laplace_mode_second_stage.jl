using GLLVModels, Test, Distributions, LinearAlgebra, StableRNGs

# The shared Laplace mode search (`_laplace_mode`, families/laplace.jl) ended off the mode
# for NB2, Gamma, Exponential, Beta and Binomial/cloglog sites: at the 100-iteration cap, or
# in a cycle of unchecked small steps where the observed curvature is more than twice the
# Fisher weight. `laplace_loglik_site` then returned a finite value that is not the Laplace
# value (-578.33 for -52.11 on the third case below). The cases are fixed data; `zref` and
# `vref` come from an independent optimiser of the same log posterior (Nelder-Mead, then
# BFGS to a gradient of 1e-12), not from the package's own search.

const _LM2 = GLLVModels

function _lm2_gradnorm(fam, y, n, Λ, β, link, z; mask = nothing, weights = nothing)
    η = _LM2._clamp_eta.(β .+ Λ * z)
    μ = _LM2._clamp_mu.(Ref(fam), _LM2.linkinv.(Ref(link), η))
    me = _LM2.mu_eta.(Ref(link), η)
    s = _LM2._glm_score.(Ref(fam), μ, n, me, y)
    mask === nothing || (s = ifelse.(mask, s, 0.0))
    weights === nothing || (s = weights .* s)
    return maximum(abs, Λ' * s .- z)
end

const _LM2_CASES = [
    # Binomial/cloglog, loading sd 3, K = 1: main returned -8.094154 (|grad| 0.0841)
    (fam = Binomial(), link = CLogLogLink(), y = [1, 1, 0, 0, 0, 0],
     Λ = [-3.5351923830578973; -3.4431991818418615; 2.302054446950624; -0.10891762796855649; -5.356018421373396; -6.009670391469294;;],
     β = [0.6349802612151073, 1.277912717268667, 1.6369862936958155, -0.7743273555667554, -1.8081518876912288, -0.5742375019387634],
     zref = [-0.13084604652692505], vref = -8.095695620758303),
    # NB2/log, loading sd 1, K = 2: main returned -16.213209 (|grad| 0.000564)
    (fam = NegativeBinomial(2.0, 0.5), link = LogLink(), y = [0, 231, 0, 2, 0, 0],
     Λ = [2.4475388822547375 1.3196058726440134; -1.1372593925333938 -0.7494239019798072; 1.4562652090353718 2.536334384871541; -0.5918857545373124 1.1630240019507436; 1.2939897304924342 0.4240095840783681; 0.4864355113519057 0.5520765641974041],
     β = [1.9186963747106085, 0.13662361384974256, 0.8725657405742224, -0.4804517435140063, 1.4211833365346849, -0.88180887225165],
     zref = [-3.1953792277739104, -1.1567867081709926], vref = -16.213164684681352),
    # NB2/log, loading sd 3, K = 1: main returned -578.328804 (|grad| 54.1)
    (fam = NegativeBinomial(2.0, 0.5), link = LogLink(), y = [1623, 0, 7148, 0, 4, 1269],
     Λ = [-2.3390500646166004; 4.302067916110005; -7.224386842826072; 3.600303022365808; -0.5148301490891938; -2.84401431114442;;],
     β = [0.9763497995813637, -0.9380631962322779, 1.6831904702808553, 0.19064460496371163, -0.2053347772765685, -0.37412445235440805],
     zref = [-2.31964659947196], vref = -52.1131880614796),
    # NB2/log, loading sd 3, K = 1: main returned -122.527372 (|grad| 23.1)
    (fam = NegativeBinomial(2.0, 0.5), link = LogLink(), y = [149, 0, 0, 5633, 0, 0],
     Λ = [2.05805045000157; -3.0443255720627382; -2.535113758827708; 4.930307771778694; -1.308795838445978; -1.5890828450482566;;],
     β = [-0.21281233630200255, 0.28335815433968453, -0.5559941928561984, -0.9027798384419576, 2.582722678877454, -1.5817321655324863],
     zref = [2.0771392301862073], vref = -21.297257855736845),
    # Gamma/log, loading sd 1, K = 1: main returned -6.839902 (|grad| 0.000396)
    (fam = Gamma(2.0, 1.0), link = LogLink(), y = [0.31240658728728016, 0.4587253485260019, 2.2853100988673543, 0.044798046124719264, 58.39507600476379, 0.022942990650893915],
     Λ = [0.1534318089038935; -0.06415438824384365; -0.27867080587153725; -1.9689159338469768; 1.3353722266107266; -1.9336128838147215;;],
     β = [-1.359783707898746, -0.28123201018247546, 1.5843478356309142, 0.3710201917004413, 0.18300990891699717, -0.576215965219245],
     zref = [1.9603200300603982], vref = -6.839897711199746),
    # Gamma/log, loading sd 3, K = 1: main returned -92.083638 (|grad| 38.6)
    (fam = Gamma(2.0, 1.0), link = LogLink(), y = [18.432380769146587, 0.9542283786277467, 588.8916221622521, 8.791700256621622, 7.051386421917901, 322.6548532072216],
     Λ = [1.348846548461002; 0.5779527625891209; 7.301555113576688; 1.9595098269846383; 1.2302420651460437; 5.657033603278188;;],
     β = [1.9282792436455987, 0.03043203599864253, 0.0008280414822438305, 0.7874637443944166, 1.1384771761855634, 0.2852727568705932],
     zref = [0.8957685490948013], vref = -26.65062564101695),
    # Exponential/log, loading sd 1, K = 2: main returned -14.518433 (|grad| 0.00567)
    (fam = Exponential(1.0), link = LogLink(), y = [9.534198529045828, 73.65232375082905, 1.7461079070123025, 0.45207878309048627, 0.15084172215651787, 0.04365552789623944],
     Λ = [-1.7454207300896984 -0.18574627817431452; -0.5278437104310038 -2.049975141422774; 0.28989768881031885 0.5950919803461439; 0.6466982722919761 1.2550415461651454; -0.10464712291017597 0.4312149465809086; -1.0920342427873457 0.33415117735914746],
     β = [0.23401394962320704, 0.5923832053586175, 0.33712636344328445, 0.018185446218049215, -1.6934676120186185, -1.4578490234534955],
     zref = [-0.5839569908436861, -1.1322295316256037], vref = -14.518218203051301),
    # Exponential/log, loading sd 3, K = 2: main returned -260.534690 (|grad| 38.3)
    (fam = Exponential(1.0), link = LogLink(), y = [238.81719967746523, 1136.7292155173743, 2.228270130191433, 7.278035468311104, 4844.839537053786, 7.260287171346881],
     Λ = [-4.610004157637402 -2.5819385370237873; -4.33714823340752 -3.658691387547569; -0.2962100682442083 -1.7094889901678778; 3.818935877017873 -7.159781321942026; -0.19714049803969957 -8.003365205356623; 1.77786547589483 -1.5575450646404634],
     β = [0.27836190318366544, 0.40411249658992604, -0.24069441067299832, -1.7180030067496408, 1.223558185086798, 1.6974866972192704],
     zref = [-0.689489292174264, -0.8854122856275837], vref = -37.28985289716099),
    # Beta/logit, loading sd 1, K = 2: main returned 6.469653 (|grad| 0.002)
    (fam = Beta(5.0, 1.0), link = LogitLink(), y = [0.48816677207505405, 0.5316200960351964, 0.9087829617989068, 0.14954723667432682, 0.24014949510281952, 1.0e-6],
     Λ = [-0.13449709276903762 -0.6844053706598875; 1.359870065915987 -0.7644292043735299; 0.04976918106706507 0.1667902975924313; -0.12983619122689083 -0.6379646453839913; 1.3043459971426559 -0.3182199203792793; 0.7949158453353248 1.5046260360133152],
     β = [0.05441919428301433, 0.4377767923359498, 0.796830310534881, -1.315688459606136, -2.9223619208173184, -0.8021748398642553],
     zref = [-0.578190944949142, -1.0903342907164333], vref = 6.46978274329974),
]

@testset "Laplace mode search reaches the mode (second stage)" begin
    @testset "fixed sites against an independent optimiser: case $i" for (i, c) in enumerate(_LM2_CASES)
        n = ones(Int, length(c.y))
        z = _LM2._laplace_mode(c.fam, c.y, n, c.Λ, c.β, c.link)
        @test _lm2_gradnorm(c.fam, c.y, n, c.Λ, c.β, c.link, z) < 1e-6
        @test isapprox(z, c.zref; atol = 1e-6)
        @test isapprox(_LM2.laplace_loglik_site(c.fam, c.y, n, c.Λ, c.β, c.link), c.vref; atol = 1e-7)
        # the public marginal over two copies of the site
        Y2 = hcat(c.y, c.y)
        @test isapprox(_LM2.marginal_loglik_laplace(c.fam, Y2, ones(Int, size(Y2)), c.Λ, c.β, c.link),
                       2 * c.vref; atol = 2e-7)
    end

    @testset "random sites: every mode has a zero gradient" begin
        fams = [(NegativeBinomial(2.0, 0.5), LogLink()), (Gamma(2.0, 1.0), LogLink()),
                (Exponential(1.0), LogLink())]
        draw(f::NegativeBinomial, μ, rng) = rand(rng, NegativeBinomial(f.r, f.r / (f.r + μ)))
        draw(f::Gamma, μ, rng) = rand(rng, Gamma(shape(f), μ / shape(f)))
        draw(::Exponential, μ, rng) = rand(rng, Exponential(μ))
        for (fam, link) in fams, sd in (1.0, 3.0), K in (1, 2)
            rng = StableRNG(20261214)
            p = 6
            nbad = 0
            for _ in 1:100
                Λ = sd .* randn(rng, p, K)
                β = randn(rng, p)
                zt = randn(rng, K)
                y = [draw(fam, exp(clamp(β[t] + dot(Λ[t, :], zt), -8, 8)), rng) for t in 1:p]
                n = ones(Int, p)
                z = _LM2._laplace_mode(fam, y, n, Λ, β, link)
                g = _lm2_gradnorm(fam, y, n, Λ, β, link, z)
                (isfinite(g) && g < 1e-5) || (nbad += 1)
            end
            @test nbad == 0
        end
    end

    @testset "mask and weights on a site that needs the second stage" begin
        c = _LM2_CASES[3]
        p = length(c.y)
        n = ones(Int, p)
        # dropping a cell by mask = removing its row
        mask = trues(p); mask[2] = false
        keep = findall(mask)
        z = _LM2._laplace_mode(c.fam, c.y, n, c.Λ, c.β, c.link; mask = mask)
        @test _lm2_gradnorm(c.fam, c.y, n, c.Λ, c.β, c.link, z; mask = mask) < 1e-6
        v_mask = _LM2.laplace_loglik_site(c.fam, c.y, n, c.Λ, c.β, c.link; mask = mask)
        v_drop = _LM2.laplace_loglik_site(c.fam, c.y[keep], n[keep], c.Λ[keep, :], c.β[keep], c.link)
        @test isapprox(v_mask, v_drop; atol = 1e-7)
        # the masked cell's placeholder is not read
        y2 = copy(c.y); y2[2] = 10^6
        @test _LM2.laplace_loglik_site(c.fam, y2, n, c.Λ, c.β, c.link; mask = mask) == v_mask
        # weight 2 on a cell = that row twice; weight 0 = the row dropped
        w = ones(p); w[1] = 2.0; w[2] = 0.0
        zw = _LM2._laplace_mode(c.fam, c.y, n, c.Λ, c.β, c.link; weights = w)
        @test _lm2_gradnorm(c.fam, c.y, n, c.Λ, c.β, c.link, zw; weights = w) < 1e-6
        dup = vcat(1, keep)
        v_w = _LM2.laplace_loglik_site(c.fam, c.y, n, c.Λ, c.β, c.link; weights = w)
        v_dup = _LM2.laplace_loglik_site(c.fam, c.y[dup], n[dup], c.Λ[dup, :], c.β[dup], c.link)
        @test isapprox(v_w, v_dup; atol = 1e-7)
    end

    @testset "derivative through the second stage" begin
        c = _LM2_CASES[4]
        n = ones(Int, length(c.y))
        f(b) = _LM2.laplace_loglik_site(c.fam, c.y, n, c.Λ, b, c.link)
        g_ad = _LM2.ForwardDiff.gradient(f, c.β)
        h = 1e-5
        g_fd = map(eachindex(c.β)) do t
            e = zeros(length(c.β)); e[t] = h
            (f(c.β .+ e) - f(c.β .- e)) / (2h)
        end
        @test all(isfinite, g_ad)
        @test isapprox(g_ad, g_fd; rtol = 1e-5, atol = 1e-6)
    end
end
