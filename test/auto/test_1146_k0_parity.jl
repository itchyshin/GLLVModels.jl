# K = 0 (no latent factor) in the Gaussian fitters and the two random-slope fitters
# (refs #1146). Expected values come from closed forms (least squares, and the Laplace
# value of a Poisson random intercept), from dense multivariate-Normal densities, and from
# the gllvmTMB 0.7.1 log-likelihood reported in the issue.
using GLLVModels, Test, Random, LinearAlgebra, Statistics
using StatsModels: @formula
using SpecialFunctions: logfactorial
import Distributions

const _G1146 = GLLVModels

# The issue's cell `covX_gaussian_d0_n50_p8_s2_none` (8 traits, 50 sites, one covariate).
const _X1146 = [
    -1.3379663512365119, -0.1555800695816777, 0.5262630963950521, 0.4789314788617402,
    -0.6021990298222832, -0.8982567299373841, 0.6892983078175156, -0.4744782289317837,
    0.554322777307606, -0.5708303645453789, 1.2802434749996434, 0.970861721241379,
    -0.4507336234575033, 0.9027912816055108, 1.602824930648667, 1.4335331113152157,
    0.28076677234850256, -1.639787541806492, -1.3768932007194226, 1.177148610802539,
    -0.7669228458260707, 1.2448553604885402, 0.8161721282687535, -0.5959650748484621,
    -1.1129629173180817, -0.11956826792109221, -0.0350891930274008, 0.6887640261290949,
    -0.2704055352829626, 0.8329264133582427, -1.932024285367249, -0.6757919243246944,
    -0.3444256435756316, -1.012349567158774, 1.1652227517743023, -0.11639406502242185,
    0.22051520085806844, -0.1665902442796374, -1.4365896673807526, 0.30037715619355454,
    2.08502531451279, 1.1244710525533679, -1.3729825419787591, 0.6675689968263183,
    -0.3061365525454722, 0.24462898305272174, 0.8050874282978963, -0.8615805051624255,
    0.46294794882538515, -0.027768976555308522]
const _Y1146 = permutedims(reshape([
    -1.9805874027631094, -1.3881514639634598, -0.48363056572934665, 0.3772997775224658,
    -1.331842679655845, -1.3249769212704776, 0.40848873388736767, -0.7518402352873441,
    -0.9978991436536738, -0.9852744345446459, 0.2571546240436117, -0.3424535198829882,
    -0.7565462411684225, 0.0007325744945721469, -0.12067447115229404, 0.35788881974491704,
    -0.5629889021427857, -0.22693443121355505, -1.8513466064819672, -0.5562172943108357,
    -0.5343505187668265, 0.27835731529298785, 0.3091709265212048, -1.7188980269283811,
    -1.5736493525298099, -0.6398320613012397, -0.9638948161400711, -0.27902706317708903,
    0.06694675661366367, 0.22921123101367286, -1.5812455924160327, -1.8920311423652367,
    -1.1138505594283323, -1.4714162120246463, 0.33888425634766567, -1.2570213585811754,
    -0.36469135295500643, 0.1529303809474879, -2.2757517723706973, -0.7375845233993173,
    0.35379157888600365, -0.5891604542887197, -1.8116947498612772, -0.29767531631837746,
    -1.3212790884790333, -0.4923626341653183, -1.2483180428246416, -1.0762489937699289,
    -0.5211298216326958, -0.4247758707050068, -0.12013519482274898, 0.24678026809245707,
    1.4306643277765554, 0.8361898661514569, 0.044256458785306485, -0.3788874483380624,
    -0.024700564775168243, 0.031603455666501995, 1.04194811675431, 0.07348676951624317,
    0.48344013763448485, 0.7694907091300897, -0.6749326589046006, 0.7186682889876097,
    0.9886318853248871, -0.3175222847790564, 1.271189201091961, -1.5696382623947254,
    -0.004506842880024453, 0.5248329282067147, -0.2558851948775433, 0.3897476541305588,
    0.21975385705605804, 0.3827112089273943, -0.9270283017107498, -0.3103738851631874,
    -0.06779389185388418, 0.4362582927322626, -0.973491835913961, 0.8682566524881774,
    -0.19784456719317522, -0.01360647540216034, 0.5034469312273087, 0.10116127285540105,
    1.176360323250515, 0.3490493733138443, 0.5492626196228481, 0.510114999926851,
    -0.7732267083003506, 0.5519673632724034, 0.8165667035310065, -0.35666286153766946,
    -0.7588048093353651, -0.015146333511667553, 0.501599987627406, -0.11527153350828612,
    1.287705781155358, 0.07498499629097105, -0.5170119485437035, 0.23138213768342503,
    -0.04742062868825653, -0.09136222510515746, 1.818932984636879, 1.9947537919047398,
    0.9817997291169708, -0.5343278833150564, 1.0118792807791976, -0.06407416952942302,
    1.6284528534326075, 1.41408217757166, 1.5394242683274335, 1.3392967125639508,
    1.241276059859004, 1.5124872472027562, 2.6207551674344036, 0.6799802640165066,
    1.0499637044072, 0.43049055827772315, -0.17951566458725476, 1.3249346116839975,
    0.5233769569261546, 0.8508883047663424, 1.0014804345174504, -0.03312621153734702,
    -0.6465876912494467, 0.486512545993679, 0.940601537957268, 0.7867252025028694,
    0.3375078275427915, 1.2438741710171015, -0.12086131372178824, 1.142264540778473,
    0.715900697728305, 0.027271516902534654, 1.4080890782991662, 0.3828087853887726,
    0.6392982743413502, 0.35480812743398504, -0.8006899441677949, 1.6066839140473477,
    2.0892965163136297, 1.2286325097853799, -0.6282386875670515, 0.39927277389757854,
    1.3839749682816258, 1.5758683854144762, 1.0613291370285245, 0.9237265723931396,
    0.5641692310491366, 0.2775424138628293, -0.6988305765992697, 0.8940133876721328,
    0.36695380960062784, 0.5438392752920244, 0.2881602494143184, 0.5788410235699024,
    1.0840976712092496, 0.9203664595200393, 1.2307304164595685, -0.027619660967208137,
    1.2904223688832834, 1.4728425923767177, 0.04389416869041518, 1.3319939196465798,
    1.3018256838438806, 1.4432770531916148, 1.1715467996884024, -0.34181753273255855,
    0.016071176824705186, 1.9774458590217918, -0.34387875499346127, 0.6356504617739342,
    1.9712894161702477, 0.613241984277934, 0.1131943635419464, 0.41660952188547623,
    -0.01839891042541808, 0.9479623017738, 0.942362680107444, 1.2138473771039213,
    0.38469396306794845, 0.609798075303067, 0.1694395615699642, -0.08601930026683283,
    1.5794875866000564, 0.2882028817746077, 0.8039815733202541, 0.9395859634231756,
    1.8103116240506971, 1.625803631833482, 2.138053540533103, 2.0543506827089244,
    -0.5172393428308163, 1.5108192597424657, -0.09876934626362144, 1.3136886828829173,
    0.5825249551351768, -0.3273907618303644, 0.18023505911790183, 0.7024043800148166,
    -1.1337418946733546, -0.6328616293146828, -0.27399597046307955, 0.36073075916720165,
    -0.6256860465168486, -1.1271357480279374, -0.20336936205996925, 0.12335234979726817,
    -0.4929957290301511, -1.0768148979500127, 0.8875825547900518, 0.5569272896481549,
    -0.7677370408875257, 0.3475674576796446, 0.5019504853280211, 0.018070129653456446,
    -0.8770983206768336, -1.9531308006722479, -0.3819277164149669, -0.037815907889257455,
    -0.04201326951829398, -0.015417741039943061, -0.639685821110607, -0.04620608135509363,
    -0.14027558652203598, -0.33992833715632337, -0.4240754613826271, -0.391870997059739,
    -1.4689971679220533, -0.13827603672506025, -1.305114801292838, -0.9764352886246934,
    -0.6148480826418005, -1.069185113239489, 0.37072848957128435, -0.8190626933243167,
    -0.6777297097526951, -0.060246110136181696, -1.5862002068609766, 0.34857010384784687,
    1.3534294874702173, -0.24952112982486307, -1.1928030269736807, 0.11856627712804063,
    -0.37798781466575904, 0.35344794457786544, 0.06975630633552464, -0.7744477669503839,
    0.09071550685584606, 0.2028868969901954, 0.15417061485760736, -0.26561180104669996,
    0.5678694031514686, 0.35003054535440686, -0.8048475267599964, -0.08140898411947957,
    1.394766671418859, 0.08974349958227729, 0.01157259998581961, -0.6813522892328707,
    1.1656762791193138, 0.553969645630481, 0.047264877580120705, 0.6303348028246006,
    1.9874203862666833, 0.3559728513312501, 0.4386617707272479, -0.6797561513559837,
    -0.31868674757151805, 1.1639489033033399, -0.45250117250636496, 0.5847797900307707,
    1.634986872788046, -0.34565656587621957, -0.8007172987781612, -0.16800916224808032,
    0.0278610578256622, 0.7080016117680424, -0.38099580671696964, 1.1358183437794238,
    -1.7880213714999174, 0.5464660355048221, 0.09514464103293677, -0.024689770672502165,
    0.7704898354077319, 0.15781116454494826, 0.8689119103767315, -0.15094813894360615,
    0.06896892914047831, 0.3264569900512906, 1.3292444160642045, -0.0768899125334046,
    -1.0599138142509823, 0.2828622974651301, -0.27451888240425304, 0.06917301062222653,
    1.4823076330384999, 1.0882570765671897, 0.48317088683991655, 0.28527730899787146,
    -0.426593660676177, 1.6114365710354959, 2.4483140718557532, 1.371637520618458,
    0.7463851916744095, 1.1638920836945317, 2.004689673780442, 2.2771772031020334,
    1.1055515075677853, 1.5359836206306228, 1.563957224400811, 2.683540600383589,
    1.2374149322172587, 2.6298663877477666, 2.357454773197689, 1.784894655623357,
    1.430108508085099, 0.3763713493202805, 0.6939767323322964, 1.8494626089245894,
    1.4653703569555974, 2.223660907437928, 3.138988731114442, 1.0797585060884618,
    0.3679697715189465, 1.560695696447008, 0.8739604226131916, 2.1040153918213473,
    1.4115008889228369, 1.1199938840899168, 1.2392283928885268, 1.3473112312788864,
    1.155599484744225, 0.1815830107359493, 2.3396053054284223, 0.18138551811986714,
    1.5715052390524844, 0.9869712944699331, 0.8400957228081439, 1.1108002677120292,
    1.4701625478450275, 2.661912227796985, 0.5642802738312004, 1.4813450057126591,
    0.031815397638860654, 1.9198973447572558, 1.696726358628696, 0.6112660496252437,
    2.126190678568443, 1.7668992241124684, -1.0505034099093056, -0.6611972904165502,
    1.071210995586426, -0.5068736569968855, -0.3713414454774959, -0.49562453547080415,
    0.7690479056390667, 0.176264411321012, 0.22329510574434236, -0.6448802742286046,
    0.10635737300398129, 0.6837225206196672, -0.41169316429616987, 1.4416493531861234,
    -0.07367447449788722, 0.544575946231336, -0.09321367713883011, -1.0297231738000565,
    0.14827062926937973, 0.8087935455193997, -0.7630305662179195, 0.7833228567619923,
    0.227973529187026, -0.3551175080129524, 0.28501841081060175, 0.720233254163559,
    0.6069471951132877, 0.6350754711317748, 0.33762648815305263, 0.8003085540504873,
    -1.02828752564732, -0.6703627886473581, -0.06411363148192221, -0.23813462904960983,
    0.9144348353076874, -0.3630129696594989, 0.2642639523695572, -0.6812647855663123,
    -0.9243950622282391, 0.14006865035800456, 1.4296424896423008, 0.34155841784550234,
    -0.6096688430968374, 0.5677888319182194, -0.4211065914450244, -0.0776011703828296,
    -0.5599915201511214, -0.44083193319637637, 0.9434224194868503, 0.026905220918192883], 50, 8))

# Gaussian log-likelihood of residuals `R` at their maximum-likelihood common variance.
_iid_ll(R) = (N = length(R); -N / 2 * (log(2pi * sum(abs2, R) / N) + 1))

# Dense log-density of vec(R) under N(0, V).
function _mvn_ll(r, V)
    F = cholesky(Symmetric(V))
    return -(length(r) * log(2pi) + logdet(F) + dot(r, F \ r)) / 2
end

function _cov_design_1146(x, p)
    n = length(x)
    X = zeros(p, n, 2p)
    for t in 1:p, s in 1:n
        X[t, s, t] = 1.0
        X[t, s, p + t] = x[s]
    end
    return X
end

_msg1146(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end

@testset "K = 0 fits (#1146)" begin
    rng = MersenneTwister(1146)
    p, n = 5, 40
    Y = randn(rng, p, n) .+ (1:p)

    @testset "gllvmTMB logLik on the issue's data" begin
        P, N = size(_Y1146)
        X = _cov_design_1146(_X1146, P)
        fit = fit_gaussian_gllvm(_Y1146; K = 0, X = X)
        D = hcat(ones(N), _X1146)
        B = D \ _Y1146'
        R = _Y1146' - D * B
        @test fit.converged
        @test fit.logLik ≈ -287.4118822 atol = 1e-6      # gllvmTMB 0.7.1
        @test fit.logLik ≈ _iid_ll(R) atol = 1e-8
        @test coef(fit) ≈ vcat(B[1, :], B[2, :]) atol = 1e-8
        @test fit.pars.σ_eps ≈ sqrt(mean(abs2, R)) rtol = 1e-8
        @test dof(fit) == 2P + 1
        # the formula route builds the same trait intercepts and a shared slope
        ff = gllvm(@formula(y ~ 1 + x), _Y1146, (; x = _X1146);
                   family = Distributions.Normal(), K = 0)
        xc = _X1146 .- mean(_X1146)
        Yc = _Y1146 .- mean(_Y1146; dims = 2)
        b = sum(Yc * xc) / (P * sum(abs2, xc))
        @test ff.converged
        @test ff.logLik ≈ _iid_ll(Yc .- b .* xc') atol = 1e-8
    end

    @testset "zero-mean and trait-intercept fits have the closed form" begin
        f0 = fit_gaussian_gllvm(Y; K = 0)                 # zero mean: σ_eps is the only parameter
        @test f0.converged
        @test f0.logLik ≈ _iid_ll(Y) atol = 1e-9
        @test f0.pars.σ_eps ≈ sqrt(mean(abs2, Y)) rtol = 1e-12
        @test size(f0.pars.Λ) == (p, 0)
        @test f0.pars.θ_packed ≈ [log(f0.pars.σ_eps)]
        @test dof(f0) == 1
        @test fit_gaussian_gllvm(Y; K = 0, X = zeros(p, n, 0)).logLik ≈ f0.logLik atol = 1e-9
        @test fit_gaussian_gllvm(round.(Int, Y); K = 0).logLik ≈ _iid_ll(round.(Y)) atol = 1e-9

        fi = fit_gllvm(Y; family = Distributions.Normal(), K = 0)
        R = Y .- mean(Y; dims = 2)
        @test fi.converged
        @test fi.logLik ≈ _iid_ll(R) atol = 1e-8
        @test coef(fi) ≈ vec(mean(Y; dims = 2)) atol = 1e-8
        @test fit_gllvm(Y; family = Distributions.Normal(), num_lv = 0).logLik ≈ fi.logLik
        # one species
        y1 = Y[1:1, :]
        @test fit_gllvm(y1; family = Distributions.Normal(), K = 0).logLik ≈
            _iid_ll(y1 .- mean(y1)) atol = 1e-8
        # Lognormal is a Gaussian fit of log(Y)
        L = exp.(R)
        @test fit_gllvm(L; family = _G1146.Lognormal(), K = 0).loglik ≈
            _iid_ll(log.(L) .- mean(log.(L); dims = 2)) - sum(log, L) atol = 1e-8
    end

    @testset "other covariance blocks without a unit-tier factor" begin
        # W tier only: the same model as a single-tier K = 1 fit
        fw = fit_gaussian_gllvm(Y; K = 0, K_W = 1)
        @test fw.logLik ≈ fit_gaussian_gllvm(Y; K = 1).logLik atol = 1e-5
        # phylogenetic block only: the stored parameters reproduce the dense density
        S = [exp(-abs(i - j) / 2) for i in 1:p, j in 1:p]
        fp = fit_gaussian_gllvm(Y; K = 0, K_phy = 1, Σ_phy = S)
        V = kron(ones(n, n), (fp.pars.Λ_phy * fp.pars.Λ_phy') .* S) + fp.pars.σ_eps^2 * I
        @test fp.logLik ≈ _mvn_ll(vec(Y), V) atol = 1e-6
        @test fp.logLik > fit_gaussian_gllvm(Y; K = 0).logLik
    end

    @testset "mask, missing and offset" begin
        M = trues(p, n); M[1, 3] = M[4, 10] = M[5, 40] = false
        Ym = Matrix{Union{Missing, Float64}}(Y); Ym[.!M] .= missing
        O = 0.3 .* randn(rng, p, n)
        E(o) = [Y[t, s] - o[t, s] - mean((Y .- o)[t, M[t, :]]) for t in 1:p for s in 1:n if M[t, s]]
        fm = fit_gllvm(Y; family = Distributions.Normal(), K = 0, mask = M)
        @test fm.converged
        @test fm.logLik ≈ _iid_ll(E(zeros(p, n))) atol = 1e-8
        @test fit_gllvm(Ym; family = Distributions.Normal(), K = 0).logLik ≈ fm.logLik atol = 1e-8
        fo = fit_gllvm(Y; family = Distributions.Normal(), K = 0, mask = M, offset = O)
        @test fo.logLik ≈ _iid_ll(E(O)) atol = 1e-8
        @test nobs(fm) == count(M)
        @test size(getLV(fm, Y; mask = M)) == (n, 0)
        @test predict(fo, Y; mask = M, offset = O) ≈ coef(fo) .+ O atol = 1e-8
        @test all(isfinite, residuals(fm, Y; mask = M)[M])
        @test size(simulate(fm, n; rng = rng)) == (p, n)
        ci = confint(fm, Y; mask = M)
        @test all(isfinite, ci.lower) && all(isfinite, ci.upper)
        # zero mean: no nuisance parameter is left when σ_eps is profiled
        fz = fit_gaussian_gllvm(Y; K = 0, mask = M)
        @test fz.logLik ≈ _iid_ll(Y[M]) atol = 1e-8
        cz = confint(fz, Y; mask = M, method = :profile)
        @test only(cz.lower) < only(cz.estimate) < only(cz.upper)
    end

    @testset "post-fit methods" begin
        fit = fit_gllvm(Y; family = Distributions.Normal(), K = 0)
        σ = fit.pars.σ_eps
        mu = repeat(mean(Y; dims = 2), 1, n)
        k = p + 1
        @test loglikelihood(fit) == fit.logLik
        @test dof(fit) == k
        @test aic(fit) ≈ -2 * fit.logLik + 2k
        @test bic(fit, Y) ≈ -2 * fit.logLik + k * log(n * p)
        @test size(getLoadings(fit)) == (p, 0)
        @test size(getLV(fit, Y)) == (n, 0)
        @test size(rotation(fit)) == (0, 0)
        @test predict(fit, Y) ≈ mu atol = 1e-8
        @test fitted(fit, Y) ≈ mu atol = 1e-8
        @test residuals(fit, Y) ≈ (Y .- mu) ./ σ rtol = 1e-6
        @test size(simulate(fit, 7; rng = rng)) == (p, 7)
        @test sigma_y_site(fit) ≈ σ^2 * I(p)
        @test _G1146.correlation(fit) ≈ I(p)
        # no unit tier: NaN, the convention for a tier without loadings; 0 of the site variance
        @test all(isnan, _G1146.communality(fit))
        @test _G1146.communality(fit; denominator = :site) == zeros(p)
        @test occursin("K=0", summary(fit)) && occursin("K=0", sprint(show, fit))
        @test occursin("latent factors K = 0", sprint(show, MIME("text/plain"), fit))
        @test occursin("K", sprint(show, MIME("text/plain"), summary(fit, Y)))

        # Wald: SE(β_t) = σ/√n and SE(log σ) = 1/√(2np), the exact observed information
        V = vcov(fit, Y)
        @test sqrt.(diag(V)) ≈ vcat(fill(σ / sqrt(n), p), 1 / sqrt(2n * p)) rtol = 1e-6
        ci = confint(fit, Y)
        @test ci.lower[1:p] ≈ coef(fit) .- 1.959963984540054 * σ / sqrt(n) rtol = 1e-6
        # profile: n p log(1 + d²/(p σ²)) = χ²₁ quantile for an intercept
        pr = confint(fit, Y; method = :profile)
        d = σ * sqrt(p * expm1(3.841458820694124 / (n * p)))
        @test pr.upper[1:p] ≈ coef(fit) .+ d atol = 1e-3
        @test pr.lower[1:p] ≈ coef(fit) .- d atol = 1e-3
        bt = confint(fit, Y; method = :bootstrap, n_boot = 20, seed = 1)
        @test all(isfinite, bt.lower)

        # the zero-mean fit has one parameter: nothing is left to optimise in its profile
        f0 = fit_gaussian_gllvm(Y; K = 0)
        c0 = confint(f0, Y; method = :profile)
        s = only(c0.upper) / f0.pars.σ_eps
        @test n * p * (2log(s) + s^-2 - 1) ≈ 3.841458820694124 atol = 5e-3
        @test all(isfinite, confint(f0, Y).lower)
        @test predict(f0, Y) == zeros(p, n)
    end

    @testset "R bridge, d = 0" begin
        b = bridge_fit(; y = Y, family = "gaussian", d = 0,
                       options = Dict("ci_method" => "wald"))
        fi = fit_gllvm(Y; family = Distributions.Normal(), K = 0)
        @test b.loglik ≈ fi.logLik atol = 1e-8
        @test b.df == p + 1
        @test size(b.loadings) == (p, 0)
        @test b.alpha ≈ coef(fi) atol = 1e-8
        bx = bridge_fit(; y = _Y1146, family = "gaussian", d = 0, X = _cov_design_1146(_X1146, 8))
        @test bx.loglik ≈ -287.4118822 atol = 1e-6
    end

    @testset "Gaussian random slopes" begin
        grp = repeat(1:8, inner = 5)
        x = randn(rng, n)
        Z = hcat(ones(n), x)
        b = [0.9 0.0; 0.4 0.6] * randn(rng, 2, 8)
        Yg = 0.5 .* randn(rng, p, n) .+ sum(Z' .* b[:, grp]; dims = 1)
        dense(σ, S) = _mvn_ll(vec(Yg),
            kron([grp[i] == grp[j] ? dot(Z[i, :], S, Z[j, :]) : 0.0 for i in 1:n, j in 1:n],
                 ones(p, p)) + σ^2 * I)
        fit = fit_gaussian_random_slope(Yg, grp, Z; K = 0)
        @test fit.converged
        @test size(fit.Λ) == (p, 0)
        @test fit.loglik ≈ dense(fit.σ_eps, fit.Σ_b) atol = 1e-7
        # a maximum: the dense likelihood falls in every direction
        for h in (-0.02, 0.02)
            @test dense(fit.σ_eps * (1 + h), fit.Σ_b) < fit.loglik
            for D in ([1.0 0; 0 0], [0 0; 0 1.0], [0 1.0; 1.0 0])
                @test dense(fit.σ_eps, fit.Σ_b + h .* D) < fit.loglik
            end
        end
        @test dof(fit) == 1 + 3
        @test aic(fit) ≈ -2fit.loglik + 8
        @test occursin("K=0", sprint(show, fit))
        for r in slope_sd_ci(fit, Yg, grp, Z)
            @test 0 < r.lower < r.estimate < r.upper
        end
        # q = 1 with an intercept design equals the grouped-intercept marginal
        f1 = fit_gaussian_random_slope(Yg, grp, ones(n, 1); K = 0)
        @test f1.loglik ≈ gaussian_grouped_intercept_loglik(Yg, grp, zeros(p, 0), f1.σ_eps,
                                                            sqrt(f1.Σ_b[1, 1])) atol = 1e-8
    end

    @testset "Poisson random slopes" begin
        ng = 10
        grp = repeat(1:ng, inner = 4)
        u = 0.7 .* randn(rng, ng)
        Yp = [rand(rng, Distributions.Poisson(exp(1 + 0.1t + u[grp[s]]))) for t in 1:p, s in 1:n]
        fit = fit_poisson_random_slope(Yp, grp, ones(n, 1); K = 0)
        @test fit.converged
        @test size(fit.Λ) == (p, 0)
        @test dof(fit) == p + 1
        # Laplace value from the closed-form pieces: group mode by Newton on one scalar
        s2 = fit.Σ_b[1, 1]
        lap = sum(1:ng) do g
            y = Yp[:, grp .== g]; S = sum(y); m = size(y, 2) * sum(exp, fit.β)
            v = 0.0
            for _ in 1:100
                v -= (S - m * exp(v) - v / s2) / (-m * exp(v) - 1 / s2)
            end
            sum(y .* fit.β) + S * v - m * exp(v) - v^2 / (2s2) -
                sum(logfactorial, y) - log(1 + s2 * m * exp(v)) / 2
        end
        @test fit.loglik ≈ lap atol = 1e-6
        # random intercept and slope: the marginal at the returned parameters
        Z = hcat(ones(n), randn(rng, n))
        f2 = fit_poisson_random_slope(Yp, grp, Z; K = 0)
        Lb = Matrix(cholesky(Symmetric(f2.Σ_b)).L)
        @test random_slope_marginal_loglik_laplace(Distributions.Poisson(), Yp, ones(Int, p, n),
            Z, zeros(p, 0), f2.β, Lb, [findall(==(g), grp) for g in 1:ng]) ≈ f2.loglik atol = 1e-6
        @test f2.loglik >= fit.loglik - 1e-3
        @test occursin("K=0", sprint(show, f2))
        @test isfinite(bic(f2, Yp))
    end

    @testset "still refused" begin
        x = randn(rng, n, 1); grp = repeat(1:8, inner = 5); Z = ones(n, 1); C = abs.(round.(Int, Y))
        for K in (-1, p + 1)
            @test occursin("K must lie in 0:p", _msg1146(() -> fit_gaussian_gllvm(Y; K = K)))
        end
        @test_throws ArgumentError fit_gaussian_random_slope(Y, grp, Z; K = -1)
        @test_throws ArgumentError fit_poisson_random_slope(C, grp, Z; K = -1)
        # `false == 0`: a Bool is not a rank (#1294)
        @test occursin("Bool", _msg1146(() -> fit_gaussian_gllvm(Y; K = false)))
        @test occursin("Bool", _msg1146(() -> fit_gaussian_random_slope(Y, grp, Z; K = false)))
        @test occursin("Bool", _msg1146(() -> fit_poisson_random_slope(C, grp, Z; K = false)))
        # nothing for the predictor or the quadrature to act on
        @test occursin("X_lv", _msg1146(() -> fit_gaussian_gllvm(Y; K = 0, X_lv = x)))
        @test occursin("aghq", _msg1146(() -> fit_gaussian_gllvm(Y; K = 0, aghq = 3)))
    end
end
