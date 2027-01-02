# PR 2 review findings, settled

Status, 30 December 2026: every item below is fixed, written down as a limit, or deferred to a later pull request. The fixes
were rechecked twice by reviewers who had not written them; the last review found nothing important. The text from "Maths" down is the first review as
written, about the earlier source. "<scratch>" in it was a temporary folder.

| First review | Level | Settled |
|:--|:--|:--|
| Lost check refuses full-rank models from about 28 traits | blocker | fixed: new generic point |
| Too few probes, and the verdict changing with N (two items) | important | fixed: probes double |
| Ill-conditioned X gives a wrong value | important | fixed: QR solve; condition past 1e10 refused |
| Gradient slow for crossed groupings | important | fixed up to 10 000 columns; limit above |
| Dense or sparse choice ignores N | important | fixed for M; dense C cost is a limit |
| Fixed residual SD cannot be written | important | fixed: `resid = 0` |
| Correlated known sampling covariance | important | deferred to PR 6 |
| Pinned loadings | important | deferred to PR 4 |
| No precision or sparse-factor input | important | deferred to PR 7 |
| Test never checks which parameters and entries are named | important | fixed |
| `params` in rescaled coordinates (two items) | minor | fixed |
| Covariate far from zero reported lost | minor | fixed |
| Discrete non-identifiability passes | minor | limit: the check is local |
| Probe cap with one level and many weights | minor | fixed: probes double |
| L-BFGS units of y; zero start at a saddle (two items) | minor | fixed; `theta0` must be in the units of y |
| `:common` term, covariate near 1e-6, reported absorbed | minor | limit |
| Cholesky drops levels of C | minor | fixed |
| Check log not updated | minor | fixed |

| Second round, on `864d22d229` | Level | Settled |
|:--|:--|:--|
| Exact dependence through a large constant accepted | important | fixed: smallest singular value |
| Uncentred column slope refused as absorbed | important | fixed: centred within level where X allows |
| Dense factor of H builds a huge dense block | important | fixed: solved in chunks |
| Three deferred limits not written down | important | fixed: source header and after-task report |
| After-task report out of date | important | fixed |
| Positions and entries short for far-offset covariates | minor | limit |
| An entry named that is not lost | minor | fixed: all parameters summed |
| Names depend on the random point | minor | fixed: draws pooled |
| Indefinite C accepted | minor | fixed up to a variance ratio of 1e11 |
| Zero-start threshold too small | minor | fixed: 1e-3; see the recheck |
| Tiny fixed variance gives `Inf` | minor | limit |
| X ill-conditioned past Float64 accepted | minor | fixed: refused |
| Surviving faults that change results (unit scaling, C fallback, `:diag` zero start) | minor | fixed: tests added |

| Recheck of those fixes | Level | Settled |
|:--|:--|:--|
| Variance absorbed by a covariate near 1.7e9 accepted | important | fixed: basis of X by Gram-Schmidt, constants first |
| Column slope refused when one trait's covariate is constant | important | fixed: every spanned level is centred |
| Notes claimed more than the source does | important | fixed |
| L-BFGS stops at a zero loading beside a nonzero one | minor | fixed: every small loading is moved |
| Indefinite C accepted at a variance ratio of 1e12 | minor | limit |
| Names short, extra or changing far from zero | minor | limit |
| Loss shared with ML labelled "confounded" (1 of 1,000) | minor | limit |

## Maths

The maths holds. I derived the value, the gradient (every shape, including GS_k, singular C, known variances and q = 0) and the restricted-information null space, and they match the source line by line.

Numerical checks against my own dense code:
- 5,988 random designs, on both the dense and the forced sparse path: worst relative error 1.1e-15 (value), 1.3e-13 (gradient), 2.2e-13 (dS).
- 1,351 balanced crossed ±1 designs: sparse and dense gradients agree to 1.8e-12, and no fill entry was missing from the sparse factor.
- Lost check on 3,987 designs (784 with a loss): no disagreement on whether anything is lost.
- Near the tiny-residual guard, against BigFloat: gradient error stayed small relative to the gradient size.

"Lost exactly when singular at a generic theta" is right for continuous directions in all three shapes, and so is the split between REML-only and ML-also losses. It does not cover discrete non-identifiability.

I found no error in the value or gradient. The lost check has one false refusal worth fixing before PR 3 relies on it, plus three smaller points. I changed nothing in the worktree. My scripts are in <scratch>/review-maths.

### _reml_check refuses identified models when the default probe count is too small

important; confirmed.

`probes = min(npar, 32, max(6, 200_000 ÷ N))` falls to 6 for large N. A term with r levels and rank K needs roughly r*probes >= K, otherwise a spurious null direction appears. The refusal message is also false: it says 'not identified even by maximum likelihood'. This hits terms with few levels and many weights. One case is column coefficients (a MUST PASS category) with 3 traits, 20 covariates and 12,000 sites, which gives 2 losses at 6 probes and 0 at 8 or 12. These designs are unusual, but the spec asks for no false alarms. The source comment says too few probes can only add a false loss; this shows it happens in practice. A likely fix is to raise the floor to about maximum over terms of ceil(K_k / r_k), plus a margin. I did not try the fix.

```julia
using GLLVModels, Random; const G = GLLVModels
rng = Xoshiro(1); N, m = 40000, 8; W = randn(rng, m, N)
M = G._REMLModel(randn(rng, N), ones(N,1), [G._REMLTerm("slopes", ones(Int,N), W)])
length(G._reml_lost(M))              # 2 (default probes = 6); _reml_check throws
length(G._reml_lost(M; probes = 37)) # 0
# Q*Z has smallest singular value 197, so S is identified.

# column coefficients
rng = Xoshiro(2); p,n,m = 3,12000,20; N = p*n; env = randn(rng,m,n)
W = env[:, repeat(1:n, inner=p)]; X = Float64[mod1(i,p)==j for i in 1:N, j in 1:p]
M = G._REMLModel(randn(rng,N), X, [G._REMLTerm("coef", repeat(1:p,n), W)])
for pr in (6,8,12); println(length(G._reml_lost(M; probes=pr, draws=1))); end  # 2, 0, 0
```

### `params` and the loss kind refer to the rescaled coordinates, not the user's theta

minor; confirmed.

`_reml_lost` works after `_reml_basis`. For a :lower term with non-orthogonal weights, B is not diagonal, so positions in the rescaled theta are not positions in the user's theta, although the docstring says they are. `_reml_describe` maps the coefficients back but not `params`. The absorbed/confounded label is decided in the same rescaled coordinates. In the example, the user's intercept loading L21 is the only lost parameter and is absorbed, but the report says 'confounded' and lists the slope loading too. In my fuzz, positions differed from the dense null space in 10 of 784 loss designs. Whether anything is lost, and the S entries named, were right in the cases I looked at. This matters if PR 3 uses `params`.

```julia
using GLLVModels, Random; const G = GLLVModels
rng = Xoshiro(3); N = 30; x = randn(rng,N) .+ 3.0; W = vcat(x', ones(1,N))
M = G._REMLModel(randn(rng,N), ones(N,1), [G._REMLTerm("is", ones(Int,N), W; K=1)])
G._reml_lost(M)  # kind = :confounded, params = [1, 2]
# Own dense Jacobian of K'VK in theta = (L11, L21, log sigma): one lost direction, position [2] only.
# With K = 2: reports [1,2,3]; the dense result is [2,3].
```

### False loss for a random intercept and slope on a covariate far from zero (about 1e9 with spread 100)

minor; confirmed.

`_reml_basis` orthogonalises the weights only if |R[j,j]| > 1e-7 * norm(R[:,j]). Below that ratio the intercept and slope columns stay nearly collinear and the lost check reports a loss on an ordinary 20-group design. The same design passes with offsets 0, 2000, 2.46e6 and 1e8. Unix-time seconds used without centring would hit this. The case is narrow, so documenting it or centring inside the check would be enough.

```julia
using GLLVModels, Random; const G = GLLVModels
n, r = 20, 6; N = n*r
for t0 in (0.0, 1.0e8, 1.7e9)
  rng = Xoshiro(6); t = t0 .+ 100 .* rand(rng,N)
  term = G._REMLTerm("is", repeat(1:n, inner=r), vcat(ones(1,N), t'))
  M = G._REMLModel(randn(rng,N), hcat(ones(N), t), [term])
  println(t0, " ", length(G._reml_lost(M)))  # 0, 0, 1
end
```

### Discrete (non-local) non-identifiability passes the check: two different fits with the same restricted likelihood

minor; confirmed.

The null-space test only detects continuous lost directions. With p = 6 traits, K = 3, per-trait residuals and one observation per unit, (p-K)^2 = p+K. There can then be two separate residual-variance vectors giving the same covariance, and `_reml_lost` returns nothing. This is a known factor-analysis fact, not a coding error. The docstrings and the after-task report should not suggest that passing means the estimate is unique.

```julia
Run <scratch>/review-maths/disc.jl (seed 15; 100 units, p=6, K=3, resid = trait).
psi A = [1.274, 0.755, 0.519, 1.662, 1.945, 0.640]
psi B = [1.457, 0.980, 0.321, 0.820, 2.085, 0.546]
max |Sigma_A - Sigma_B| = 2.2e-11
_reml_value: 941.2589628268007 vs 941.2589628267224
_reml_lost count: 0
```

Not checked: - The L-BFGS reference fit: I read the rescaling and back-transform algebra, but did not test convergence, multiple starts or unit invariance numerically.
- I did not rerun the package or new test files, or any deliberate-fault runs.
- The timing and cost claims.
- Sparse versus dense agreement only up to N = 900. No large sparse fit against a dense value, and no tree or precision-like C at scale.
- In the lost-check fuzz I compared the lost/not-lost flag and the parameter positions, not the kinds or coefficient lists design by design.
- Julia 1.10, and anything outside src/gaussian_reml_general.jl and the helpers it calls.

## Breakage

No blocker found for an internal PR. On the designs I tried, value and gradient match a dense calculation, the sparse and dense paths agree, and the lost-variance check missed nothing in 3,150 random designs. There are three important problems. (1) The value and gradient can be silently wrong when X is ill-conditioned (uncentred polynomials, near-collinear columns). (2) The gradient for large crossed groupings is very slow. (3) The dense/sparse choice ignores N. I would fix (1) before PR 3 relies on this as its reference. All scripts are in <scratch>/review-breakage. The worktree's git status shows only the PR's own files; I wrote nothing in it.

### Ill-conditioned X gives a finite but wrong value and gradient

important; confirmed.

S = E'E + U'U is formed and then Cholesky-factored (src/gaussian_reml_general.jl, lines 283-289), which squares the condition number of X. The constructor accepts these X and _reml_check passes. Against a 300-bit dense calculation (N=120, one site-loading term, q = the columns listed):
- trait intercepts + Julian date + its square: value off by 2.92, gradient entries off by 0.69
- trait intercepts + raw year, year^2, year^3: value off by 4.14
- x2 = x1 + 1e-9*noise: off by 5.22
- x2 = x1 + 1e-7*noise: off by 0.04
- raw year + year^2: off by 4.5e-6 (trait intercepts) to 3.2e-5 (one intercept), above the plan's 1e-8, and L-BFGS ends converged=false
Some neighbouring cases return Inf instead (for example the 1e-10 noise case). The centred year is exact (3e-14).

Suggested fix, tried in scratch for the value only: take logdet and the GLS solve from a QR of vcat(E, U), which are already computed. The errors then fell to between 1e-12 and 9e-6 (Julian 1.2e-8, cubic 3.8e-8). The gradient's Px / cS.U should use the same R. Alternatively, have the constructor refuse or rescale such X.

```julia
run.sh collin.jl. p,n=3,40; site=repeat(1:n,inner=p); trait W (p x N); rng=Xoshiro(5); y=randn(rng,N).+0.8randn(rng,n)[site]; jd=2460000.0 .+ rand(rng,0:365,n)[site]; X=hcat(W', jd, jd.^2); term site loadings K=1; theta=[0.5,0.4,0.3,0.0]. Compare _reml_value with a dense BigFloat value. (The script draws the other covariates first from the same rng, so exact digits depend on that order.)
```

### Gradient cost explodes for crossed groupings with thousands of levels

important; confirmed.

Random crossing of two intercept groupings, value versus value+gradient:
- 1000x1000, N=5000: 0.008 s vs 1.7 s
- 2000x2000, N=10000: 0.035 s vs 15 s
- 4000x4000, N=20000: 0.16 s vs 129 s
The machine load was 25-48, so read the ratios rather than the absolute times. At N=10000, h=4000, one _reml_leverage call (the Takahashi selected inverse) took 9.9 s and one _reml_block_gram call 2.3 s (run once per term), against 0.04 s for the value. _reml_block_gram walks the factor once per level, so it costs about levels x nnz(L). At this rate a 50-gradient L-BFGS fit on the largest case would take well over an hour. Nested and independent-unit designs scale linearly (N=160000, h=64100: 0.21 s).

```julia
run.sh scale.jl and run.sh prof.jl. a=rand(rng,1:n,N); b=rand(rng,1:n,N); _REMLModel(randn(N), ones(N,1), [_REMLTerm("a",a,ones(1,N)), _REMLTerm("b",b,ones(1,N))]); time _reml_value and _reml_value_grad!.
```

### Dense/sparse heuristic ignores N, so fully crossed designs go dense

important; confirmed.

_reml_use_dense returns true when nnz(M'M) > 0.2 h^2, whatever N is. A fully crossed pair of groupings is always about 0.5, so it goes dense and builds an N x h matrix.
- 200x200 (N=40000): value 0.19 s and 542 MB per gradient, against 0.006 s and 61 MB forced sparse
- 500x100 (N=50000): value+gradient 1.14 s and 1.0 GB, against 0.066 s and 68 MB forced sparse
- 1000x1000 (N=1e6): dense=true was confirmed. M alone would be 16 GB (computed, not allocated), while the sparse Zt holds 2e6 entries
A related cost: with a dense C, forming H costs N*(n*K)^2 because the level sums are not aggregated first. With 200 levels, p=5, K=2 and N=80000 one gradient took 5.4 s and 2.1 GB, linear in N.

```julia
run.sh scale.jl (compares M as built with the same M rebuilt with dense=false); run.sh prof.jl (prints M.dense for 1000x1000); run.sh densec.jl.
```

### _reml_lost returns wrong `params` for terms with correlated weights

minor; confirmed.

The check runs in the rebased coordinates (the QR in _reml_basis), and `params` are positions in that parametrisation, not in the user's theta. `coefficients`, the term names and the printed message are mapped back and are fine. In the repro the likelihood changes by +0.13 when parameter 1 moves, and the true null vector is [0, -0.894, 0.447, 0], yet params = [1,2,3]. The fuzz showed 7 such over-reports. Anything in PR 3 that reads params would pin or drop the wrong parameter. Either map params back or document them as rebased.

```julia
W=[1.0 1 1 1 1 1; 1 1 1 1 1 0]; M=_REMLModel(randn(Xoshiro(1),6), zeros(6,0), [_REMLTerm("t2",[1,1,2,2,2,3],W)]); _reml_lost(M)[1].params gives [1,2,3]. Perturb theta=[0.8,0.6,0.4,0.0] in entry 1 and the value changes. (run.sh params_repro.jl)
```

### Probe cap can give a false 'not identified' alarm at large N

minor; confirmed.

probes = max(6, 200000 / N) capped at npar and 32, so at large N only 6 probes are used. For a term with very few levels and many weight rows this is too few. A one-level term with 9 weight rows and q=0 is identified (no loss at N=2000), but at N=40000 it reports 45 of 46 parameters as not identified even by ML, and _reml_check would refuse the model. The design is contrived (it needs levels x probes < m). A floor on probes tied to the largest m would close it.

```julia
run.sh params_repro.jl: m=9; W=vcat(ones(1,N), randn(m-1,N)); _reml_lost(_REMLModel(randn(N), zeros(N,0), [_REMLTerm("t", ones(Int,N), W)])) for N = 2000 and 40000.
```

### L-BFGS result depends on the units of y unless theta0 is rescaled too; a zero start reports converged at a saddle

minor; confirmed.

theta0 is in the original units. With the fixed start (loadings 0.5, log sigma 0), y scaled by 1e4 gives a value 976 worse than at scale 1 (converged=false, loadings/scale 3e5). Scale 1e-8 fails too. Scales 1e2 and 1e-4 reach the optimum but take 422 and 329 iterations instead of 16. With theta0 scaled with y, scales 1e4 and 1e-8 both give 187.587334 in 16 iterations. The docstring's 'does not depend on the units of y' therefore needs 'given a start in the same units', or the start should be floored. Separately, theta0 = all zeros returns converged=true at 67.317 when 64.214 is reachable, because the slope at zero loadings is exactly zero. PR 3's comparisons should not start there.

On ordinary starts I found no false convergence: 141 converged fits, none beaten by more than 1e-3 across 7 other starts. All 13 non-converged fits had a trait residual SD near zero.

```julia
run.sh lb.jl, lb3.jl, lb2.jl, edge.jl. p=4, K=2, n=40 site loadings, y scaled by 1e4, theta0 = zeros(npar) with theta0[1:2] = 0.5.
```

### False 'absorbed' alarm for a :common term whose covariate is about 1e-6

minor; confirmed.

In 3 of 3,150 designs a :common term with weights [1, x], x around 1e-6, was reported absorbed although the dense rank says it is identified. The intercept part is absorbed and the parameter is seen only through x^2 (about 1e-12 relative), so in practice it is hardly estimable. A :common shape ties the units of x to the intercept. This is a threshold choice rather than a clear bug, but the message 'does not change' is not strictly true.

```julia
run.sh lostfuzz.jl 1 150 (case it=112), then run.sh inspect.jl case_1_112.jls; also lostfuzz.jl 2 1500 (it=280, 961, 1338).
```

### Pivoted Cholesky drops levels when C's diagonal spans 1e14 or more in one block

minor; confirmed.

_reml_factor uses tol = 10*n*eps*maximum(diag(B)). With C = D*(0.5I+0.5J)*D and D[1] = sqrt(1e14), F has rank 1 of 20, with a relative reconstruction error of 0.75. Ratios up to 1e13 keep full rank. In my test the value was unaffected (error 1e-11 or less) because the dropped levels carried almost no variance. Such a C is unlikely in practice. Factoring the correlation form of each block would avoid it.

```julia
run.sh cscale.jl: n=20; D=Diagonal([sqrt(1e14); ones(19)]); C=Symmetric(D*(0.5I+0.5ones(n,n))*D); size(_reml_factor(Matrix(C),"x"),2) returns 1.
```

Not checked: - I did not run the package's test files or full suite, Julia 1.10, the docs, Aqua or JET. My probes ran without --check-bounds=yes.
- Lost-variance fuzz: N at most 60 and at most 30 parameters. I did not time _reml_lost with N and parameter count both large, and did not compare the absorbed/confounded labels, only flags and parameter positions.
- Sparse against dense: 600 designs of moderate size only; large fits were timed, not compared.
- I did not check whether the existing gaussian_reml_loglik or AI-REML path has the same ill-conditioned-X weakness.
- I tried the QR remedy on the value only, not on the gradient.
- Timings were taken at machine load 25-48. The 16 GB dense case was not allocated.
- The Totoro suite and opening PR 1 are not part of this step; I did neither.

## Tests and fit for PRs 3 to 8

Not ready as claimed. The value, gradient and public behaviour hold up, and the after-task numbers I reran match. But the "can REML see it" check refuses identified models in two ways, which breaks the spec's "no false alarms" rule, and PR 3 would use it to refuse fits.

Public behaviour is unchanged. Against claude/reml-default-aireml there is one include line plus four new untracked files, and no name collides with existing source. I did not edit the worktree.

Later models that fit this form: per-trait variance, latent+unique, two-level, groupings, per-trait slopes, column coefficients, dense relatedness, coevolution after whitening, diagonal known variances, and trees or general source projections as a dense C. Those that do not, or not at usable cost, are listed in the findings.

### Lost check refuses identified full-rank models once p is about 28

blocker; confirmed.

Design: an unstructured (K = p) grouping term, 60 groups x 2 sites, trait intercepts. It is accepted for p = 10, 16, 20, 24. At p = 28 it reports 314 parameters 'not identified even by maximum likelihood' plus 406 confounded; at p = 32, 223 plus 515. _reml_check throws 'Drop or simplify the named term(s)'. The design is identified: Z has full column rank, so dV = 0 forces dS = 0. More probes do not help (probes = 64 at p = 28 gives 313 and 405). Likely cause: the generic point draws every entry of a lower-triangular L with size 0.5 to 1.5, and such matrices are very ill-conditioned as p grows (cond 123 at p = 10, 1.5e3 at 20, 3.0e4 at 28, 1.1e6 at 32), so the 1e-7 null-space cut-off removes real directions. A generic point with a dominant diagonal would be the thing to try (I did not try it). The test's 'large p' designs use only K = 2, so nothing catches this.

```julia
julia --project=<env>:
using GLLVModels, LinearAlgebra, Random; const G = GLLVModels
p, ng, nrep = 28, 60, 2; ns = ng*nrep
trait = repeat(1:p, ns); site = repeat(1:ns, inner = p); grp = div.(site .- 1, nrep) .+ 1
W = Float64[trait[i] == j for j in 1:p, i in eachindex(trait)]
M = G._REMLModel(randn(Xoshiro(1), p*ns), permutedims(W), [G._REMLTerm("group", grp, W; K = p)])
G._reml_check(M)   # ArgumentError
Scripts: <scratch>/review-tests/fa4.jl and fa5.jl
```

### Lost check verdict flips with sample size: the probe count is capped and shrinks with N

important; confirmed.

probes = min(npar, 32, max(6, 200000 / N)). With few groups and an unstructured S, each probe constrains only (groups - 1) directions, so 6 or 7 probes are too few. The same model is accepted at N = 3000 and refused at N = 28000 and 30000 (p = 10, 2 groups). p = 15 with 3 groups is refused at N = 27000 and 30000. With probes = 32 all of these report 0 losses. The after-task report calls this possible only 'in theory'; it happens. 32 is also a hard cap, so large p with few groups is exposed at small N too (not isolated from the previous finding).

```julia
using GLLVModels, LinearAlgebra, Random; const G = GLLVModels
traitW(t,p) = Float64[t[i]==j for j in 1:p, i in eachindex(t)]
function build(p, ns, ng); trait = repeat(1:p, ns); site = repeat(1:ns, inner=p); W = traitW(trait,p)
  G._REMLModel(randn(Xoshiro(1), p*ns), permutedims(W), [G._REMLTerm("region", mod1.(site,ng), W)]) end
length(G._reml_lost(build(10,300,2)))               # 0
length(G._reml_lost(build(10,3000,2)))              # 1 (55 params 'confounded')
length(G._reml_lost(build(10,3000,2); probes=32))   # 0
Script: <scratch>/review-tests/falsealarm.jl
```

### A fixed residual SD cannot be written

important; confirmed.

Every residual group has a free log sigma, and resid = 0 is refused. The source and kernel fitters (plan PR 6) take sigma_eps_fixed and require it when there is one measurement per group; some meta_V and temporal routes also fix sigma. Passing known = sigma^2 leaves the free sigma in theta, and the check then reports it as not identified. This needs a change to _REMLModel.

```julia
n = 12
G._REMLModel(randn(n), ones(n,1), G._REMLTerm[]; resid = zeros(Int,n), known = fill(0.25,n))
# ArgumentError: resid groups must be 1, 2, ...
M = G._REMLModel(randn(n), ones(n,1), [G._REMLTerm("unit", 1:n, ones(1,n); shape=:common)]; known = fill(0.25,n))
G._reml_lost(M)   # (:not_identified, ["unit","residual"])
```

### Correlated known sampling covariance (meta_V / block_V) cannot be written

important; confirmed.

known is a vector, so only a diagonal sampling variance fits. The package's meta_V takes a full n x n V, and block_V builds correlated blocks. A row-level term with C = V does not work either, because its SD is estimated, not fixed at 1. Plan PR 6 lists meta_V.

```julia
V = block_V(repeat(1:4, inner=3), fill(0.1,12); rho_within = 0.5)
G._REMLModel(randn(12), ones(12,1), G._REMLTerm[]; known = V)
# TypeError: expected AbstractVector{<:Real}, got Matrix{Float64}
```

### Pinned loadings (lambda_constraint) cannot be written

important; confirmed.

_REMLTerm has only :lower, :diag and :common. fit_twolevel_gaussian, and according to its help also fit_gaussian_gllvm, accept lambda_constraint (NaN = free, finite = pinned). Plan PR 4 adds reml = true to these fitters, so it must either extend the term or refuse pins under REML.

```julia
rng = Xoshiro(1); ind = repeat(1:30, inner=4); y = randn(rng,3,120)
f = fit_twolevel_gaussian(y, ind; K_B=2, K_W=1, lambda_constraint=[1.0 0.0; NaN NaN; NaN NaN])
f.Λ_B[1,1]                    # 1.0
fieldnames(G._REMLTerm)       # name, level, W, C, K, shape
```

### No precision or sparse-factor input, so trees at 1,000 species are dense and slow

important; confirmed.

C must be a covariance Matrix{Float64}, and one level per row. The spec says precision-like terms stay sparse, and plan PR 7 wants speed on 1,000 species. A tree with 1,000 species, p = 3, K = 1 (N = 3000) takes the dense path, stores 1.4 million nonzeros in Zt and needs 2.2 s per value+gradient (load average about 35). 250 species takes 21 ms. An SPDE mesh (three nodes per row, sparse Q) can likewise only be passed as a dense C = A Q^-1 A' (inferred from the types, not timed). An estimated range or AR1 parameter also has no place: C is fixed at construction and theta has no slot for it. The plan already expects that addition.

```julia
Script <scratch>/review-tests/later.jl: random ultrametric tree C for 1000 species, M = G._REMLModel(y, permutedims(W), [G._REMLTerm("phylo", sp, W; C=C, K=1)]); M.dense == true; nnz(M.Zt[1]) == 1402968; G._reml_value_grad!(g, θ, M) takes 2222 ms.
```

### The test never checks which parameters or entries the lost report names

important; confirmed.

No assertion reads .params or .coefficients; only term names, kinds and reason words are checked. With the source changed to return params = [] and empty coefficients, the test still passes 445/445. So the spec items 'find single parameters or partial blocks' and 'intercept variance and covariance lost, slope variance not' are not tested against the source; the latter is only checked on the dense side. The current source does print the right entries for the cases I looked at.

```julia
On a scratch copy, in _reml_describe replace `params = sort!(collect(groups[(kind, names)][1])),` with `params = Int[],` and `Dict(n => sort!(collect(s)) ...)` with `Dict(n => Tuple{Int,Int}[] ...)`, then run test_gaussian_reml_general.jl: 445/445. Driver: <scratch>/review-tests/mutrun.py m5
```

### L-BFGS reference reports converged = true at all-zero loadings, far from the optimum

minor; confirmed.

Zero loadings are a stationary point, so a fit started there stops at value 225.25 with converged = true, against 161.64 from a generic start. The report's limits mention local optima and converged = false near a zero variance, not this. PR 3 compares against this reference, so it should not start at zero.

```julia
rng=Xoshiro(5); group=repeat(1:25,inner=6); N=150; x=randn(rng,N); b=randn(rng,25,2)*[1.0 0;0.4 0.6]
y=1 .+ 0.5 .*x .+ b[group,1] .+ b[group,2].*x .+ 0.5 .*randn(rng,N)
M=G._REMLModel(y,[ones(N) x],[G._REMLTerm("slopes",group,permutedims([ones(N) x]))])
G._reml_lbfgs(M,zeros(4))                  # value 225.25, converged true
G._reml_lbfgs(M,[0.5,0.5,0.0,0.0])         # value 161.64
```

### docs/dev-log/check-log.md is not updated

minor; confirmed.

AGENTS.md rule 7 says every meaningful change updates it, and the plan's 'Done' list includes check-log. The PR 1 commits updated it; this change does not.

```julia
cd /Users/z3437171/local-scratch/lanes/gllvm-reml-general && git status --short   # check-log.md not listed
```

Not checked: Reproduced from the report (Julia 1.13.5, one thread, load average about 35):
- New test 445/445. Existing REML tests 258, 23, 17 and 12.
- Faults: 71 (logdet), 3 (scaled gradient) and 59 (no projection). Pre-fix source (src_saved_initial.jl): 443 pass, 2 fail.
- Worst errors on 200 designs: 5e-15 (value) and 4.7e-14 (gradient), within the reported 1e-14 and 1e-13. dS on 600 designs: 8e-13.
- Sparse path: 2 of 200 random designs plus 3 built ones. Lost comparison: 3000 designs, 1282 with a loss, 0 disagreements.
- Timings match the table.

Not checked:
- The 'C ignored in the gradient' fault (10 failures, about 18 min) was not rerun.
- The six large-p no-false-alarm designs were not rerun.
- The full test suite, docs build, Aqua, JET and Julia 1.10.
- No maths review of the gradient beyond the dense comparisons.
- Large sparse fits were not compared with a dense value.
- I wrote no new random search for missed losses; I reran the existing one.
- The likely cause given for the large-p false alarm is an inference, and no fix was tried.
