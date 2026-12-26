# Structured covariance builders for non-tree random effects.
#
# The Gaussian GLLVM marginal likelihood (likelihood.jl) accepts any p × p
# positive-definite species covariance Σ_phy via the keyword argument of the
# same name. The functions here build Σ_phy from coordinates (spatial) or a
# precomputed relatedness / genomic-relationship matrix (animal model); both
# produce a Symmetric{Float64, Matrix{Float64}} that can be passed directly
# to fit_gaussian_gllvm as Σ_phy.
#
# References:
#   - Cressie 1993 (spatial covariance functions)
#   - Stein 1999 (Matérn class; interpolation of spatial data)
#   - Henderson 1984; Lynch & Walsh 1998 (animal model / GRM)
#   - Hadfield & Nakagawa 2010 JEB appendix (the Σ_phy entry point in this pkg)

using LinearAlgebra
using SpecialFunctions: besselk

# Euclidean distance between rows `i` and `j` of `coords`. Subtracting in the element type
# of `coords` wrapped around for unsigned integers (`0x01 - 0x05 == 0xfc`) and for narrow
# signed integers once a difference left their range, so the covariance was wrong with no
# error. Converting to Float64 first rounds an Int64 above 2^53 (time stamps in nanoseconds,
# say) before the subtraction. So integers and rationals are subtracted exactly and the
# difference is converted to (at least) Float64; other types are converted first.
const _Int64OrNarrower = Union{Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64}
_coord_diff(a::_Int64OrNarrower, b::_Int64OrNarrower) = Float64(Int128(a) - Int128(b))
_coord_diff(a::Union{Integer, Rational}, b::Union{Integer, Rational}) =
    convert(promote_type(typeof(a), typeof(b), Float64), big(a) - big(b))
function _coord_diff(a, b)
    T = promote_type(typeof(a), typeof(b), Float64)
    return convert(T, a) - convert(T, b)
end
_coord_distance(coords, i, j) = norm(_coord_diff.(view(coords, i, :), view(coords, j, :)))

_finite_cov_value(x) = x isa Real && !(x isa Bool) && isfinite(x)

"""
    spatial_cov(coords::AbstractMatrix;
                kernel   = :exponential,
                range,
                smoothness = 1.5,
                sill   = 1.0,
                nugget = 1e-6) -> Symmetric{Float64, Matrix{Float64}}

Build a p × p positive-definite spatial covariance matrix from `coords`
(p × d, each row is one location in d-dimensional space).

Both dimensions must be nonempty. Coordinates and numeric parameters must be
finite real numbers, excluding booleans. Only Matérn uses `smoothness`.
Kernel names also accept strings, ignoring case and surrounding whitespace.

Supported `kernel` values:

- `:exponential` — `sill * exp(−d / range)`. Equivalent to Matérn with ν = 0.5.
- `:gaussian`    — `sill * exp(−(d / range)²)`. Infinitely differentiable, often
  over-smooth in practice.
- `:matern`      — Matérn covariance with smoothness parameter `smoothness` (ν).
  Uses the standard form via `besselk` (SpecialFunctions.jl):
      C(d) = sill * 2^{1−ν} / Γ(ν) * (√2ν · d / range)^ν · K_ν(√2ν · d / range)
  For ν = 0.5 this reduces to the exponential kernel exactly (verified in tests).
  Common practical choices: ν = 0.5 (exponential), 1.5 and 2.5. Use `:gaussian` for the infinite-smoothness limit.

`nugget` is added to every diagonal entry to ensure strict positive-definiteness.

Returns a `Symmetric{Float64}` suitable for passing as `Σ_phy` to
`fit_gaussian_gllvm`.
"""
function spatial_cov(coords::AbstractMatrix;
                     kernel    = :exponential,
                     range::Real,
                     smoothness::Real = 1.5,
                     sill::Real       = 1.0,
                     nugget::Real     = 1e-6)
    p, ndim = size(coords)
    p > 0 && ndim > 0 || throw(ArgumentError("coords must have at least one row and one column"))
    if kernel isa AbstractString
        name = lowercase(strip(kernel))
        kernel = name == "exponential" ? :exponential :
                 name == "gaussian" ? :gaussian :
                 name == "matern" ? :matern : kernel
    end
    _finite_cov_value(range) && range > 0 ||
        throw(ArgumentError("range must be finite and positive; got $range"))
    _finite_cov_value(sill) && sill > 0 ||
        throw(ArgumentError("sill must be finite and positive; got $sill"))
    _finite_cov_value(nugget) && nugget ≥ 0 ||
        throw(ArgumentError("nugget must be finite and non-negative; got $nugget"))
    if kernel === :matern
        _finite_cov_value(smoothness) && smoothness > 0 ||
            throw(ArgumentError("Matérn smoothness ν must be finite and positive; got $smoothness"))
    end
    all(_finite_cov_value, coords) ||
        throw(ArgumentError("coords must be finite real numbers excluding booleans"))

    T = promote_type(eltype(coords), typeof(range), typeof(smoothness), typeof(sill), typeof(nugget), Float64)
    C = Matrix{T}(undef, p, p)

    if kernel === :exponential
        @inbounds for j in 1:p, i in 1:p
            d = _coord_distance(coords, i, j)
            C[i, j] = sill * exp(-d / range)
        end
    elseif kernel === :gaussian
        @inbounds for j in 1:p, i in 1:p
            d = _coord_distance(coords, i, j)
            C[i, j] = sill * exp(-(d / range)^2)
        end
    elseif kernel === :matern
        ν = smoothness
        @inbounds for j in 1:p, i in 1:p
            d = _coord_distance(coords, i, j)
            if d == 0.0
                C[i, j] = sill
            else
                x = sqrt(2ν) * d / range
                # Standard Matérn: C(d) = sill * 2^{1-ν}/Γ(ν) * x^ν * K_ν(x)
                C[i, j] = sill * (2.0^(1.0 - ν) / gamma(ν)) * x^ν * besselk(ν, x)
            end
        end
    else
        throw(ArgumentError(
            "Unknown kernel :$kernel. Supported: :exponential, :gaussian, :matern"))
    end

    # Add nugget to diagonal for SPD.
    @inbounds for i in 1:p
        C[i, i] += nugget
    end

    return Symmetric(C)
end

"""
    relatedness_cov(A::AbstractMatrix; jitter = 1e-6) -> Symmetric{Float64, Matrix{Float64}}

Validate and return a p × p relatedness / genomic-relationship matrix (GRM) as
a `Symmetric{Float64}` suitable for passing as `Σ_phy` to `fit_gaussian_gllvm`.

The animal model uses the same covariance structure as the phylogenetic GLLVM —
the only difference is that Σ_phy is a relatedness matrix rather than a
phylogenetic variance-covariance matrix. `A` must be a precomputed square,
(approximately) symmetric positive-semidefinite matrix. Typical sources:

- Pedigree-based numerator relationship matrix (NRM) from pedigree tools such
  as R packages `kinship2`, `nadiv`, or `MCMCglmm`.
- Genomic relationship matrix (GRM) from marker-based estimation (e.g.
  `rrBLUP::A.mat`, `AGHmatrix`, PLINK `--make-grm`).

This function does NOT parse a pedigree or compute a GRM from raw markers —
supply a precomputed matrix.

Steps applied:
1. Check that `A` is nonempty and square and `jitter` is non-negative.
   Both must contain only finite real values, excluding booleans.
2. Symmetrize: `A_sym = (A + A') / 2`.
3. Add `jitter` to the diagonal for strict positive-definiteness (tolerates
   near-PSD GRMs that fail `cholesky` due to floating-point rounding).

A `jitter = 1e-6` is sufficient for typical NRM/GRM matrices whose diagonal
entries are ~1–2. Increase if `fit_gaussian_gllvm` reports a Cholesky failure.
"""
function relatedness_cov(A::AbstractMatrix; jitter::Real = 1e-6)
    m, n = size(A)
    m == n || throw(ArgumentError(
        "Relatedness matrix must be square; got $(m) × $(n)"))
    m > 0 || throw(ArgumentError("Relatedness matrix must be nonempty"))
    _finite_cov_value(jitter) && jitter ≥ 0 ||
        throw(ArgumentError("jitter must be finite and non-negative; got $jitter"))
    all(_finite_cov_value, A) ||
        throw(ArgumentError("Relatedness matrix A must contain finite real numbers excluding booleans"))

    # Symmetrize to neutralise floating-point asymmetry from pedigree tools. Work in (at least)
    # Float64, as documented: in the element type of a Float32 matrix the jitter was rounded,
    # and lost entirely beside a diagonal of 64 or more. Convert before adding: `A + A'` wrapped
    # around for a narrow integer matrix (an Int8 diagonal of 100 came back as -28).
    T = promote_type(eltype(A), typeof(jitter), Float64)
    A_T = convert(AbstractMatrix{T}, A)
    A_sym = (A_T + A_T') ./ 2

    # Add jitter for strict PD.
    @inbounds for i in 1:m
        A_sym[i, i] += jitter
    end

    return Symmetric(A_sym)
end
