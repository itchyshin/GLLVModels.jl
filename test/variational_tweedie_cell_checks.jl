using GLLVModels, Test
@testset "Tweedie quadrature and positive-series scores" begin
    GL = GLLVModels
    nodes, weights = GL._gauss_hermite(7)

    # Direct forward summation of the compound Poisson-Gamma expansion.
    function reference_normalizer(y, logphi, p)
        iszero(y) && return zero(y)
        phi = exp(logphi)
        a = (2-p)/(p-1)
        weight = y^a / ((2-p)*phi*((p-1)*phi)^a)
        total, previous = zero(y), zero(y)
        for k in 1:100_000
            term = weight^k * exp(-GL.loggamma(BigFloat(k+1)) - GL.loggamma(k*a))
            total += term
            if term < previous && term <= big"1e-38"*total
                return log(total/y)
            end
            previous = term
        end
        error("Reference sum did not converge")
    end

    function reference_cell(logphi, rawpower, y, mu, v)
        lower, upper = big(GL._TWEEDIE_RANK_POWER_LO), big(GL._TWEEDIE_RANK_POWER_HI)
        p = (lower+upper)/2 + (upper-lower)*rawpower/(2sqrt(1+rawpower^2))
        q, t = 1-p, 2-p
        density(eta) = (y*exp(q*eta)/q - exp(t*eta)/t)/exp(logphi)
        return reference_normalizer(y,logphi,p) +
               sum(w*density(mu + sqrt(2v)*x) for (x,w) in zip(nodes, weights))/sqrt(big(pi))
    end

    function finite_difference(f, params, i)
        step = big"1e-12"
        shifted(c) = f([j==i ? x+c*step : x for (j,x) in enumerate(params)]...)
        return (shifted(-2)-8shifted(-1)+8shifted(1)-shifted(2))/(12step)
    end

    setprecision(160) do
        for (y,phi,p) in ((0.,0.8,1.055),(0.,1.6,1.965),(0.14,0.7,1.009),
                         (1.2,0.7,1.31),(2.8,1.2,1.74),(8.,1.6,1.98))
            logphi, rawpower, mu, v = log(phi), GL._tweedie_rank_raw(p), 0.28, 0.31
            value, dμ, dv, dphi, dpower = GL._va_tweedie_cell(logphi, p, y, mu, v, nodes, weights;
                                                             free_power = true)
            got = (value, dμ, dv, dphi, dpower * GL._tweedie_rank_dpower(rawpower))
            fixed = GL._va_tweedie_cell(logphi, p, y, mu, v, nodes, weights; free_power = false)
            @test fixed[1:4] == got[1:4] && fixed[5] == 0
            params = BigFloat[logphi,rawpower,mu,v]
            reference(a,b,c,d) = reference_cell(a,b,big(y),c,d)
            expected = [reference(params...); [finite_difference(reference,params,i) for i in (3,4,1,2)]]
            for (a,b) in zip(got,expected)
                @test isapprox(a,b; rtol=1e-10, atol=1e-9)
            end
        end
        for (y,phi,p) in ((0.12,1.5,1.0001),(1.2,6.0,1.9999))
            params = BigFloat[y,log(phi),p]
            expected = [reference_normalizer(params...); [finite_difference(reference_normalizer,params,i) for i in (2,3)]]
            for (a,b) in zip(GL._tweedie_rank_normalizer(y, phi, p, true, true),expected)
                @test isapprox(a,b; rtol=1e-9, atol=1e-8)
            end
        end
    end

    for bound in (GL._TWEEDIE_RANK_POWER_LO, GL._TWEEDIE_RANK_POWER_HI)
        @test isfinite(first(GL._va_tweedie_cell(log(2.0), bound, 1.2, 0.28, 0.31,
                                               nodes, weights; free_power = false)))
    end
    for (requested, bound) in ((1.000001, GL._TWEEDIE_RANK_POWER_LO),
                               (1.999999, GL._TWEEDIE_RANK_POWER_HI))
        used = @test_logs (:warn, "Requested Tweedie power is outside the fitting limits.") begin
            GL._va_fixed_tweedie_power(requested)
        end
        @test used == bound
    end
    @test GL._va_fixed_tweedie_power(1.55) == 1.55
    @test GL._va_tweedie_cell(log(0.01), GL._TWEEDIE_RANK_POWER_HI, 1.2, 0.28, 0.31,
                              nodes, weights; free_power = false) == (-Inf, 0, 0, 0, 0)
    @test GL._va_tweedie_cell(0.5, 1.65, 0.0, 0.2, 1e-15,
                              nodes, weights; free_power = true)[3] == 0
end
