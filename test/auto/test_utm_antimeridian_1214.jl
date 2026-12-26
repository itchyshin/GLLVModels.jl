# add_utm_columns used the truncated Snyder series with the raw longitude difference from
# the zone's central meridian. For data that cross the 180° meridian (Fiji, the Aleutians, Chukotka) the
# points on the far side were about 356° from the central meridian instead of about 4°,
# and came back roughly 1.5e6 km away with no error (X = -1.56e6 km, Y = -7.45e6 km for
# longitude -179.8 in zone 60 S). The package now uses the Krüger n-series, which takes the
# difference only through sin and cos, so no wrap is needed. The reference below is a
# 4th-order Krüger series with an explicit wrap, written independently of the package code.
using GLLVModels, Test

# Krüger n-series, 4th order, WGS84; metres. Agrees with the package series to < 1 mm
# within 4° of the central meridian.
function _kruger_utm_1214(lon, lat, zone; south = false)
    a = 6378137.0; f = 1 / 298.257223563; k0 = 0.9996
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n^2 / 4 + n^4 / 64)
    α = (n / 2 - 2n^2 / 3 + 5n^3 / 16 + 41n^4 / 180, 13n^2 / 48 - 3n^3 / 5 + 557n^4 / 1440,
         61n^3 / 240 - 103n^4 / 140, 49561n^4 / 161280)
    dλ = deg2rad(rem(lon - (-183.0 + 6.0 * zone), 360.0, RoundNearest)); φ = deg2rad(lat)
    c = 2sqrt(n) / (1 + n)
    t = sinh(atanh(sin(φ)) - c * atanh(c * sin(φ)))
    ξ = atan(t, cos(dλ)); η = atanh(sin(dλ) / sqrt(1 + t^2))
    E = 500000.0 + k0 * A * (η + sum(α[j] * cos(2j * ξ) * sinh(2j * η) for j in 1:4))
    N = (south ? 1e7 : 0.0) + k0 * A * (ξ + sum(α[j] * sin(2j * ξ) * cosh(2j * η) for j in 1:4))
    return E, N
end

@testset "add_utm_columns across the 180° meridian (f8-15-1214)" begin
    # Fiji: zone 60 S (central meridian 177° E), points on both sides of the meridian.
    fiji = (longitude = [179.2, 179.6, 179.9, -179.8, -179.5],
            latitude = [-16.5, -16.8, -17.0, -17.2, -16.9])
    @test get_crs(fiji) == 32760.0
    u = add_utm_columns(fiji; units = :m)
    for i in 1:5
        E, N = _kruger_utm_1214(fiji.longitude[i], fiji.latitude[i], 60; south = true)
        @test isapprox(u.X[i], E; atol = 1e-2)       # main: X[4] = -1.56e12 m
        @test isapprox(u.Y[i], N; atol = 1e-2)       # main: Y[4] = -7.45e12 m
    end
    # The five sites are within 150 km of each other; easting grows eastwards across the meridian.
    @test issorted(u.X)
    @test maximum(u.X) - minimum(u.X) < 150_000
    @test maximum(u.Y) - minimum(u.Y) < 150_000

    # Aleutians: zone 1 N (central meridian 177° W), predominant side west of the meridian.
    aleut = (longitude = [-179.2, -179.6, -179.9, 179.8, 179.5],
             latitude = [51.5, 51.8, 52.0, 52.2, 51.9])
    @test get_crs(aleut) == 32601.0
    v = add_utm_columns(aleut; units = :km)
    for i in 1:5
        E, N = _kruger_utm_1214(aleut.longitude[i], aleut.latitude[i], 1)
        @test isapprox(v.X[i], E / 1000; atol = 1e-5)
        @test isapprox(v.Y[i], N / 1000; atol = 1e-5)
    end
    @test maximum(v.X) - minimum(v.X) < 100

    # ±180 are the same meridian.
    w = add_utm_columns((longitude = [180.0, -180.0], latitude = [-17.0, -17.0]);
                        utm_crs = 32760, units = :m)
    @test isapprox(w.X[1], w.X[2]; atol = 1e-6)
    @test isapprox(w.Y[1], w.Y[2]; atol = 1e-6)
    # A mesh over the projected Fiji sites is now buildable at a sensible size.
    m = make_mesh((X = u.X ./ 1000, Y = u.Y ./ 1000), ("X", "Y"); type = :cutoff, cutoff = 20.0)
    @test m.n < 500

    # Points inside one zone, away from the 180° meridian, are unaffected.
    ord = (longitude = [14.2, 15.0, 17.9, 12.1], latitude = [44.0, 45.0, 46.5, 43.2])
    o = add_utm_columns(ord; units = :m)
    E, N = _kruger_utm_1214(15.0, 45.0, 33)
    @test get_crs(ord) == 32633.0
    @test o.X[2] == 500000.0
    @test isapprox(o.Y[2], N; atol = 1e-3)
    for i in 1:4
        E, N = _kruger_utm_1214(ord.longitude[i], ord.latitude[i], 33)
        @test isapprox(o.X[i], E; atol = 1e-3) && isapprox(o.Y[i], N; atol = 1e-3)
    end
end
