using Test
using GLLVModels

# add_utm_columns used the truncated Snyder series, which drifts from PROJ (the
# Kruger n-series) away from the central meridian: at latitude 45 the easting is
# 3e-5 m off 3 degrees out, 0.065 m at 9, 2.3 m at 15 and 296 m at 30 degrees, and
# the northing is 0.25 mm off everywhere. The values below are R's
# add_utm_columns(utm_crs = 32633, units = "m") (sf / PROJ 9.4.1, gllvmTMB 0.9.0)
# for points 0, 3, 6, 9, 15 and 30 degrees from the central meridian of zone 33
# (15 E): (longitude, latitude, X, Y).
@testset "add_utm_columns agrees with R (sf / PROJ) far from the central meridian" begin
    cases = [
        (15.0, 45.0, 500000.000000001, 4982950.40022655),
        (18.0, 45.0, 736446.026101209, 4987329.50469891),
        (21.0, 45.0, 972891.791269154, 5000491.00546144),
        (24.0, 45.0, 1209331.58738473, 5022507.49227757),
        (30.0, 45.0, 1682109.32932469, 5093638.20728643),
        (45.0, 45.0, 2859847.36003301, 5440824.09217987),
        (15.0, 70.0, 500000.000000001, 7765873.13547909),
        (18.0, 70.0, 614473.714745798, 7768690.10877523),
        (21.0, 70.0, 728706.743825798, 7777138.71694834),
        (24.0, 70.0, 842457.535254527, 7791211.9318756),
        (30.0, 70.0, 1067536.85829882, 7836178.63623397),
        (45.0, 70.0, 1604379.11819765, 8045421.62426621),
    ]
    for (lon, lat, X, Y) in cases
        u = add_utm_columns((longitude = [lon], latitude = [lat]); utm_crs = 32633, units = :m)
        @test isapprox(u.X[1], X; atol = 1e-5)
        @test isapprox(u.Y[1], Y; atol = 1e-5)
    end
    # Southern hemisphere: same series, false northing 1e7.
    n = add_utm_columns((longitude = [24.0], latitude = [45.0]); utm_crs = 32633, units = :m)
    s = add_utm_columns((longitude = [24.0], latitude = [45.0]); utm_crs = 32733, units = :m)
    @test s.X[1] == n.X[1]
    @test isapprox(s.Y[1] - n.Y[1], 1e7; atol = 1e-6)
end
