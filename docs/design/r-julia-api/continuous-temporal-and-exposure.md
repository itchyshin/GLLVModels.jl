# Continuous responses, exposure and temporal replay

The comparisons use gllvmTMB 0.9.3 at
`217a2e6b3408e050da44018af4387ef4a8a3dc96`. The separate R naming candidate
checks `response` in long data and `responses(...)` in wide data.

## Beta and Gamma responses

The paired checks use the existing frozen Beta and Gamma datasets in
`test/fixtures/frozen_parity_739.toml`. Each model uses one latent axis
and one dispersion parameter per response. Julia's wide and long
Beta fits use per-response dispersion by default. Julia's wide and long
Gamma routes preserve the shared-dispersion default. Use
`disp_group = :species` in Julia to fit the per-response Gamma model
used in the R check.

```julia
fit = gllvm(
    :(responses(a, b, c, d, e) ~ 1 + latent(1 | unit, d = 1, unique = false)),
    wide; unit = :unit, family = GLLVModels.Gamma(), disp_group = :species,
)
```

The two checks align conditional means and probabilities by unit and
response, and compare the implied loading covariances. The largest
absolute discrepancies for conditional probabilities were 5.60e-6 for
Beta and 8.73e-6 for Gamma. Both likelihoods match their R references.

## Exposure in the Poisson model

Use `offset(log_exposure)` in R. Pass the Julia `offset` on the same
response-by-unit grid as the observations. At previously fitted units,
`predict(fit, Y; offset = updated_offset, modes = :training)` changes
the exposure while keeping the training latent scores. This matches
the pinned R conditional prediction with a replacement data table at
those units. The Julia default still refits the latent scores.

## Gaussian AR1 refits and forecasts

```julia
term = temporal_indep(:(0 + response | series), :occasion)
fit = gllvm(@formula(value ~ 0 + response), panel;
            temporal = term, response = :response, unit = :series)
refit = update(fit; data = revised_panel)
forecast = forecast_temporal(fit, future_panel; se_fit = true)
```

The temporal comparison reuses the `sim_indep` panel in
`test/fixtures/temporal_p1/fits.toml`. Both engines refit the altered
data and can return an unevaluated call. Original and altered-panel
likelihoods differ by less than 4e-11. At retained series and future
occasions, the fitted-parameter forecasts agree to within 8.92e-7
for means and 2.21e-7 for predictive standard deviations. These are
conditional predictions under the fitted AR1 covariance, which do not
include parameter uncertainty.
