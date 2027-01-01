- **`bridge_fit` rejects arguments it would silently drop (refs #741).** The
  phylo-precision diagnostic hook now throws `ArgumentError` for `d != 1`, `X`,
  `X_lv`, `mask`, `N`, `trait_names`, `unit_names`, `ci_method != "none"`,
  `reml = true` and `coef_fixed`-style options, matching the multivariate branch.
  `reml = true` throws on every route except one-part Gaussian without
  `X`/`X_lv`/`sources`, and a non-`Dict` `options` throws instead of being
  ignored.
