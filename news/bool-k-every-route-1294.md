- **`fit_gllvm`: `K = true` or `K = false` is refused on every route (refs #1294, #1291).**
  A model with one family per trait (`family = [...]`) read `true` as one latent variable
  and `false` as none, and a Multinomial fit accepted `false`. Both now stop with an
  `ArgumentError` that names `K`, as the other routes already did. On the
  one-family-per-trait route a negative or non-integer `K` gives the same error. Integer
  values of `K` work as before.
