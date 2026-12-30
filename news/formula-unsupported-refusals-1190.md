- **`gllvm(@formula(...))`: a misspelled `numlv` keyword and an `offset()` formula term are a named `ArgumentError` (refs #1190).**
  `numlv` on `@formula(y ~ 1)` stopped with a raw `MethodError`; the message now points to `K`. A function of
  your own called `offset` used in the formula was fitted as a covariate with an estimated slope; it is now
  refused with a pointer to the `offset` keyword. Your own functions called `scale` or `poly` still work.
