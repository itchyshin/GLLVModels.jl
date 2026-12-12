- **`fit_gllvm_mi`: experimental `disp_group` for NB2, Gamma, and Beta (refs #1649).**
  `:shared` is the default and is the existing one-dispersion fit. `:species` estimates one dispersion per trait, matching gllvmTMB. A length-p integer vector shares a dispersion across traits that carry the same id.
