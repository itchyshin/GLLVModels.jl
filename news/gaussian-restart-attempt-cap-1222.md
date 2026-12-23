- **`select_lv`: new optional restarts, and two `kernel_latent` terms in a quoted formula.**
  All three restart switches are off by default and apply only to blocked
  cross-validation on the layouts listed in the `select_lv` help.
  `gaussian_restarts=true` gives each Gaussian fit for two kernel sources three
  attempts of at most 500 iterations each. `count_restarts=true` tries alternative
  starts for NB1 and zero-inflated NB2 counts with unmeasured cells; the starts
  share the `iterations` value among them. `nb1_restarts=true` is the NB1-only
  form of `count_restarts=true`; supply only one of the two. A quoted `gllvm`
  formula with Gaussian responses can now hold two
  `kernel_latent(group, K=K, name="source", d=1, unique=true)` terms on the same
  grouping, with distinct names and a fixed `sigma_eps_fixed`. Use `d="auto"`
  with `ranks` to choose the ranks.
