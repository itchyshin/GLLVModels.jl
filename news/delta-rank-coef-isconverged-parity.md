- **Structured Delta rank fits: `coef`, `GLLVModels.isconverged` and a one-line display.**
  `predictor`, `link` and `optimizer` also accept their string names, as in gllvmTMB.
  - Missing or non-finite `site_groups` labels, unknown optimizers and iteration counts that are
    not whole numbers now stop with an `ArgumentError` before any candidate is fitted.
