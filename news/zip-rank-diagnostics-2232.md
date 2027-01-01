- **Structured ZIP, ZINB2 and ZIB rank fits report `GLLVModels.isconverged` and print a short summary.**
  A non-finite log-likelihood, or stored zero probabilities or sizes that disagree with the fitted
  parameters, now fail the fit check. ZIB accepts a whole-valued scalar trial count such as `4.0`.
  Empty or non-numeric responses and unusable optimiser controls are an `ArgumentError`.
