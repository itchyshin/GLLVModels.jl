# Link specifications

| Family | Mean link | Precision | Response prediction |
|---|---|---|---|
| TAB | Logit of the latent beta mean | Per response, mapped smoothly to (0, 10,000) | Mean after rounding both beta tails |
| ZITAB | Logit of the latent beta mean | Same map as TAB | TAB mean multiplied by the probability of being outside the added zero component |

The fitted extra-zero probability in ZITAB is a response-specific
intercept on the logit scale. See the [TAB likelihood](families/tab.md)
for the probability and variance of recorded cover.
