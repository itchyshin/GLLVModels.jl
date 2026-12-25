- **Formula front end: an unsupported function term inside an interaction gets the named error (refs #1190).**
  `y ~ 1 + (scale(x1) & x2)` stopped with a raw `MethodError`, because the named `ArgumentError` added
  for unsupported function terms only looked at top-level terms. Function terms inside interaction
  terms and inside other function terms are now collected too, and `pervar = true` gives the same
  message. Supported terms such as `log(x2) & x3` fit as before.
