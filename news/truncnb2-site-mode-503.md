- **Zero-truncated NB2 with per-trait dispersion: the site mode search reaches the mode (refs #503).**
  On some sites the search stopped away from the mode and the site returned a finite, wrong
  log-likelihood. Such a site is now continued with damped Newton steps, and the new point is used
  only when its log posterior is higher. Sites already at the mode are unchanged.
