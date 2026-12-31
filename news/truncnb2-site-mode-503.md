- **Zero-truncated NB2 with per-trait dispersion: a site mode search that stopped short is continued (refs #503).**
  On some sites the search stopped away from the mode and the site returned a finite, wrong
  log-likelihood. Such a site is now continued with damped Newton steps, and the new point is used
  only when its log posterior is higher. Sites already at the mode are unchanged. Very flat sites can
  still stop short of the mode within the step limit.
