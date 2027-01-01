# Two-kernel Gaussian CV restarts

The local patch is based on `827c43673d2f82cbbd10342fd90e0e4d706459b1`.
The opt-in selector route allocates one 500-iteration budget per
training fold or refit and records the result of each start. The
route covers positive ranks on two fixed Gaussian kernels with
trait-specific variances, trait intercepts, one response column
per shared group, and fixed observation SD.

The draft-based Julia replay scored 16 candidate folds on each
layout of the second fixture. Both selected `left = 2, right = 1`
and refitted 120 or 116 measured responses. Both candidate and fold
tables matched the earlier branch byte for byte. Ten focused
assertions passed after the review fixes. They checked
explicit optimizer controls, fold labels, attempt allocations and the
final refit record.

The matching tutorial example ran on the initial implementation
branch, and its local website build passed. The draft-based masked
Gaussian test file passed 82 assertions after adding its missing
`DelimitedFiles` import and before the latest admission checks.
The paired tutorial call also passed at the default gradient tolerance.
Independent review cleared the patch for a separate stacked draft.
Full exact-head CI and merge review remain open.
