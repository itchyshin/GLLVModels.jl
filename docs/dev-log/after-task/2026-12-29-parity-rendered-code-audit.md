# Check displayed code against the parity guide sources

## 1. Goal

Verify that the final local Julia and R sites show the same code
as the frozen readers' guides.

## 2. Implemented

The local final-run checklist now compares the highlighted code
blocks in order against their source. It covers six primary Julia
pages and 13 R articles with paired examples.

## 3a. Decisions and Rejected Alternatives

Keep the navigation and execution checks. The new comparison checks
the actual displayed code even when an old page has a valid URL and
unchanged headings. For pkgdown, resolve a named chunk reference to
its source and omit printed output from the comparison.

## 4. Files Touched

The checker and commands live in
`../gllvm-runtime/final-verification-plan-1230/`. The acceptance
ledger points to the corresponding test receipts.

## 5. Checks Run

All 487 displayed blocks matched their staged Julia sources.
All 165 displayed blocks matched 13 current R article sources.
The 10 shell blocks in the final runbook pass shell syntax checks.
No package or site rebuild was needed for this preflight.

## 6. Tests of the Tests

Removing or modifying a displayed block fails in both renderers.
Passing the current Julia parity guide with the retained, older
render also fails, at the first changed code block.

## 7a. Issue Ledger

This adds a verification step to DOC97. The nine assigned keys
remain with the existing owners.

## 8. Consistency Audit

The final Julia check reads the frozen docs sources. The R check
reads the archived source used to build pkgdown. Both include logs
and preserve a nonzero status if a code block is missing or differs.

## 9. What Did Not Go Smoothly

Pkgdown mixes printed output with source lines and can display a
reference to an earlier hidden chunk. Both occur in the checked
articles. The checker handles those cases and ordinary R fences.

## 10. Known Residuals

The retained site comparison validates the checker. The final code
comparison and both site builds still need the integrated revision.

## 11. Team Learning

Inspect the text readers copy from highlighted code blocks.
Checking URL, heading and code separately can catch a stale page
whose navigation remains correct.

## 12. Cross-Product Coverage

The new check covers rendered code identity. It does NOT cover
numerical parity, full coverage of API routes, or publishing.
