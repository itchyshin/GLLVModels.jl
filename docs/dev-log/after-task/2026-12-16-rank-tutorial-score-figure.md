# Compare Gaussian rank scores in the Julia tutorial

The named-rank tutorial now shows four BIC differences beside its
first Gaussian `select_lv` example. The comparison labels the
phylogenetic and nonphylogenetic ranks, gives their numerical
differences and shows the same differences as proportional bars.
The page explains that lower ΔBIC is preferred for this example.
The selected-fit shortcut remains in the next workflow section.

The isolated Documenter render at base `b076f48d` completed using
the draft model source and all examples in the tutorial. The BIC
rows rounded to 0.0, 11.7, 17.3 and 27.1. A separate check using
the previous saved examples produced the same rounded values.
Terra 6.1 Medium checked rendered placement, rank order, score
guidance, local link targets, and the distinction between the
selector and shortcut from the HTML and source.

The standalone preview used a local reference landing page to
resolve the tutorial link. The first two harness builds failed
while resolving package API cross-references. This preview uses
Documenter HTML. The package website uses VitePress. The existing
package reference link remains in the source tutorial.
