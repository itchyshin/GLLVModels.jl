# Retained simulation-rank Q–Q figure

| Figure | Input and marks | Missing rows | Audit verdict |
| --- | --- | --- | --- |
| Julia wide Poisson, three conditional draws | 355 ordered residuals across responses a, b and c. The line passes through the sample quartiles in normal coordinates. | The caption identifies five omitted rows. The diagnostic table retains their statuses. | The directly inspected SVG raster has legible panel labels, readable axes and distinct marks. |
| Pinned R wide Poisson, same fitted layout and seed | The same three panels, sample points and quartile-line coefficients. The reference viewport and spacing differ. | The caption reports five retained non-ok rows. | The inspected PDF raster shows the same point pattern. Its generic title says randomized quantile for the supplied simulation-rank table. |

Both Julia guide renders were also inspected individually. Each 50-draw plot shows three response panels, 355 measured ranks and a caption identifying five omitted rows. The labels and tails remain visible in both layouts.

The color and shape checks used Florence's visual perspective. Fisher's statistical perspective checked the sample grain and the quartile line. The Julia version names the simulation-rank method on the figure. Neither figure draws an uncertainty interval. The actual shape comparisons include the SVG pixel positions and back-transform the line to the fitted data coordinates.

Local originals and the inspected raster previews are in `../gllvm-runtime/retained-rank-qq-1229/` beside the numerical plot evidence. The scope is the two wide Poisson plots above.
