# Fixed relatedness covariance in quoted formulas

The Julia formula accepts diagonal and full trait covariance for fixed
labelled animal and phylogenetic matrices with complete Gaussian responses.
Each term can stand alone or accompany an ordinary latent term with
a numeric or automatic rank. Only the ordinary term varies in that search.

The isolated candidate based on #2079 passed 12 numeric alias and label
permutation checks using the original R fixture matrices. Independent
review passed 44 formula dispatch checks. The literal R and Julia
tutorial examples each selected ordinary rank zero by BIC.
