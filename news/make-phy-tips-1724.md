- **`make_phy`: a tree with an internal node numbered below a tip had the wrong tips (refs #1724).**
  The function took nodes `1:n_leaves` as the tips. If an internal node had one of those
  numbers, it stood in for a real tip, and the phylogenetic covariance was wrong with no
  message: in a three-tip example two covariances were 0.5 where the tree gives 0. The tips are
  now the nodes without children, in order of node number, and `PrecisionPhy(phy)` uses the same
  tips. **Refit any model that used such a tree.** `leaf_names`, and the rows of `Y`, must
  follow the same order, and the default names now carry the node number (`L1`, `L3`, `L4`).
  Trees with the tips numbered `1:n_leaves`, and trees from `augmented_phy`, are unchanged. An
  edge list whose number of tips is not `n_leaves`, and `leaf_names` of another length, are now
  errors.
