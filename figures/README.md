# Figures

Plots produced by `notebooks/T3_T4.ipynb` (PDF, used in the report).

- `degree_ccdf.pdf`: in- and out-degree distributions of both graphs (CCDF)
- `pagerank_ccdf.pdf`: distribution of N · PageRank in both graphs (CCDF)
- `target_hist.pdf`: histogram of the target y = log(N · PageRank)
- `target_vs_indegree.pdf`: target against log(1 + in-degree), with the baseline line
- `perturbation_curve.pdf`: Spearman and top-10% of the two references on the perturbed graphs
- `top100_train.gexf`: the 100 articles with the highest PageRank and their links, for Gephi

Produced by `notebooks/T5_GCN.ipynb`:

* `gcn_curves.pdf`: training and validation MSE of the selected models (seed 0)
* `gcn_second_scatter.pdf`: predictions against true values on the second graph
* `gcn_perturbation.pdf`: Spearman and top-10% on the perturbed graphs, with the two references

Produced by `notebooks/T6_GraphSAGE.ipynb`:

* `graphsage_curves.pdf`: training and validation MSE of the selected models (seed 0)
* `SAGE_perturbation.pdf`: Spearman and top-10% on the perturbed graphs, with the two references

Produced by `notebooks/T7_APPNP.ipynb`:

* `appnp_alpha.pdf`: validation Spearman against α (degree features, L = 2, seed 0)
* `appnp_curves.pdf`: training and validation MSE of the selected models (seed 0)
* `appnp_perturbation.pdf`: Spearman and top-10% on the perturbed graphs, with the two references

Comparison of the three models (degree features, mean over 3 seeds):

* `summary_models.pdf`: Spearman and NDCG@10% on the test nodes and on the second graph, with the baseline
* `summary_perturbation.pdf`: Spearman on the perturbed graphs, with the two references
