# results

Result tables and learning curves of the GNN models, produced by `notebooks/T5_GCN.ipynb`, `notebooks/T6_GraphSAGE.ipynb` and `notebooks/T7_APPNP.ipynb`. 
With `TRAIN = False`, the notebooks read these files instead of training again.

For each model (`GCN`, `GraphSAGE`, `APPNP`):

* `{model}_runs.csv`: one row per run of the grid (features, layers, seed): best epoch, number of epochs, training time, validation MSE and validation metrics. Used to choose the depth.
* `{model}_curves.pkl`: training and validation MSE at each epoch of every run (a Python dictionary saved with `pickle`; key = (features, layers, seed)).
* `{model}_test.csv`: the selected models on the test nodes of the training graph, one row per (features, seed), with all the metrics and the inference time.
* `{model}_second.csv`: the same models on all the nodes of the second graph.
* `{model}_perturbed.csv`: the same models on the test nodes of the four perturbed graphs (column `level`: 1, 5, 10 or 20% of links changed).

Only for APPNP:

* `APPNP_alpha0.1_runs.csv`: the first grid, with α = 0.1 (the value of Klicpera et al.). It was replaced by the grid with α = 0.7, chosen on the validation nodes; the files named `APPNP_...` belong to the α = 0.7 models.
* `APPNP_alpha_study.csv`: validation results for several values of α (degree features, L = 2, seed 0); α = 1 means no propagation (the MLP alone). The value α = 0.7 appears twice, because it was run in both parts of the study.

Metrics: Spearman correlation, MSE, top-p% overlap and NDCG@p% for p = 1, 5 and 10 (see the report, section 7.5).

The results of the in-degree baseline and of the two references on the perturbed graphs are in `data/` (`baseline_metrics.csv`, `perturbed_metrics.csv`), produced by `notebooks/T3_T4.ipynb`.
