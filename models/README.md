# models

Trained weights of the GNN models (PyTorch `state_dict` files), produced by the grids in `notebooks/T5_GCN.ipynb`, `notebooks/T6_GraphSAGE.ipynb` and `notebooks/T7_APPNP.ipynb`.

File names: `{model}_{features}_L{layers}_seed{seed}.pt`

* `model`: `GCN`, `GraphSAGE` or `APPNP` (APPNP with α = 0.7, the final models);
* `features`: `const` (the value 1 for every node) or `deg` (standardised log(1 + in-degree) and log(1 + out-degree));
* `layers`: 2 or 3 (for APPNP, the layers of the MLP before the propagation);
* `seed`: 0, 1 or 2.

That is 2 × 2 × 3 = 12 models per architecture, 36 in total. All the runs of the grid are included, not only the selected depths, so that the choice of depth can be checked.

Selected depths (mean validation Spearman over the 3 seeds):

| Model     | const | deg |
|-----------|-------|-----|
| GCN       | L = 3 | L = 3 |
| GraphSAGE | L = 3 | L = 3 |
| APPNP     | L = 2 | L = 2 |

Not included: the weights of the first APPNP grid (α = 0.1), whose results are in `results/APPNP_alpha0.1_runs.csv`, and the models of the α study, which were used only on the validation nodes and not saved.

**Loading a model.** Create the model with the same class and sizes as in its notebook (hidden size 64), then load the weights, for example:

    model = GCN(in_channels=2, hidden=64, num_layers=3)
    model.load_state_dict(torch.load("models/GCN_deg_L3_seed0.pt", map_location="cpu"))

With `TRAIN = False`, the notebooks do this automatically (function `load_model`).
