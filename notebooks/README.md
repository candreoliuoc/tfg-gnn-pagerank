1. `T3_T4.ipynb`: data, exact PageRank and in-degree baseline (tasks T3–T4).
   - downloads `wiki-topcats` from SNAP;
   - extracts two topic graphs: science and technology (training) and geography (second graph);
   - describes both graphs (statistics, degree distributions);
   - computes the exact PageRank and the target y = log(N · PageRank), and checks them;
   - splits the training nodes into train/val/test (70/15/15);
   - fits and evaluates the in-degree baseline;
   - builds perturbed copies of the training graph (1, 5, 10 and 20% of the links changed).
     
   Output: the node and edge tables, the category lists and the metrics in `data/`, and the plots in `figures/`.
   
2. `T5_GCN.ipynb`: GCN (task T5).
   - checks on a small directed graph which propagation matrix `GCNConv` uses (in-degree normalisation, no out-degree);
   - trains the grid: constant or degree features × 2 or 3 layers × 3 seeds (12 models);
   - chooses the depth on the validation nodes;
   - evaluates the selected models once on the test nodes, against the in-degree baseline;
   - plots the learning curves;
   - applies the models, without new training, to the second graph and to the perturbed graphs.

   Output: the trained weights in `models/`, the result tables and learning curves in `results/`, and the plots in `figures/`.

3. `T6_GraphSAGE.ipynb`: GraphSAGE (task T6).
   - the same steps as T5, with `SAGEConv` (mean aggregator);
   - a check on the small directed graph: the mean over the in-neighbours, and what this means with constant features;
   - a closer look at one large error (the article *Eremosyne*) and at how rare this case is in the training data.

   Output: as in T5.

4. `T7_APPNP.ipynb`: APPNP (task T7).
   - the same steps as T5, with an MLP followed by K = 10 steps of APPNP propagation;
   - a first grid with α = 0.1 (the value of Klicpera et al.) and checks of its weak results: the fixed vector of constant features, the MLP alone, and a study of α on the validation nodes;
   - a second grid with α = 0.7, chosen on the validation nodes: these are the final APPNP models;
   - a closer look at the top of the ranking (the article *Eudicots*, predicted far too low).

   Output: as in T5; the first grid is saved with the name `APPNP_alpha0.1`.

The functions shared by T5–T7 (loading the graphs, input features, training, prediction and metrics) are in `tfg_utils.py`.

**Running the notebooks.** Training needs a GPU (Colab: Runtime > Change runtime type > T4 GPU). Some GPU operations are not deterministic, so training again gives slightly different models. For this reason, the trained models, results and learning curves are saved. With `TRAIN = False` (the default), the notebooks read them instead of training, and they can also run on a CPU.
