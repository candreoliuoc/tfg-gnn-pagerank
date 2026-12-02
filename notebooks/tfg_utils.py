# tfg_utils.py
# Functions shared by the TFG notebooks: loading a graph for PyTorch Geometric,
# creating the node features, and computing the evaluation metrics.
# Use in a notebook (after mounting Drive):
#   import sys; sys.path.append("/content/drive/MyDrive/TFG")
#   import tfg_utils as tu

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch_geometric.data import Data
import copy   
import random 
import time    
import torch.nn.functional as F

DATA = "/content/drive/MyDrive/TFG/data/"


# Function that reads a graph saved by T3_T4 (node table and edge table) and
# returns it as a PyTorch Geometric Data object, together with the node table.
# Why renumbering is needed: the graphs were extracted from wiki-topcats, so
# their node ids are SNAP ids, large numbers with gaps (e.g. 12, 5031, 1204877).
# PyTorch Geometric reads each id as a ROW NUMBER of the feature matrix x, so
# ids must be 0, 1, ..., N-1 with no gaps. Otherwise it gives the error
# "Found indices in 'edge_index' that are larger than ...".
# So: sort the nodes by SNAP id, and use the position in the sorted table as
# the new id. Every copy of the same graph (training and perturbed) has the
# same nodes, so they all get the same numbering.

def load_graph(name):
  # Read the node table and the edge table
  nodes = pd.read_csv(DATA + name + "_nodes.csv.gz")
  edges = pd.read_csv(DATA + name + "_edges.csv.gz")

  # Sort by SNAP id, so every copy of the same graph has the same order
  nodes = nodes.sort_values("node").reset_index(drop=True)

  # Dictionary that stores the new id (0, 1, 2, ...) of each SNAP id
  new_id = {}
  for i, snap_id in enumerate(nodes["node"]):
    new_id[snap_id] = i

  # Replace each SNAP id in the edge table with its new id
  src = edges["source"].map(new_id)
  dst = edges["target"].map(new_id)

  # Safety check: map gives NaN if an id is not in the dictionary, that is,
  # if an edge points to a node that is not in the node table (for example,
  # node and edge files from different runs). Converting NaN to an integer
  # does not reliably give an error, so we check it here and stop with a
  # clear message instead of building a wrong graph.
  if src.isna().any() or dst.isna().any():
    raise ValueError(f"{name}: some edges point to nodes not in the node table")

  # Now all ids are valid: convert to plain integer arrays
  src = src.to_numpy().astype(np.int64)
  dst = dst.to_numpy().astype(np.int64)
  
  # PyTorch Geometric wants the links as a matrix with 2 rows: row 0 = sources
  # nodes, row 1 = target nodes; each column is one link. np.vstack stacks the
  # two arrays as two rows. Messages go from source to target, so each node
  # receives messages from its in-neighbours.
  edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)

  # Target y, one value per node, in the same (sorted) order as the new ids
  y = torch.tensor(nodes["y"].to_numpy(), dtype=torch.float)

  # Build the graph object; num_nodes is given explicitly because x
  # (the features) is not defined yet: add_features creates it later
  data = Data(edge_index=edge_index, num_nodes=len(nodes), y=y)

  # MASKS (only for graphs that have a train/val/test split).
  # nodes is the node table read from the CSV file (one row per article).
  # The training graph table has a column "split", created in T3_T4, with the
  # value "train", "val" or "test" for each node (70/15/15, seed 42).
  # The perturbed copies have it too (same nodes, merged from the training
  # table). The second graph does not: it is used only for testing, so the
  # check "split" in nodes.columns skips it.
  #
  # A mask is a vector of True/False, one value per node, in the same order
  # as the new ids. Example with 5 nodes:
  #   split:       ["train", "test", "train", "val", "train"]
  #   train_mask:  [ True,   False,   True,   False,  True  ]
  #
  # The model always predicts ALL nodes at once (each node
  # needs the messages of its neighbours), and the mask selects which
  # ones we use:
  if "split" in nodes.columns:
    data.train_mask = torch.tensor((nodes["split"] == "train").to_numpy())
    data.val_mask = torch.tensor((nodes["split"] == "val").to_numpy())
    data.test_mask = torch.tensor((nodes["split"] == "test").to_numpy())
  return data, nodes


# Function to create the node features, in two settings:
# 1. x_const: the value 1 for every node, so that no information is given
#    about the nodes (shape N x 1).
# 2. x_deg: ln(1 + in-degree) and ln(1 + out-degree), standardised
#    (mean 0, std 1 for each column). The feature vector of each node has
#    2 numbers: standardised in-degree and standardised out-degree (shape N x 2).
# The mean and std are computed on the training graph and returned.
# For the other graphs (second and perturbed), they are passed as arguments,
# so that all graphs are scaled in the same way.

def add_features(data, nodes, mean=None, std=None):
  # feature 1: the same value (1) for every node
  data.x_const = torch.ones(data.num_nodes, 1)

  # feature 2: table with N rows and 2 columns, ln(1 + in), ln(1 + out)
  log_deg = np.log1p(nodes[["in_degree", "out_degree"]].to_numpy())

  if mean is None:
    # training graph: compute the scaling constants here
    mean = log_deg.mean(axis=0)   # one mean per column
    std = log_deg.std(axis=0)     # one standard deviation per column
  # other graphs: use the constants of the training graph, passed as arguments

  # subtract the mean and divide by the std, column by column (broadcasting);
  # float = float32, the type PyTorch models expect
  data.x_deg = torch.tensor((log_deg-mean)/std, dtype=torch.float)

  # return the constants, so they can be passed to the other graphs
  return mean, std


# Function that computes the metrics for a set of nodes: it receives as
# parameters a dataframe and the name of the column with a model's predictions.
# It computes and returns:
# 1) The Spearman correlation between the predicted and the true ranking.
# 2) The MSE (Mean Squared Error), which is the average of the squared
#    difference between the prediction and the target.
# 3) For p=1,5 and 10, the proportion of the true top p% nodes that are
#    also in the predicted top p%.
# 4) NDCG@p: for p=1,5 and 10, looks at the p% nodes the model ranks highest, in
#    the prediction order. Each node has its true PageRank (N*pi) and it's
#    multiplied by a weight that decreases with its position (1 for the first,
#    0.63 for the second, 0.5 for the third…). The total is divided by the score
#    of the true ranking, so NDCG is 1 when the order matches the true one.
#    Unlike top-p%, it rewards placing the most important nodes at the very top,
#    and it penalises missing a hub more than missing a minor node.
#    ( https://medium.com/@mukulranjan/understanding-ndcg-885656321b3b )
# For top-p% and NDCG: If several nodes have the same prediction and not all of
# them fit in the top, the ones that appear first in the table are chosen.


def metrics(df, pred):
  res = {"spearman": spearmanr(df["y"], df[pred])[0],
         "MSE": ((df[pred] - df["y"]) ** 2).mean()}
  for p in [1, 5, 10]:
    k=max(1, round((p/100)*len(df))) # how many are the top-p%
    true_top=df.nlargest(k, "y") # top-p% nodes in reality, based on y
    pred_top=df.nlargest(k, pred) # top-p% nodes based on prediction
    true_ids=set(true_top["node"]) # ids of the real top-p%
    pred_ids=set(pred_top["node"]) # ids of the predicted top-p%
    common=true_ids & pred_ids # ids that are both real and predicted
    res[f"top-{p}%"]=len(common)/k # number of common relative to size of the top, so that it's a proportion
    # NDCG: like top-p%, but position matters and important nodes count more.
    pred_values=np.exp(pred_top["y"]).to_numpy()   # TRUE N*pi of the predicted top, in predicted order
    true_values=np.exp(true_top["y"]).to_numpy()   # TRUE N*pi of the real top, in the best order
    dcg=0
    ideal=0
    for i in range(k):    # i = 0, 1, ..., k-1 => position= i + 1
      weight= 1/np.log2(i+2) # 1 for 1st place, 0.63 for 2nd, 0.5 for 3rd, ...
      dcg+=pred_values[i]*weight
      ideal+=true_values[i]*weight
    res[f"NDCG@{p}%"] = dcg/ideal  # 1 = perfect order
  return res

# Function that fixes all the random seeds, so that a run can be repeated
# and gives the same result. Three libraries have their own random generator,
# so we fix the three of them:
#   - random: Python's generator
#   - np.random: NumPy's generator
#   - torch.manual_seed: PyTorch's generator. This one decides the random
#     starting weights of the model, so it is the most important here.

def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)


# On a GPU, PyTorch works "asynchronously": the Python line returns at once,
# while the GPU is still computing in the background. To measure a time
# correctly we must wait until the GPU has finished: that is what
# torch.cuda.synchronize() does. On CPU there is nothing to wait for.

def wait_for_gpu(x):
  if x.is_cuda:
    torch.cuda.synchronize()


# Function that trains a model with full-batch training and early stopping.
#
# "Full-batch" means: at each epoch the model predicts ALL the nodes at once
# (each node needs the messages of its neighbours, so we give it the whole
# graph), and then we compute the loss only on the training nodes.
#
# One EPOCH = one step of training:
#   1. the model predicts y for all nodes
#   2. MSE loss on the training nodes only (train_mask)
#   3. backpropagation: compute the gradient of the loss for every weight
#   4. Adam changes the weights a little bit, in the direction that reduces
#      the loss
#   5. we compute the MSE on the validation nodes (val_mask), WITHOUT
#      training on them: it tells us how well the model does on nodes whose
#      target it has not used
#
# EARLY STOPPING: the training MSE almost always keeps going down, but at
# some point the validation MSE stops improving (the model starts to learn
# details of the training nodes that do not hold for other nodes). So:
#   - every time the validation MSE is the best so far, we save a copy of
#     the weights;
#   - if it does not improve for `patience` epochs in a row (50), we stop;
#   - at the end we put back the saved (best) weights.
# Example: best validation MSE at epoch 120, no improvement from 121 to 170
# then stop at epoch 170 and return the weights of epoch 120.
#
# Parameters:
#   model:  the GNN, already created (after set_seed)
#   data:   the graph (from load_graph), with y, edge_index and the masks
#   x:      the input features, data.x_const or data.x_deg
# The model, data and x must be on the same device (all CPU or all GPU).
# It returns a dictionary with the best epoch, the number of epochs run, the
# best validation MSE, the training time, and the loss curves (for plots).

def train_model(model, data, x, lr=0.01, max_epochs=1000, patience=50):
  # Adam: the optimiser that updates the weights; lr = learning rate, the
  # size of each update step (see the chapter on neural networks)
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)

  best_val = float("inf")   # best validation MSE so far (start: infinite)
  best_state = None         # copy of the weights at the best epoch
  best_epoch = 0
  epochs_without_improvement = 0
  train_curve = []          # training MSE at each epoch
  val_curve = []            # validation MSE at each epoch

  wait_for_gpu(x)
  start = time.perf_counter()   # start the clock
  for epoch in range(1, max_epochs + 1):
    # steps 1-4: one training step
    model.train()               # "training mode" (needed by some layers)
    optimizer.zero_grad()       # delete the gradients of the previous epoch
    out = model(x, data.edge_index)   # prediction for ALL nodes, shape [N]
    loss = F.mse_loss(out[data.train_mask], data.y[data.train_mask])
    loss.backward()             # backpropagation: compute the gradients
    optimizer.step()            # update the weights

    # step 5: validation, no training
    model.eval()                # "evaluation mode"
    with torch.no_grad():       # no gradients needed here: faster
      out = model(x, data.edge_index)
      val_loss = F.mse_loss(out[data.val_mask], data.y[data.val_mask]).item()
    # .item() converts a one-number tensor into a normal Python float

    train_curve.append(loss.item())
    val_curve.append(val_loss)

    # early stopping
    if val_loss<best_val:
      best_val=val_loss
      best_epoch=epoch
      # deepcopy: a real copy. Without it, best_state would change together
      # with the model when the weights are updated in the next epochs.
      best_state = copy.deepcopy(model.state_dict())
      epochs_without_improvement= 0
    else:
      epochs_without_improvement+=1
      if epochs_without_improvement>=patience:
        break                   # stop the for loop

  wait_for_gpu(x)
  train_time = time.perf_counter() - start   # seconds

  model.load_state_dict(best_state)   # put back the best weights
  return {"best_epoch": best_epoch, "epochs": epoch, "val_MSE": best_val,
          "train_time": train_time,
          "train_curve": train_curve, "val_curve": val_curve}


# Function that gives the predictions of a trained model for all the nodes
# of a graph, as a NumPy array, and the time it took (inference time).
# The graph can be a different one from the training graph (second graph,
# perturbed copies): the model only needs x and edge_index.

def predict(model, data, x):
  model.eval()
  wait_for_gpu(x)
  start = time.perf_counter()
  with torch.no_grad():
    out = model(x, data.edge_index)
  wait_for_gpu(x)
  seconds = time.perf_counter() - start
  # .cpu() moves the result to the normal memory (needed only if the model
  # runs on a GPU; on CPU it does nothing), .numpy() converts it to NumPy
  return out.cpu().numpy(), seconds


# Function that evaluates predictions with the metrics of metrics().
# `nodes` is the node table returned by load_graph: it is SORTED in the same
# order as the rows of x and the predictions, so row i of `nodes` and
# position i of `pred` are the same article. (Do not use a table read
# directly from the CSV: its order is different!)
# `split` selects the nodes: "train", "val", "test", or None for all nodes
# (for the second graph, which has no split).

def evaluate(nodes, pred, split=None):
  df = nodes[["node", "y"]].copy()   # only the columns we need
  df["pred"] = pred                  # add the predictions as a new column
  if split is not None:
    df = df[nodes["split"] == split] # keep only the rows of that split
  return metrics(df, "pred")

  
  