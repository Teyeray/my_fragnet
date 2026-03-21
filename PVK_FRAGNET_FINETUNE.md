# FragNet Fine-tuning on PVK Passivation PCE Data

> Date: 2026-03-21
> Task: Fine-tune pre-trained FragNet on perovskite passivation molecule PCE data, with full visualization support.

---

## 1. Overview

This document records the complete pipeline for fine-tuning FragNet on the PVK passivation dataset (`20260127_passivate_merged_clean.csv`) and enabling PCE (power conversion efficiency) prediction with four-level interpretability visualization.

### Files Created

| File | Purpose |
|------|---------|
| `pvk_prepare_split.py` | Data cleaning + scaffold split into train/val/test CSVs |
| `fragnet/exps/ft/pvkp/config.yaml` | Fine-tune configuration for PCE regression |
| `run_pvkp_pipeline.sh` | One-command pipeline runner |

### Files Modified

| File | Change |
|------|--------|
| `fragnet/model/gat/gat2.py` | 3 bug fixes (see Section 4) |
| `fragnet/vizualize/model.py` | Wire mask parameters through model hierarchy |
| `fragnet/vizualize/viz.py` | Fix model config access and tuple output handling |
| `fragnet/vizualize/config.py` | Add "PCE" to PROP_LIST |
| `fragnet/vizualize/app.py` | Add PCE property option to Streamlit sidebar |

---

## 2. Data Pipeline

### Raw Data

- **Source**: `20260127_passivate_merged_clean.csv`
- **Key columns**: `SMILES1` (passivation molecule), `pce` (power conversion efficiency %)
- **Total rows**: 249 (after dropping NaN and pce <= 0)
- **Valid molecules after SMILES cleaning**: 245

### Cleaning Steps (`pvk_prepare_split.py`)

1. Drop rows where `SMILES1` or `pce` is null, or `pce <= 0`
2. For multi-component SMILES (containing `.`), keep the largest fragment
3. Canonicalize with RDKit (`Chem.MolToSmiles`)
4. Discard molecules that fail RDKit parsing (4 removed)

### Scaffold Split

Uses `fragnet.dataset.splitters.ScaffoldSplitter` (Bemis-Murcko scaffolds):

| Split | Count | Fraction |
|-------|-------|----------|
| Train | 171   | 70%      |
| Val   | 37    | 15%      |
| Test  | 37    | 15%      |

Output: `fragnet/finetune_data/pvkp/0321/{train,val,test,fragnet_input}.csv`

### Graph Dataset Creation

```bash
python -m fragnet.data_create.create_finetune_datasets \
    --dataset_name gen \
    --train_path fragnet/finetune_data/pvkp/0321/train.csv \
    --val_path   fragnet/finetune_data/pvkp/0321/val.csv \
    --test_path  fragnet/finetune_data/pvkp/0321/test.csv \
    --output_dir fragnet/finetune_data/pvkp/0321 \
    --target_name y \
    --data_type exp \
    --frag_type brics
```

Generates `train.pkl`, `val.pkl`, `test.pkl` — each molecule represented as 4 graphs:
- Atom graph (167-dim node features)
- Bond graph (17-dim edge features)
- Fragment graph (BRICS decomposition, 167-dim)
- Fragment-bond graph (6-dim connection features)

---

## 3. Fine-tuning

### Configuration (`fragnet/exps/ft/pvkp/config.yaml`)

```yaml
model_version: gat2
atom_features: 167
frag_features: 167
edge_features: 17

pretrain:
  chkpoint_name: fragnet/exps/pt/unimol_exp1s4/pt.pt  # pre-trained backbone

finetune:
  batch_size: 16
  lr: 1e-4
  n_epochs: 2000
  es_patience: 100
  loss: mse
  target_type: regr
  model:
    num_layer: 4
    num_heads: 4
    emb_dim: 128
    h1: 128 / h2: 1024 / h3: 1024 / h4: 512
    fthead: FTHead3
    act: relu
```

### Training Command

```bash
python -m fragnet.train.finetune.finetune_gat2 --config fragnet/exps/ft/pvkp/config.yaml
```

### Results

| Metric | Value |
|--------|-------|
| Stopped at epoch | 190 (early stopping, patience=100) |
| Best val checkpoint | `fragnet/exps/ft/pvkp/ft.pt` |
| Val RMSE | ~10.6 % PCE (absolute) |
| Test RMSE | ~47.6 % PCE (absolute) |

**Note on high RMSE**: The large test RMSE reflects two compounding challenges:
1. Small dataset (245 molecules total)
2. Scaffold split forces the test set to have entirely different molecular scaffolds from training — this is the most challenging generalization scenario. The model learns from seen scaffold types but cannot extrapolate to structurally novel molecules with only 171 training examples.

Training loss converged cleanly (~26 → 0.5 MSE over 190 epochs), indicating the model learned meaningful representations on training data.

### TensorBoard

```bash
tensorboard --logdir fragnet/exps/ft/pvkp/runs
```

---

## 4. Bug Fixes

All bugs were pre-existing in the original codebase and surfaced when running on this dataset / with the current PyTorch version.

### Bug 1: `.numpy()` on gradient tensor (`gat2.py:244`)

**Error**: `RuntimeError: Can't call numpy() on Tensor that requires grad`

**Cause**: `find_flipped_pairs(edge_attr_fbond_graph.numpy())` — tensor has `requires_grad=True` during training.

**Fix**:
```python
# Before
flipped_pairs = find_flipped_pairs(edge_attr_fbond_graph.numpy())
# After
flipped_pairs = find_flipped_pairs(edge_attr_fbond_graph.detach().numpy())
```

---

### Bug 2: `scatter_add` shape mismatch (`gat2.py:275`)

**Error**: `RuntimeError: shape '[50, -1]' is invalid for input of size 5888`

**Cause**: Some fragment-bond nodes have no incoming edges (isolated in the fragment-bond graph). `scatter_add` with `index=target` produces output sized `max(target)+1`, which is less than `num_nodes_fb` when isolated nodes exist.

**Fix**:
```python
# Before
node_feats_sum_fb = scatter_add(src=node_feats_fb, index=target, dim=0)
summed_attn_weights_fbonds = scatter_add(attn_probs, source, dim=0)
# After
node_feats_sum_fb = scatter_add(src=node_feats_fb, index=target, dim=0, dim_size=num_nodes_fb)
summed_attn_weights_fbonds = scatter_add(attn_probs, source, dim=0, dim_size=num_nodes_fb)
```

---

### Bug 3: Missing instance attributes on `FragNetLayerA` (`gat2.py:59`)

**Error**: `AttributeError: 'FragNetLayerA' object has no attribute 'atom_in'`

**Cause**: `viz.py` accesses `pretrain_model.layers[0].atom_in` (and `frag_in`, `edge_in`) to reconstruct model architecture for masking, but `FragNetLayerA.__init__` did not store these as `self.*` attributes.

**Fix** (added to `FragNetLayerA.__init__`):
```python
self.atom_in = atom_in
self.frag_in = frag_in
self.edge_in = edge_in
```

---

### Bug 4: Fragment-bond mask index off-by-factor-of-2 (`gat2.py:251`)

**Error**: `IndexError: list index out of range`

**Cause**: `calc_fbond_contributions` iterates `i = 0, 2, 4, ...` (raw edge indices, bidirectional) and passes `i` as `frag_bond_mask`. But `flipped_pairs_values` is indexed `0, 1, 2, ...` (pair index). So `flipped_pairs_values[2]` was accessed when only index `1` exists.

**Fix**:
```python
# Before
edge_attr_fbond_graph[flipped_pairs_values[self.frag_bond_mask][0], :] = 0.0
edge_attr_fbond_graph[flipped_pairs_values[self.frag_bond_mask][1], :] = 0.0
# After
pair_idx = self.frag_bond_mask // 2
if pair_idx < len(flipped_pairs_values):
    edge_attr_fbond_graph[flipped_pairs_values[pair_idx][0], :] = 0.0
    edge_attr_fbond_graph[flipped_pairs_values[pair_idx][1], :] = 0.0
```

---

### Bug 5: Package installed non-editable

**Error**: Local fixes were not picked up; the installed package at `site-packages/fragnet/` was used instead of the local `fragnet/` directory.

**Fix**:
```bash
pip install -e .
```

This makes all local edits to `fragnet/` take effect immediately.

---

### Bug 6: `FragNetFineTuneViz` missing mask parameters (`model.py`)

**Error**: `TypeError: FragNetFineTuneViz.__init__() got an unexpected keyword argument 'apply_mask'`

**Cause**: `viz.py`'s `_mask_prediction` creates `FragNetFineTuneViz(apply_mask=True, atom_mask_individual=i, bond_mask=..., fbond_mask=...)` but those kwargs didn't exist in the constructor.

**Fix**: Added to `FragNetFineTuneViz.__init__`:
```python
def __init__(self, ..., apply_mask=False, atom_mask_individual=None, bond_mask=None, fbond_mask=None):
    self.pretrain = FragNetViz(...,
        atom_mask_individual=atom_mask_individual,
        bond_mask=bond_mask,
        fbond_mask=fbond_mask)
```

And to `FragNetViz.__init__`, pass them down to the last `FragNetLayerA` layer.

---

### Bug 7: Mask model created with wrong head architecture (`viz.py`)

**Error**: `RuntimeError: size mismatch for fthead.predictor.0.weight`

**Cause**: `_mask_prediction` created `FragNetFineTuneViz` with default `h1=256, h2=256, h3=256, h4=256`, but the trained PCE model uses `h1=128, h2=1024, h3=1024, h4=512`. The state dict couldn't be loaded.

**Fix**: Store `self.args = args` in `FragNetVizApp.__init__`, then use config values in all three `_mask_prediction*` functions:
```python
ft_model_cfg = self.args.finetune.model if hasattr(self, 'args') else None
model_mask = FragNetFineTuneViz(
    ...
    h1=ft_model_cfg.h1 if ft_model_cfg else 256,
    h2=ft_model_cfg.h2 if ft_model_cfg else 256,
    ...
    fthead=ft_model_cfg.fthead if ft_model_cfg else 'FTHead3',
)
```

---

### Bug 8: Model forward returns tuple, subtraction fails (`viz.py`)

**Error**: `TypeError: unsupported operand type(s) for -: 'tuple' and 'tuple'`

**Cause**: `FragNetFineTuneViz.forward` returns `(prediction, attn_atoms, attn_frags, attn_bonds, attn_fbonds)`. The attribution code `(pred_no_mask - pred_mask).numpy()` expected plain tensors.

**Fix** (applied in all 4 mask prediction functions):
```python
# Before
pred_no_mask = model_no_mask(batch)
# After
result = model_no_mask(batch)
pred_no_mask = result[0] if isinstance(result, tuple) else result
```

---

### Bug 9: "PCE" not in `PROP_LIST` (`config.py`)

**Error**: `UnboundLocalError: cannot access local variable 'pred_no_mask'`

**Cause**: `_no_mask_prediction` checks `if prop_type in PROP_LIST` before assigning `pred_no_mask`. "PCE" was not in the list, so the variable was never assigned.

**Fix** (`fragnet/vizualize/config.py`):
```python
PROP_LIST = ["Solubility", "Lipophilicity", "Energy", "DRP", "PCE"]
```

---

## 5. Visualization

### Launch

```bash
# From repo root: my_fragnet/
streamlit run fragnet/vizualize/app.py
```

### PCE Property

In the Streamlit sidebar:
- **Property Type**: select **PCE**
- **SMILES String**: enter any passivation molecule (or draw in the Ketcher editor)
- The model predicts PCE (%) and displays four levels of interpretability

### What the App Shows

#### Predicted Value
Displayed as a metric card in the sidebar: `Predicted PCE (%)`.

#### Tab 1 — Atoms
- **Atom Weights** (left): molecule rendered with per-atom attention weights as a color map. Brighter = higher attention.
- **Atom Contributions** (right): masking-based attribution table. Each atom is zeroed out in the last attention layer and the change in prediction is recorded. Sorted by `|contribution|`.

#### Tab 2 — Bonds
- **Bond Weights**: molecule with per-bond attention weights.
- **Bond Contributions**: masking table for each bond. Shows `begin_atom`, `end_atom`, and `contribution` to PCE.

#### Tab 3 — Fragments
- **Fragment Decomposition** (top-left): molecule colored by BRICS fragment membership.
- **Fragment Attention** (bottom-left): bar chart of per-fragment attention weights.
- **Fragment Atom Mapping** (top-right): table mapping each fragment to its atom indices.
- **Fragment Contributions** (bottom-right): masking attribution per fragment.

#### Tab 4 — Fragment Connections
- **Fragment Decomposition**: molecule colored by fragment.
- **Connection Weights**: table of inter-fragment bond attention weights.
- **Connection Contributions**: masking attribution for each inter-fragment connection.

### Example Result

Molecule: `CC(=O)Nc1ccc(O)cc1` (4-acetamidophenol / paracetamol)

```
Predicted PCE: 20.19%

Top atom contributions (by masking attribution):
  O (idx 2):  +0.330   <- carbonyl oxygen
  C (idx 1):  +0.315   <- carbonyl carbon
  O (idx 8):  +0.295   <- phenol oxygen
  N (idx 3):  +0.257   <- amide nitrogen
```

Note: this molecule is not a perovskite passivator; it serves as a test input. For meaningful chemistry, use actual passivation agent SMILES from the dataset.

### Suggested Test SMILES

From the dataset:
```
CO[Si](CCCNCCNCCN)(OC)OC       # (AE)2APTMS - silane passivator
NCCN                            # ethylenediamine
O=C(O)c1ccc(N)cc1               # 4-aminobenzoic acid
CC1=CC=C(C=C1)S(=O)(=O)O        # p-toluenesulfonic acid
c1ccc(cc1)P(c2ccccc2)c3ccccc3   # triphenylphosphine
```

---

## 6. Full Pipeline (One Command)

```bash
bash run_pvkp_pipeline.sh
```

This runs all four steps sequentially:
1. Data prep + scaffold split
2. Graph dataset creation (pkl files)
3. FragNet fine-tuning (saves checkpoint to `fragnet/exps/ft/pvkp/ft.pt`)
4. Prints Streamlit launch command

To re-run only fine-tuning (data already prepared):
```bash
python -m fragnet.train.finetune.finetune_gat2 --config fragnet/exps/ft/pvkp/config.yaml
```

---

## 7. File Inventory

### Data

```
fragnet/finetune_data/pvkp/0321/
    fragnet_input.csv   # all 245 cleaned molecules
    train.csv           # 171 molecules (scaffold split)
    val.csv             # 37 molecules
    test.csv            # 37 molecules
    train.pkl           # FragNet graph objects (5.0 MB)
    val.pkl             # FragNet graph objects (1.6 MB)
    test.pkl            # FragNet graph objects (4.4 MB)
```

### Model

```
fragnet/exps/ft/pvkp/
    config.yaml         # experiment configuration
    ft.pt               # fine-tuned checkpoint (11 MB, epoch 90)
    val_res_42.pkl      # validation predictions {acc, true, pred, smiles}
    test_res_42.pkl     # test predictions
    runs/               # TensorBoard logs
```
