"""
Prepare PVK passivation data for FragNet fine-tuning.

Steps:
  1. Load raw CSV, clean SMILES (largest fragment + RDKit canonicalize)
  2. Scaffold-split into train/val/test
  3. Save CSVs to --output_dir

Usage:
  python pvk_prepare_split.py \
      --input  20260127_passivate_merged_clean.csv \
      --output_dir fragnet/finetune_data/pvkp/0321 \
      --frac_train 0.7 --frac_val 0.15 --frac_test 0.15
"""

import argparse
import os
import sys

import pandas as pd
from rdkit import Chem

# Make sure the fragnet package is importable when running from repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fragnet.dataset.splitters import ScaffoldSplitter


def largest_fragment(smi):
    if "." in smi:
        frags = sorted(smi.split("."), key=len, reverse=True)
        return frags[0]
    return smi


def canonicalize(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def main(args):
    df = pd.read_csv(args.input)

    # Keep rows with valid SMILES and positive PCE
    df = df.dropna(subset=["SMILES1", "pce"])
    df = df[df["pce"] > 0].reset_index(drop=True)

    smiles_list, pce_list = [], []
    for _, row in df.iterrows():
        smi = largest_fragment(str(row["SMILES1"]))
        smi = canonicalize(smi)
        if smi is None:
            continue
        smiles_list.append(smi)
        pce_list.append(float(row["pce"]))

    out = pd.DataFrame({"smiles": smiles_list, "y": pce_list})
    print(f"Total valid molecules: {len(out)}")

    # Scaffold split
    splitter = ScaffoldSplitter()
    train_df, val_df, test_df = splitter.split(
        out,
        frac_train=args.frac_train,
        frac_valid=args.frac_val,
        frac_test=args.frac_test,
        seed=args.seed,
    )

    print(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "train.csv")
    val_path   = os.path.join(args.output_dir, "val.csv")
    test_path  = os.path.join(args.output_dir, "test.csv")
    all_path   = os.path.join(args.output_dir, "fragnet_input.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    out.to_csv(all_path, index=False)

    print(f"Saved to {args.output_dir}/  (train/val/test/fragnet_input.csv)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",      default="20260127_passivate_merged_clean.csv")
    parser.add_argument("--output_dir", default="fragnet/finetune_data/pvkp/0321")
    parser.add_argument("--frac_train", type=float, default=0.7)
    parser.add_argument("--frac_val",   type=float, default=0.15)
    parser.add_argument("--frac_test",  type=float, default=0.15)
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()
    main(args)
