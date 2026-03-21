import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import argparse

def largest_fragment(smi):
    """含 . 的 SMILES 取最大片段"""
    if '.' in smi:
        frags = smi.split('.')
        frags = sorted(frags, key=lambda s: len(s), reverse=True)
        return frags[0]
    return smi

def validate_smiles(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except:
        return None

def main(args):
    df = pd.read_csv(args.input)

    # 只保留 SMILES1 和 pce 不为空、pce > 0 的行
    df = df.dropna(subset=['SMILES1', 'pce'])
    df = df[df['pce'] > 0].reset_index(drop=True)

    # 标准化 SMILES：取最大片段 + RDKit 规范化
    smiles_list, pce_list = [], []
    for _, row in df.iterrows():
        smi = largest_fragment(str(row['SMILES1']))
        smi = validate_smiles(smi)
        if smi is None:
            continue
        smiles_list.append(smi)
        pce_list.append(row['pce'])

    out = pd.DataFrame({'smiles': smiles_list, 'y': pce_list})
    out.to_csv(args.output, index=False)
    print(f"保存完成：{len(out)} 条数据 → {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="原始CSV路径")
    parser.add_argument("--output", default="fragnet_input.csv", help="输出CSV路径")
    args = parser.parse_args()
    main(args)
