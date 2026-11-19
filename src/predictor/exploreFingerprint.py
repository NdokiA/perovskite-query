from __future__ import annotations 
import sys
from pathlib import Path

from typing import Sequence
import pandas as pd 
import numpy as np 
from pymatgen.core import Structure 
from tqdm.auto import tqdm
from src.utils import load_json

from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.site import CrystalNNFingerprint
from functools import lru_cache

import argparse

_STATS = ("mean", "std_dev", "minimum", "maximum")

@lru_cache(maxsize=1)
def _magpie():
    return ElementProperty.from_preset("magpie")

@lru_cache(maxsize=1)
def _cnn_fp():
    return CrystalNNFingerprint.from_preset("ops")

class fingerprintPerovskite:
    def __init__(self, query_dir, save_path):
        dir_ = Path(query_dir)
        self.save_path = Path(save_path)
        self.cif_dirs = dir_ / "OXI_CIF"
        self.query_json = dir_ / "QUERY.json"

        docs = load_json(self.query_json)
        self.query_docs = {doc["material_id"]: doc for doc in docs}

    @staticmethod
    def load_structure(file_path):
        s = Structure.from_file(file_path)
        return s

    @staticmethod
    def chemical_fingerprint(structure, with_labels=False):
        magpie = _magpie()
        vector = np.asarray(
            magpie.featurize(structure.composition.element_composition),
            dtype=float
        )
        return (vector, magpie.feature_labels()) if with_labels else vector

    @staticmethod
    def structural_fingerprint(structure, site_indices=None, with_labels=False):
        cnn = _cnn_fp()
        idx: Sequence[int] = (
            range(len(structure)) if site_indices is None else list(site_indices)
        )
        if not len(idx):
            raise ValueError("structural_fingerprint: empty site selection")
        rows = np.array([cnn.featurize(structure, i) for i in idx], dtype=float)
        vector = np.concatenate([rows.mean(0), rows.std(0), rows.min(0), rows.max(0)])

        if not with_labels:
            return vector
        base = cnn.feature_labels()
        return vector, [f"{s} {b}" for s in _STATS for b in base]

    def obtain_bandgap(self, mpid):
        keys = ["material_id", "formula_pretty", "band_gap", "is_gap_direct"]
        return {key: self.query_docs[mpid].get(key) for key in keys}

    def obtain_database(self, mpid):
        cif_path = self.cif_dirs / f"{mpid}.cif"
        structure = self.load_structure(cif_path)

        chem_vector, chem_labels = self.chemical_fingerprint(structure, with_labels=True)
        str_vector, str_labels = self.structural_fingerprint(structure, with_labels=True)
        bandgap_info = self.obtain_bandgap(mpid)

        row = dict(bandgap_info)
        row.update(zip(chem_labels, chem_vector.tolist()))
        row.update(zip(str_labels, str_vector.tolist()))
        return row

    def convert(self):
        dataset = []
        for mpid in tqdm(list(self.query_docs.keys()), desc="Fingerprint Conversion", unit="mpids"):
            dataset.append(self.obtain_database(mpid))
        return pd.DataFrame(dataset)

    def save_data(self, df):
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        if self.save_path.is_file():
            avail_df = pd.read_csv(self.save_path)
            df = pd.concat([avail_df, df], ignore_index=True).drop_duplicates(subset="material_id")
        df.to_csv(self.save_path, index=False)

def main(argv=None):
    """Run the conversion pipeline using the selected query directory."""
    parser = argparse.ArgumentParser(
        description="Convert structure data into its corresponding fingerprint."
    )
    parser.add_argument(
        "query_dirs",
        nargs="?",
        default="QUERY",
        help="Path to the query directory (default: QUERY)",
    )
    parser.add_argument(
        "save_path",
        nargs="?",
        default=None,
        help="Path to the output CSV file (default: <query_dirs>/FINGERPRINTS.csv)",
    )

    args = parser.parse_args(argv)
    save_path = args.save_path or (Path(args.query_dirs) / "FINGERPRINTS.csv")
    fpConversion = fingerprintPerovskite(args.query_dirs, save_path)
    fpDataset = fpConversion.convert()
    fpConversion.save_data(fpDataset)

if __name__ == "__main__":
    main()

    