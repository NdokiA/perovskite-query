"""Convert Perov5 CSV datasets to JSON metadata and CIF structure files."""

import argparse
import os

import pandas as pd
from tqdm import tqdm
from ..queryStructure import queryStructure as qS
from pymatgen.core import Structure


class queryPerov5(qS):
    def __init__(self, QUERY_DIRS="PQUERY"):

        super().__init__(
            QUERY_DIRS=QUERY_DIRS,
            log_name="query.log",
        )
        self.DIRS = self.query_dir
        self.CIF_DIRS = self.cif_dirs

    def _extract_cif(self,doc):
        """
        Loads the structure from its .cif file
        """

        cif_path = os.path.join(self.CIF_DIRS, doc["material_id"] + ".cif")
        structure = Structure.from_file(cif_path)
        return structure
    
    def save_cif(self, data):
        """
        Save structure to CIF files
        """
        structure = data["structure"]

        cif_path = os.path.join(
            self.cif_dirs,
            f"{data['material_id']}.cif"
        )

        with open(cif_path, "w") as f:
            f.write(structure)

    def _obtain_data(self):
        dataset_path = [
            path for path in self.DIRS.iterdir()
            if path.is_file() and path.suffix.lower() == ".csv"
        ]

        perov5_data = pd.concat(
            [pd.read_csv(path) for path in dataset_path],
            ignore_index=True
        )

        perov5_data.rename(columns={'cif': 'structure', 'formula': 'formula_pretty'}, inplace=True)

        perov5_dict = perov5_data.to_dict(orient="records")

        return perov5_dict
    
    def processing_perov5(self):
        docs = self._obtain_data()
        for doc in tqdm(
            docs,
            desc="Processing query results",
            unit="material"
        ):
    
            self.save_cif(doc)
            self.save_json(doc)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert Perov5 CSV files into query JSON and CIF outputs."
    )
    parser.add_argument(
        "directory", nargs="?", default="PQUERY",
        help="Directory containing Perov5 CSV files and receiving outputs."
    )
    args = parser.parse_args(argv)
    queryPerov5(QUERY_DIRS=args.directory).processing_perov5()


if __name__ == "__main__":
    main()
