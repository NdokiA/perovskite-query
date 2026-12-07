import argparse
import shutil
from pathlib import Path
import pandas as pd
from src.utils import load_json


class dataPrep:
    def __init__(self, data_path, target_path, is_append=True):
        self.data_path = Path(data_path)
        self.json_path = self.data_path / "QUERY.json"
        self.json_files = load_json(self.json_path)
        self.cif_dir = self.data_path / "CIF"
        self.target_path = Path(target_path)
        self.is_append = is_append

        self.target_path.mkdir(parents=True, exist_ok=True)
        shutil.copy("atom_init.json", self.target_path / "atom_init.json")

    def _load_or_init_id_prop(self):
        csv_path = self.target_path / "id_prop.csv"
        if self.is_append and csv_path.exists():
            return pd.read_csv(csv_path, names=["id", "target"]).to_dict(orient="list")
        return {"id": [], "target": []}

    def write_classification_data(self):
        id_prop = self._load_or_init_id_prop()
        for file in self.json_files:

            mpid = file["material_id"]
            is_semiconductor = int(file["band_gap"] > 0)

            id_prop["id"].append(mpid)
            id_prop["target"].append(is_semiconductor)
            shutil.copy(self.cif_dir / f"{mpid}.cif", self.target_path / f"{mpid}.cif")
        pd.DataFrame(id_prop).to_csv(self.target_path / "id_prop.csv", index=False, header=False)

    def write_regression_data(self):
        id_prop = self._load_or_init_id_prop()
        for file in self.json_files:
            mpid = file["material_id"]
            band_gap = file["band_gap"]

            if band_gap > 0:
                id_prop["id"].append(mpid)
                id_prop["target"].append(band_gap)
                shutil.copy(self.cif_dir / f"{mpid}.cif", self.target_path / f"{mpid}.cif")
        pd.DataFrame(id_prop).to_csv(self.target_path / "id_prop.csv", index=False, header=False)

    def write_inference_data(self):
        id_prop = {
            "id": [file["material_id"] for file in self.json_files],
            "target": [0] * len(self.json_files),
        }
        pd.DataFrame(id_prop).to_csv(self.target_path / "id_prop.csv", index=False, header=False)


def get_parser(include_step: bool = True):
    parser = argparse.ArgumentParser(
        description="Move the database to fit with CGCNN's data format"
    )

    parser.add_argument(
        "data_path",
        type=str,
        help="Path to the raw dataset.",
    )
    parser.add_argument(
        "target_path",
        type=str,
        help="Path to the target CGCNN's data path",
    )
    parser.add_argument(
        "mode",
        type=str,
        choices=["reg", "regression", "cla", "classification", "inf", "inference"],
        help="Mode for Data Prep (available: reg/regression, cla/classification, inf/inference)",
    )
    parser.add_argument(
        "--no-append",
        dest="is_append",
        action="store_false",
        default=True,
        help="Overwrite existing id_prop.csv instead of appending to it (default: append)",
    )
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args()

    cgcnnPrep = dataPrep(
        data_path=args.data_path,
        target_path=args.target_path,
        is_append=args.is_append,
    )
    match args.mode:
        case "reg" | "regression":
            cgcnnPrep.write_regression_data()
        case "cla" | "classification":
            cgcnnPrep.write_classification_data()
        case "inf" | "inference":
            cgcnnPrep.write_inference_data()