from src.predictor.exploreFingerprint import fingerprintPerovskite
from pathlib import Path
import importlib
import sys
import joblib
import pandas as pd
import argparse

chemfp = fingerprintPerovskite.chemical_fingerprint
strfp = fingerprintPerovskite.structural_fingerprint
load_structure = fingerprintPerovskite.load_structure

class modelInference:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.regression_model = self.load_model(
            self.model_dir / "model_regression.pkl"
        )
        self.classification_model = self.load_model(
            self.model_dir / "model_classification.pkl"
        )

    def load_model(self, model_path):
        return joblib.load(model_path)

    def obtain_fp(self, filepath):
        structure = load_structure(filepath)
        chem_vector, chem_labels = chemfp(structure, with_labels=True)
        str_vector, str_labels = strfp(structure, with_labels=True)

        row = {}
        row.update(zip(chem_labels, chem_vector.tolist()))
        row.update(zip(str_labels, str_vector.tolist()))
        return pd.DataFrame([row])

    def predict(self, filepath):
        filepath = Path(filepath)
        features = self.obtain_fp(filepath)
        is_semiconductor = bool(self.classification_model.predict(features)[0])
        return float(self.regression_model.predict(features)[0]) if is_semiconductor else 0.0

    def predict_batch(self, cif_folder):
        cif_folder = Path(cif_folder)
        bandgap_dict = {"filename": [],
                       "bandgap": []}
        for filepath in cif_folder.glob("*.cif"):
            bandgap_dict["filename"].append(filepath.stem)
            bandgap_dict["bandgap"].append(self.predict(filepath))
        return pd.DataFrame(bandgap_dict)

def get_parser():
    parser = argparse.ArgumentParser(
        description="Predict bandgaps from a folder of CIF files."
    )
    parser.add_argument(
        "-m", "--model_directory",
        type=Path,
        required=True,
        help="Directory containing model_regression.pkl and model_classification.pkl",
    )
    parser.add_argument(
        "-c", "--cif_folder",
        type=Path,
        required=True,
        help="Folder containing input .cif files",
    )
    parser.add_argument(
        "-o", "--csv_file",
        type=Path,
        default=Path("bandgap_predictions.csv"),
        help="Path to save the output CSV file (default: bandgap_predictions.csv)",
    )
    return parser


if __name__ == "__main__":
    args = get_parser().parse_args()

    # Create parent directories if the CSV path includes new folders
    args.csv_file.parent.mkdir(parents=True, exist_ok=True)

    inference = modelInference(model_dir=args.model_directory)
    results_df = inference.predict_batch(cif_folder=args.cif_folder)
    results_df.to_csv(args.csv_file, index=False)