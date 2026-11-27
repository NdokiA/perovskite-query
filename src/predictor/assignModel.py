import argparse
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


@dataclass(frozen=True)
class ModelSpec:
    module: str
    class_name: str
    label: str
    init_params: tuple[str, ...]


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "xgb": ModelSpec(
        module="src.predictor.xgbPredictor",
        class_name="ModelTraining",
        label="XGBoost",
        init_params=("random_state", "step_rfe"),
    ),
    "xgbq": ModelSpec(
        module="src.predictor.xgbConfidence",
        class_name="ModelTraining",
        label="XGBoost Quantile / CQR",
        init_params=(
            "random_state",
            "step_rfe",
            "quantiles",
            "calibration_method",
            "cqr_method",
        ),
    ),
    "catboost": ModelSpec(
        module="src.predictor.catboostPredictor",
        class_name="ModelTraining",
        label="CatBoost",
        init_params=("random_state", "step_rfe"),
    ),
    "catboostq": ModelSpec(
        module="src.predictor.catboostConfidence",
        class_name="ModelTraining",
        label="CatBoost Quantile / CQR",
        init_params=(
            "random_state",
            "step_rfe",
            "quantiles",
            "calibration_method",
            "cqr_method",
        ),
    ),
    "tabpfn": ModelSpec(
        module="src.predictor.tabpfnPredictor",
        class_name="ModelTraining",
        label="TabPFN",
        init_params=(
            "random_state",
            "pfi_schedule",
            "max_steps",
            "pfi_repeats",
            "val_size",
        ),
    ),
}


def get_model_class(model_type: str):
    """Load and return the ModelTraining class for the given model type."""
    key = model_type.lower()
    if key not in MODEL_REGISTRY:
        supported = ", ".join(MODEL_REGISTRY)
        raise ValueError(f"Unknown model_type '{model_type}'. Expected one of: {supported}")
    spec = MODEL_REGISTRY[key]
    module = importlib.import_module(spec.module)
    return getattr(module, spec.class_name)


def create_trainer(model_type: str, data_path: str, save_model_path: str, **kwargs: Any):
    """Instantiate the trainer for `model_type` with its model-specific kwargs."""
    model_cls = get_model_class(model_type)
    return model_cls(data_path=data_path, save_model_path=save_model_path, **kwargs)


def run_training(trainer, model_label: str = "model", task: str = "both", cv: int = 5):
    """Run feature ranking and training pipeline for regression, classification, or both."""
    tasks = []
    if task in ("both", "regression"):
        tasks.append(("regression", True))
    if task in ("both", "classification"):
        tasks.append(("classification", False))

    for task_name, if_regression in tasks:
        print(f"Performing training procedure on {model_label} band gap {task_name} model")
        selected_features = trainer.feature_ranking(cv=cv, if_regression=if_regression)
        trainer.run_training_pipeline(selected_features, if_regression=if_regression, cv=cv)


def build_parser() -> argparse.ArgumentParser:
    """Build a unified CLI parser covering all predictor models."""
    parser = argparse.ArgumentParser(
        description="Unified wrapper for XGBoost, XGBoost-CQR, and TabPFN band-gap training."
    )

    core = parser.add_argument_group("Core arguments")
    core.add_argument(
        "--model-type",
        "--model_type",
        "-model_type",
        dest="model_type",
        type=str.lower,
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model backend to train: xgb, xgbq, or tabpfn.",
    )
    core.add_argument(
        "--data-path",
        "--data_path",
        "-data_path",
        dest="data_path",
        type=str,
        required=True,
        help="Path to the raw CSV dataset.",
    )
    core.add_argument(
        "--save-model-path",
        "--model-save-path",
        "--model_save_path",
        "-model-save_path",
        "-model_save_path",
        dest="save_model_path",
        type=str,
        required=True,
        help="Directory where trained models, rankings, and metrics will be saved.",
    )
    core.add_argument(
        "--task",
        type=str,
        default="both",
        choices=["both", "regression", "classification"],
        help="Which training task(s) to run (default: both).",
    )
    core.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5).",
    )
    core.add_argument(
        "--random-state",
        "--random_state",
        dest="random_state",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0).",
    )

    xgb_group = parser.add_argument_group("XGBoost / XGBQ arguments")
    xgb_group.add_argument(
        "--step",
        "--step-rfe",
        "--step_rfe",
        dest="step_rfe",
        type=float,
        default=0.05,
        help="Feature elimination step size for RFECV (default: 0.05).",
    )

    xgbq_group = parser.add_argument_group("XGBQ (Quantile / CQR) arguments")
    xgbq_group.add_argument(
        "--quantiles",
        nargs=3,
        type=float,
        default=(0.05, 0.5, 0.95),
        help="Desired quantiles (lower, median, upper) for prediction intervals.",
    )
    xgbq_group.add_argument(
        "--calibration-method",
        "--calibration_method",
        dest="calibration_method",
        type=str,
        default="sigmoid",
        choices=["sigmoid", "isotonic"],
        help="Probability calibration method for classification (default: sigmoid).",
    )
    xgbq_group.add_argument(
        "--no-cqr",
        dest="cqr_method",
        action="store_false",
        help="Disable Conformalized Quantile Regression (CQR) during regression training.",
    )

    tabpfn_group = parser.add_argument_group("TabPFN arguments")
    tabpfn_group.add_argument(
        "--pfi-schedule",
        "--pfi_schedule",
        dest="pfi_schedule",
        nargs="+",
        type=float,
        default=[0.05, 0.10, 0.20],
        help="Cumulative PFI mass fractions to prune per iteration.",
    )
    tabpfn_group.add_argument(
        "--max-steps",
        "--max_steps",
        dest="max_steps",
        type=int,
        default=None,
        help="Maximum number of PFI pruning iterations.",
    )
    tabpfn_group.add_argument(
        "--pfi-repeats",
        "--pfi_repeats",
        dest="pfi_repeats",
        type=int,
        default=5,
        help="Number of permutation repeats for PFI (default: 5).",
    )
    tabpfn_group.add_argument(
        "--val-size",
        "--val_size",
        dest="val_size",
        type=float,
        default=0.2,
        help="Validation split fraction used for TabPFN PFI pruning (default: 0.2).",
    )

    return parser

#python -m src.predictor.assignModel -model_type xgb -data_path data.csv -model-save_path modelPred/xgb --step 0.05
#python -m src.predictor.assignModel --model-type xgbq --data-path data.csv --save-model-path modelPred/xgbCQR --quantiles 0.05 0.5 0.95
#python -m src.predictor.assignModel --model-type tabpfn --data-path data.csv --save-model-path modelPred/tabPFN --pfi schedule 0.05 0.1 0.2 --pfi-repeats 5

def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    spec = MODEL_REGISTRY[args.model_type]
    model_kwargs = {name: getattr(args, name) for name in spec.init_params}

    trainer = create_trainer(
        model_type=args.model_type,
        data_path=args.data_path,
        save_model_path=args.save_model_path,
        **model_kwargs,
    )
    run_training(trainer, model_label=spec.label, task=args.task, cv=args.cv)


if __name__ == "__main__":
    main()
