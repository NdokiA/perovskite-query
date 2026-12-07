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
        module="src.predictor.predict.xgbPredictor",
        class_name="ModelTraining",
        label="XGBoost",
        init_params=("random_state", "step_rfe"),
    ),
    "catboost": ModelSpec(
        module="src.predictor.predict.catboostPredictor",
        class_name="ModelTraining",
        label="CatBoost",
        init_params=("random_state", "step_rfe"),
    ),
    "svm": ModelSpec(
        module="src.predictor.predict.svmPredictor",
        class_name="ModelTraining",
        label="SVM",
        init_params=("random_state", "step_rfe"),
    ),
    "reg": ModelSpec(
        module="src.predictor.predict.regPredictor",
        class_name="ModelTraining",
        label="Regression",
        init_params=("random_state", "step_rfe"),
    ),
    "tabpfn": ModelSpec(
        module="src.predictor.predict.tabpfnPredictor",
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
    "xgbq": ModelSpec(
        module="src.predictor.confidence.xgbConfidence",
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
    "catboostq": ModelSpec(
        module="src.predictor.confidence.catboostConfidence",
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
    "cgcnn": ModelSpec(
        module="src.predictor.predict.cgcnnPredictor",
        class_name="ModelTraining",
        label="CGCNN",
        init_params=(
            "task",
            "resume",
            "cuda",
            "workers",
            "epochs",
            "start_epoch",
            "batch_size",
            "lr",
            "lr_milestones",
            "momentum",
            "weight_decay",
            "optim",
            "atom_fea_len",
            "h_fea_len",
            "n_conv",
            "n_h",
            "test_size",
            "random_state",
            "cv",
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
    if model_type.lower() == "cgcnn":
        return model_cls(data_dir=data_path, save_model_path=save_model_path, **kwargs)
    return model_cls(data_path=data_path, save_model_path=save_model_path, **kwargs)


def run_training(trainer, model_label: str = "model", task: str = "both", cv: int = 5):
    """Run feature ranking and training pipeline for regression, classification, or both."""
    if not hasattr(trainer, "feature_ranking"):
        print(f"Performing training procedure on {model_label} band gap {task} model")
        trainer.run_training_pipeline()
        return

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
        description=(
            "Unified wrapper for band-gap training across tabular models "
            "(XGBoost, CatBoost, SVM, Linear/Logistic Regression, TabPFN, "
            "XGBoost-CQR, CatBoost-CQR) and CGCNN."
        )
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
        help=f"Model backend to train: {', '.join(MODEL_REGISTRY.keys())}.",
    )
    core.add_argument(
        "--data-path",
        "--data_path",
        "-data_path",
        dest="data_path",
        type=str,
        required=True,
        help="Path to the raw CSV dataset (or CGCNN dataset directory for --model-type cgcnn).",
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

    cgcnn_group = parser.add_argument_group("CGCNN arguments")
    cgcnn_group.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to CGCNN checkpoint to resume training from (default: None).",
    )
    cgcnn_group.add_argument(
        "--disable-cuda",
        "--disable_cuda",
        dest="cuda",
        action="store_false",
        default=True,
        help="Disable CUDA for CGCNN even if a GPU is available.",
    )
    cgcnn_group.add_argument(
        "-j",
        "--workers",
        type=int,
        default=0,
        metavar="N",
        help="Number of data loading workers for CGCNN (default: 0).",
    )
    cgcnn_group.add_argument(
        "--epochs",
        type=int,
        default=30,
        metavar="N",
        help="Number of total epochs to run for CGCNN (default: 30).",
    )
    cgcnn_group.add_argument(
        "--start-epoch",
        "--start_epoch",
        dest="start_epoch",
        type=int,
        default=0,
        metavar="N",
        help="Manual start epoch number for CGCNN restarts (default: 0).",
    )
    cgcnn_group.add_argument(
        "-b",
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=256,
        metavar="N",
        help="Mini-batch size for CGCNN (default: 256).",
    )
    cgcnn_group.add_argument(
        "--lr",
        "--learning-rate",
        "--learning_rate",
        dest="lr",
        type=float,
        default=0.01,
        metavar="LR",
        help="Initial learning rate for CGCNN (default: 0.01).",
    )
    cgcnn_group.add_argument(
        "--lr-milestones",
        "--lr_milestones",
        dest="lr_milestones",
        nargs="+",
        type=int,
        default=[100],
        metavar="N",
        help="Epoch milestones for CGCNN MultiStepLR scheduler (default: [100]).",
    )
    cgcnn_group.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        metavar="M",
        help="Momentum for CGCNN SGD optimizer (default: 0.9).",
    )
    cgcnn_group.add_argument(
        "--weight-decay",
        "--weight_decay",
        "--wd",
        dest="weight_decay",
        type=float,
        default=0.0,
        metavar="W",
        help="Weight decay for CGCNN optimizer (default: 0.0).",
    )
    cgcnn_group.add_argument(
        "--optim",
        choices=["SGD", "Adam"],
        default="Adam",
        help="Optimizer for CGCNN: SGD or Adam (default: Adam).",
    )
    cgcnn_group.add_argument(
        "--atom-fea-len",
        "--atom_fea_len",
        dest="atom_fea_len",
        type=int,
        default=64,
        metavar="N",
        help="Number of hidden atom features in CGCNN conv layers (default: 64).",
    )
    cgcnn_group.add_argument(
        "--h-fea-len",
        "--h_fea_len",
        dest="h_fea_len",
        type=int,
        default=128,
        metavar="N",
        help="Number of hidden features after pooling in CGCNN (default: 128).",
    )
    cgcnn_group.add_argument(
        "--n-conv",
        "--n_conv",
        dest="n_conv",
        type=int,
        default=3,
        metavar="N",
        help="Number of convolutional layers in CGCNN (default: 3).",
    )
    cgcnn_group.add_argument(
        "--n-h",
        "--n_h",
        dest="n_h",
        type=int,
        default=1,
        metavar="N",
        help="Number of hidden layers after pooling in CGCNN (default: 1).",
    )
    cgcnn_group.add_argument(
        "--test-size",
        "--test_size",
        dest="test_size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for the CGCNN test split (default: 0.2).",
    )

    return parser

#python -m src.predictor.assignModel -model_type xgb -data_path data.csv -model-save_path modelPred/xgb --step 0.05
#python -m src.predictor.assignModel --model-type xgbq --data-path data.csv --save-model-path modelPred/xgbCQR --quantiles 0.05 0.5 0.95
#python -m src.predictor.assignModel --model-type tabpfn --data-path data.csv --save-model-path modelPred/tabPFN --pfi-schedule 0.05 0.1 0.2 --pfi-repeats 5
#python -m src.predictor.assignModel --model-type cgcnn --data-path cgcnn_data/ --save-model-path modelPred/cgcnn --task regression --epochs 30 --cv 5

def main(argv: list[str] | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.model_type == "cgcnn" and args.task == "both":
        parser.error(
            "CGCNN requires --task regression or --task classification "
            "(each CGCNN data_dir contains a single task-specific id_prop.csv)."
        )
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
