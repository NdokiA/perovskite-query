import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.model_loading import save_fitted_tabpfn_model, load_fitted_tabpfn_model

from src.predictor.predict.xgbPredictor import FeaturePruner, ModelTraining as xgbModel, get_parser


class ModelTraining(xgbModel):
    def __init__(
        self,
        data_path,
        save_model_path,
        random_state=0,
        pfi_schedule=(0.05, 0.10, 0.20),
        max_steps=None,
        pfi_repeats=5,
        val_size=0.2,
    ):
        super().__init__(
            data_path=data_path,
            save_model_path=save_model_path,
            random_state=random_state,
        )
        self.pfi_schedule = list(pfi_schedule)
        self.max_steps = max_steps
        self.pfi_repeats = pfi_repeats
        self.val_size = val_size

    def build_model(self, if_regression: bool = True):
        if if_regression:
            return TabPFNRegressor(random_state=self.random_state)
        return TabPFNClassifier(random_state=self.random_state)

    def _scoring_metric(self, if_regression: bool):
        if if_regression:
            return "r2", lambda y_true, y_pred: r2_score(y_true, y_pred)
        scorer = make_scorer(f1_score, average="weighted", zero_division=0)
        return scorer, lambda y_true, y_pred: f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        )

    def _fit_and_compute_pfi(
        self, X_sub_train, y_sub_train, X_val, y_val, features, if_regression: bool
    ):
        scoring, metric_fn = self._scoring_metric(if_regression)
        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("predictor", self.build_model(if_regression)),
            ]
        )
        pipeline.fit(X_sub_train[features], y_sub_train)
        val_score = float(metric_fn(y_val, pipeline.predict(X_val[features])))

        pfi = permutation_importance(
            pipeline,
            X_val[features],
            y_val,
            scoring=scoring,
            n_repeats=self.pfi_repeats,
            random_state=self.random_state,
            n_jobs=1,
        )
        return val_score, pfi.importances_mean

    @staticmethod
    def _select_survivors(features, importances, drop_fraction, min_features=1):
        """Drop non-positive PFI features plus lowest positive features up to drop_fraction of total positive PFI mass."""
        pairs = list(zip(features, importances))
        positive = sorted(
            [(f, imp) for f, imp in pairs if imp > 0],
            key=lambda item: item[1],
        )

        if not positive:
            best_feat = max(pairs, key=lambda item: item[1])[0]
            return [best_feat]

        total_pos = sum(imp for _, imp in positive)
        dropped = {f for f, imp in pairs if imp <= 0}
        remaining_count = len(features) - len(dropped)

        cum_mass = 0.0
        for feat, imp in positive:
            if remaining_count <= min_features:
                break
            if (cum_mass + imp) / total_pos <= drop_fraction:
                dropped.add(feat)
                cum_mass += imp
                remaining_count -= 1
            else:
                break

        return [f for f in features if f not in dropped]

    def feature_ranking(self, cv=None, if_regression: bool = True):
        """Iterative PFI-mass pruning on an internal validation split (no CV)."""
        condition = "regression" if if_regression else "classification"
        X_train, _, y_train, _ = self.which_data(if_regression)

        stratify = y_train if not if_regression else None
        X_sub_train, X_val, y_sub_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=self.val_size,
            random_state=self.random_state,
            stratify=stratify,
        )

        current_features = X_train.columns.tolist()
        val_score, current_pfi = self._fit_and_compute_pfi(
            X_sub_train, y_sub_train, X_val, y_val, current_features, if_regression
        )

        best_score = val_score
        best_features = list(current_features)
        last_importance = dict(zip(current_features, current_pfi))
        drop_rounds = []

        print(
            f"[PFI Step 0 | baseline] features={len(current_features)} | val_score={val_score:.4f}"
        )

        schedule = (
            self.pfi_schedule[: self.max_steps]
            if self.max_steps is not None
            else self.pfi_schedule
        )

        for step_idx, drop_frac in enumerate(schedule, start=1):
            survivors = self._select_survivors(
                current_features, current_pfi, drop_frac, min_features=1
            )
            if len(survivors) == len(current_features):
                print(
                    f"[PFI Step {step_idx} | drop<={drop_frac:.0%}] no features qualified, skipping refit"
                )
                continue

            dropped_now = [f for f in current_features if f not in set(survivors)]
            drop_rounds.append(dropped_now)

            current_features = survivors
            val_score, current_pfi = self._fit_and_compute_pfi(
                X_sub_train, y_sub_train, X_val, y_val, current_features, if_regression
            )
            for feat, imp in zip(current_features, current_pfi):
                last_importance[feat] = imp

            print(
                f"[PFI Step {step_idx} | drop<={drop_frac:.0%}] features={len(current_features)} | val_score={val_score:.4f}"
            )

            if val_score > best_score:
                best_score = val_score
                best_features = list(current_features)

            if len(current_features) <= 1:
                break

        best_set = set(best_features)
        rank_map = {f: 1 for f in best_features}
        n_rounds = len(drop_rounds)
        for round_idx, dropped_feats in enumerate(drop_rounds):
            rank_val = 2 + (n_rounds - 1 - round_idx)
            for feat in dropped_feats:
                if feat not in best_set:
                    rank_map[feat] = rank_val

        report_df = pd.DataFrame(
            {
                "feature": X_train.columns.tolist(),
                "selected": [f in best_set for f in X_train.columns],
                "rank": [rank_map.get(f, 2) for f in X_train.columns],
                "importance": [last_importance.get(f, np.nan) for f in X_train.columns],
            }
        )
        report_df = report_df.sort_values(
            by=["rank", "importance"], ascending=[True, False]
        ).reset_index(drop=True)

        save_path = self.save_model_path / f"feature_ranking_{condition}.csv"
        report_df.to_csv(save_path, index=False)
        print(
            f"Selected {len(best_features)}/{X_train.shape[1]} features (best val_score={best_score:.4f}) -> {save_path}"
        )

        return best_features

    def train_model(self, selected_feature_names, if_regression=True, cv=5):
        condition = "regression" if if_regression else "classification"
        X_train, X_test, y_train, y_test = self.which_data(if_regression)
        predictor = self.build_model(if_regression)
        primary_scoring, _ = self._scoring_metric(if_regression)
        scoring = (
            {
                "r2": primary_scoring,
                "neg_mean_absolute_error": "neg_mean_absolute_error",
            }
            if if_regression
            else {
                "f1_weighted": primary_scoring,
                "accuracy": "accuracy",
                "f1_macro": "f1_macro",
            }
        )

        pipeline = Pipeline(
            steps=[
                ("pruner", FeaturePruner(selected_feature_names)),
                ("scaler", StandardScaler()),
                ("predictor", predictor),
            ]
        )

        kfold = KFold(n_splits=cv, random_state=self.random_state, shuffle=True)
        cv_results = cross_validate(
            pipeline, X_train, y_train, cv=kfold, scoring=scoring, n_jobs=1, verbose=1
        )
        pipeline.fit(self.X_train, self.y_train)

        metrics = self.evaluate_model(
            if_regression,
            x_train=X_train,
            x_test=X_test,
            y_train=y_train,
            y_test=y_test,
            model=pipeline,
        )

        for name in scoring:
            scores = cv_results[f"test_{name}"]
            print(
                f"Mean CV Score ({condition}, {name}): "
                f"{scores.mean():.4f} +/- {scores.std():.4f}"
            )
        metrics_cv = pd.DataFrame(
            {
                f"split{i}_test_{name}": [cv_results[f"test_{name}"][i]]
                for name in scoring
                for i in range(cv)
            }
        )

        return pipeline, metrics, metrics_cv

    def save_model(self, model):
        self.save_model_path.mkdir(parents=True, exist_ok=True)

        tabpfn_path = self.save_model_path / "tabpfn_model.tabpfn_fit"
        save_fitted_tabpfn_model(model.named_steps["predictor"], tabpfn_path)

        scaler_path = self.save_model_path / "scaler.pkl"
        joblib.dump(model.named_steps["scaler"], scaler_path)

        print(f"TabPFN model exported to: {tabpfn_path}")
        print(f"Scaler exported to: {scaler_path}")
    
    def run_training_pipeline(
        self, selected_features, if_regression=True, param_grid=None, cv=5
    ):
        model, metrics, metrics_cv = self.train_model(
            selected_features, if_regression=if_regression, cv=cv
        )
        self.save_model(model, if_regression)

        condition = "regression" if if_regression else "classification"
        metrics_path = self.save_model_path / f"metrics_{condition}.csv"
        metrics_cv_path = self.save_model_path / f"metrics_cv_{condition}.csv"
        metrics.to_csv(metrics_path, index_label="metric")
        metrics_cv.to_csv(metrics_cv_path, index_label="metric")


if __name__ == "__main__":
    parser = get_parser(include_step=False)
    parser.add_argument(
        "--pfi-schedule",
        nargs="+",
        type=float,
        default=[0.05, 0.10, 0.20],
        help="Cumulative PFI mass fractions to prune per iteration.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum number of PFI pruning iterations.",
    )
    parser.add_argument(
        "--pfi-repeats",
        type=int,
        default=5,
        help="Number of permutation repeats for PFI.",
    )
    args = parser.parse_args()

    trainer = ModelTraining(
        save_model_path=args.save_model_path,
        data_path=args.data_path,
        random_state=args.random_state,
        pfi_schedule=args.pfi_schedule,
        max_steps=args.max_steps,
        pfi_repeats=args.pfi_repeats,
    )
    # predictive
    print("Performing training procedure on band gap regression model")
    selected_features = trainer.feature_ranking(if_regression=True)
    trainer.run_training_pipeline(selected_features, if_regression=True)

    # classifier
    print("Performing training procedure on band gap classification model")
    selected_features_c = trainer.feature_ranking(if_regression=False)
    trainer.run_training_pipeline(selected_features_c, if_regression=False)
