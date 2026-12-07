import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    make_scorer,
    mean_absolute_error,
    mean_pinball_loss,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.frozen import FrozenEstimator

from mapie.regression import ConformalizedQuantileRegressor
from mapie.metrics.regression import regression_coverage_score

from src.predictor.predict.xgbPredictor import FeaturePruner, ModelTraining as xgbModel, get_parser


class ModelTraining(xgbModel):
    def __init__(
        self,
        data_path,
        save_model_path,
        random_state=0,
        step_rfe=0.05,
        quantiles=(0.05, 0.5, 0.95),
        calibration_method="sigmoid",
        cqr_method = True
    ):
        self.quantiles = list(quantiles)
        self.calibration_method = calibration_method
        self.cqr_method = cqr_method

        
        super().__init__(
            data_path=data_path,
            save_model_path=save_model_path,
            random_state=random_state,
            step_rfe=step_rfe,
        )

    def build_model(self, if_regression: bool = True, quantile_alpha=None, **kwargs):
        """Select quantile regressor or binary:logistic classifier."""
        if if_regression:
            alpha = self.quantiles if quantile_alpha is None else quantile_alpha
            return xgb.XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=alpha,
                random_state=self.random_state,
                **kwargs
            )
        return xgb.XGBClassifier(
            objective="binary:logistic",
            random_state=self.random_state,
        )

    def feature_ranking(self, cv=5, if_regression: bool = True):
        """Use median quantile (0.5) for RFECV so predictions stay 1D."""
        if not if_regression:
            return super().feature_ranking(cv=cv, if_regression=False)

        orig_build = self.build_model
        self.build_model = lambda reg=True: orig_build(reg, quantile_alpha=0.5)
        try:
            return super().feature_ranking(cv=cv, if_regression=True)
        finally:
            self.build_model = orig_build

    def _quantile_pinball_scorer(self):
        """Mean negative pinball loss across all configured quantiles."""
        quantiles = self.quantiles

        def _score(y_true, y_pred):
            losses = [
                mean_pinball_loss(y_true, y_pred[:, i], alpha=q)
                for i, q in enumerate(quantiles)
            ]
            return -float(np.mean(losses))

        return make_scorer(_score, greater_is_better=True)

    def _median_r2_scorer(self):
        """R² score evaluated on the median quantile prediction column."""
        mid_idx = (
            self.quantiles.index(0.5)
            if 0.5 in self.quantiles
            else len(self.quantiles) // 2
        )

        def _score(y_true, y_pred):
            pred = y_pred[:, mid_idx] if np.ndim(y_pred) == 2 else y_pred
            return float(r2_score(y_true, pred))

        return make_scorer(_score, greater_is_better=True)

    def tune_model(self, selected_feature_names, param_grid=None, cv=5, if_regression=True):
        """Tune hyperparameters, then calibrate classifier post-tuning."""
        condition = "regression" if if_regression else "classification"
        X_train, X_test, y_train, y_test = self.which_data(if_regression)
        
        X_train_true, X_calib, y_train_true, y_calib = train_test_split(
            X_train, y_train, test_size=0.15, random_state=self.random_state)
        
        predictor = self.build_model(if_regression)

        pipeline = Pipeline(
            steps=[
                ("pruner", FeaturePruner(selected_feature_names)),
                ("scaler", StandardScaler()),
                ("predictor", predictor),
            ]
        )
        if param_grid is None:
            param_grid = {
                "predictor__n_estimators": [100, 200],
                "predictor__max_depth": [3, 5, 7],
                "predictor__learning_rate": [0.01, 0.05, 0.1],
                "predictor__subsample": [0.8, 1.0],
            }

        use_cqr = if_regression and self.cqr_method
        scoring = (
            {
                "quantile_pinball": self._quantile_pinball_scorer(),
                "r2": self._median_r2_scorer(),
            }
            if if_regression
            else {
                "accuracy": "accuracy",
                "f1_macro": "f1_macro",
            }
        )
        refit_metric = "quantile_pinball" if if_regression else "accuracy"
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=-1,
            refit=refit_metric,
        )
        grid_search.fit(X_train_true, y_train_true)
        model = None if use_cqr else grid_search.best_estimator_

        if not if_regression:
            model = CalibratedClassifierCV(
                estimator=FrozenEstimator(model),
                method=self.calibration_method,
            )
            model.fit(X_calib, y_calib)

        elif self.cqr_method:
            model = ConformalizedQuantileRegressor(
                estimator=self.cqr_fitted_estimators(
                    grid_search.best_params_,
                    selected_feature_names,
                    X_train_true,
                    y_train_true,
                ),
                confidence_level=self.quantiles[-1] - self.quantiles[0],
                prefit=True,
            )
            model.conformalize(X_calib, y_calib)
        
        metrics = self.evaluate_model(
            if_regression,
            x_train=X_train,
            x_test=X_test,
            y_train=y_train,
            y_test=y_test,
            model=model,
        )
        grid_metrics = self.evaluate_gridCV(grid_search)

        best_idx = grid_search.best_index_
        cv_results = grid_search.cv_results_
        scores_summary = ", ".join(
            f"{m}: {cv_results[f'mean_test_{m}'][best_idx]:.4f}" for m in scoring
        )
        print(f"Best CV Score {condition} ({scores_summary})")
        print(f"Best Hyperparameters {condition}: {grid_search.best_params_}")
        return model, metrics, grid_metrics


    def cqr_fitted_estimators(self, best_params, selected_feature_names, x_train, y_train):
        """Fit [lower, upper, median] single-quantile pipelines with tuned hyperparameters."""
        best_xgb_params = {
            k.replace("predictor__", ""): v
            for k, v in best_params.items()
        }
        mid_idx = self.quantiles.index(0.5) if 0.5 in self.quantiles else len(self.quantiles) // 2
        fitted_estimators = []
        for i in (0, -1, mid_idx):
            q = self.quantiles[i]
            est = Pipeline([
                ("pruner", FeaturePruner(selected_feature_names)),
                ("scaler", StandardScaler()),
                ("predictor", self.build_model(
                    if_regression=True,
                    quantile_alpha=q,
                ).set_params(**best_xgb_params)),
            ])
            est.fit(x_train, y_train)
            fitted_estimators.append(est)
        return fitted_estimators

    def evaluate_model_regression_cqr(self, x_train, x_test, y_train, y_test, model):
        y_train_pred, y_train_pis = model.predict_interval(x_train)
        y_test_pred, y_test_pis = model.predict_interval(x_test)

        y_train_q = y_train_pis[:, :, 0]
        y_test_q = y_test_pis[:, :, 0]

        return y_train_q, y_test_q, y_train_pred, y_test_pred

        
    def evaluate_model_regression(self, x_train, x_test, y_train, y_test, model):
        """Evaluate median predictions plus quantile interval coverage and width."""
        if not self.cqr_method:
            mid_idx = self.quantiles.index(0.5) if 0.5 in self.quantiles else len(self.quantiles) // 2
    
            y_train_q = model.predict(x_train)
            y_test_q = model.predict(x_test)
    
            y_train_pred = y_train_q[:, mid_idx]
            y_test_pred = y_test_q[:, mid_idx]
        else:
            y_train_q, y_test_q, y_train_pred, y_test_pred = self.evaluate_model_regression_cqr(x_train, x_test,
                                                                                               y_train, y_test, model)

        train_cov = float(np.mean((y_train >= y_train_q[:, 0]) & (y_train <= y_train_q[:, -1])))
        test_cov = float(np.mean((y_test >= y_test_q[:, 0]) & (y_test <= y_test_q[:, -1])))
        train_width = float(np.mean(y_train_q[:, -1] - y_train_q[:, 0]))
        test_width = float(np.mean(y_test_q[:, -1] - y_test_q[:, 0]))

        metrics = pd.DataFrame(
            {
                "train": {
                    "r2": r2_score(y_train, y_train_pred),
                    "rmse": float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
                    "mae": mean_absolute_error(y_train, y_train_pred),
                    "coverage": train_cov,
                    "mean_interval_width": train_width,
                },
                "test": {
                    "r2": r2_score(y_test, y_test_pred),
                    "rmse": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
                    "mae": mean_absolute_error(y_test, y_test_pred),
                    "coverage": test_cov,
                    "mean_interval_width": test_width,
                },
            }
        )

        print("\n--- Quantile Regression Model Evaluation Summary ---")
        print(
            f"Train Set -> R²: {metrics.loc['r2', 'train']:.4f} | RMSE: {metrics.loc['rmse', 'train']:.4f} "
            f"| MAE: {metrics.loc['mae', 'train']:.4f} | Coverage: {train_cov:.2%} | Width: {train_width:.4f}"
        )
        print(
            f"Test Set  -> R²: {metrics.loc['r2', 'test']:.4f} | RMSE: {metrics.loc['rmse', 'test']:.4f} "
            f"| MAE: {metrics.loc['mae', 'test']:.4f} | Coverage: {test_cov:.2%} | Width: {test_width:.4f}"
        )
        return metrics

    def evaluate_model_classification(self, x_train, x_test, y_train, y_test, model, average="weighted"):
        """Evaluate classification metrics plus calibrated probability quality (Brier, log loss)."""
        metrics = super().evaluate_model_classification(
            x_train, x_test, y_train, y_test, model, average=average
        )
        train_prob = model.predict_proba(x_train)[:, 1]
        test_prob = model.predict_proba(x_test)[:, 1]

        extra = pd.DataFrame(
            {
                "train": {
                    "brier_score": brier_score_loss(y_train, train_prob),
                    "log_loss": log_loss(y_train, train_prob),
                },
                "test": {
                    "brier_score": brier_score_loss(y_test, test_prob),
                    "log_loss": log_loss(y_test, test_prob),
                },
            }
        )
        metrics = pd.concat([metrics, extra])
        print(
            f"Calibration -> Train Brier: {extra.loc['brier_score', 'train']:.4f} | "
            f"Test Brier: {extra.loc['brier_score', 'test']:.4f}"
        )
        return metrics


if __name__ == "__main__":
    parser = get_parser()

    parser.add_argument(
        "--quantiles",
        nargs=3,
        type=float,
        default=(0.05, 0.5, 0.95),
        help="Desired quantiles (lower, median, upper) for prediction intervals",
    )

    parser.add_argument(
        "--no-cqr",
        action="store_false",
        help="Disable CQR during training",
    )
    
    args = parser.parse_args()
    trainer = ModelTraining(
        save_model_path=args.save_model_path,
        data_path=args.data_path,
        random_state=args.random_state,
        step_rfe=args.step,
        quantiles=args.quantiles,
        cqr_method=args.no_cqr
    )

    print("Performing training procedure on quantile band gap regression model")
    selected_features = trainer.feature_ranking(if_regression=True)
    trainer.run_training_pipeline(selected_features, if_regression=True)

    print("Performing training procedure on calibrated band gap classification model")
    selected_features_c = trainer.feature_ranking(if_regression=False)
    trainer.run_training_pipeline(selected_features_c, if_regression=False)