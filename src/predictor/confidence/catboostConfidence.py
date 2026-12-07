from src.predictor.confidence.xgbConfidence import ModelTraining as template
from src.predictor.predict.xgbPredictor import get_parser
from catboost import CatBoostRegressor, CatBoostClassifier

class ModelTraining(template):

    def build_model(self, if_regression: bool = True, quantile_alpha=None, **kwargs):
        """Select quantile regressor or binary:logistic classifier."""
        if if_regression:
            alpha = self.quantiles if quantile_alpha is None else quantile_alpha
            if isinstance(alpha, float):
                alpha_str = f"{alpha}"
                loss_function = f"Quantile:alpha={alpha_str}"
            else:
                alpha_str = ",".join(str(q) for q in alpha)
                loss_function=f"MultiQuantile:alpha={alpha_str}"
            return CatBoostRegressor(
                loss_function=loss_function,
                random_state=self.random_state,
                verbose=False,
                **kwargs
            )
        return CatBoostClassifier(
            loss_function="Logloss",
            random_state=self.random_state,
            verbose=False,
        )

    def tune_model(self, selected_feature_names, param_grid = None, cv=5, if_regression=True):
        if param_grid is None:
            param_grid = {
                "predictor__iterations": [200, 500, 800],
                "predictor__depth": [4, 6, 8],
                "predictor__learning_rate": [0.03, 0.05, 0.1],
                "predictor__l2_leaf_reg": [3, 10],
            }
        return super().tune_model(selected_feature_names, param_grid=param_grid, cv=cv, if_regression = True)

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