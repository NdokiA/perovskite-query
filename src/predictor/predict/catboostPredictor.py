from src.predictor.predict.xgbPredictor import ModelTraining as template, parse_args
from catboost import CatBoostRegressor, CatBoostClassifier

class ModelTraining(template):

    def build_model(self, if_regression: bool = True):
        """
        Select the appropriate model based on the flag
        """
        predictor = (
            CatBoostRegressor(
                random_state=self.random_state,
                verbose=False,
            )
            if if_regression
            else CatBoostClassifier(
                random_state=self.random_state,
                verbose=False,
            )
        )
        
        return predictor

    def tune_model(self, selected_feature_names, param_grid = None, cv=5, if_regression=True):
        if param_grid is None:
            param_grid = {
                "predictor__iterations": [200, 500, 800],
                "predictor__depth": [4, 6, 8],
                "predictor__learning_rate": [0.03, 0.05, 0.1],
                "predictor__l2_leaf_reg": [3, 10],
            }
        return super().tune_model(selected_feature_names, param_grid=param_grid, cv=cv, if_regression = if_regression)

if __name__ == "__main__":
    args = parse_args()

    trainer = ModelTraining(
        save_model_path=args.save_model_path,
        data_path=args.data_path,
        random_state=args.random_state,
        step_rfe=args.step,
    )
    #predictive
    print("Performing training procedure on band gap regression model")
    selected_features = trainer.feature_ranking(if_regression=True)
    trainer.run_training_pipeline(selected_features, if_regression=True)

    #classifier
    print("Performing training procedure on band gap classification model")
    selected_features_c = trainer.feature_ranking(if_regression=False)
    trainer.run_training_pipeline(selected_features_c, if_regression=False)