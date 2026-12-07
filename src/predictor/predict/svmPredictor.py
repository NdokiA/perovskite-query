from src.predictor.predict.xgbPredictor import ModelTraining as template, parse_args
from sklearn.svm import SVR, SVC
import pandas as pd 
import numpy as np

class ModelTraining(template):

    def build_model(self, if_regression: bool = True):
        """
        Select the appropriate model based on the flag
        """
        predictor = (
            SVR()
            if if_regression
            else SVC()
        )
        
        return predictor

    def feature_ranking(self, cv=5, if_regression: bool = True):
        orig_build = self.build_model
        def build_model(if_regression: bool = True):
            predictor = (
                SVR(kernel="linear")
                if if_regression
                else SVC(kernel="linear")
            )
            return predictor
        self.build_model = build_model
        try:
            return super().feature_ranking(cv=cv, if_regression=if_regression)
        finally:
            self.build_model = orig_build

    def get_feature_report(self, pipeline, feature_names):
        selector = pipeline.named_steps["selector"]
        report_df = pd.DataFrame(
            {
                "feature": feature_names,
                "selected": selector.support_,
                "rank": selector.ranking_,
            }
        )

        est = selector.estimator_
        coef = np.asarray(est.coef_)
        importances = np.abs(coef).ravel() if coef.ndim == 1 else np.mean(np.abs(coef), axis=0)
        
        report_df.loc[report_df["selected"], "importance"] = importances
        report_df = report_df.sort_values(
            by=["rank", "importance"], ascending=[True, False]
        ).reset_index(drop=True)

        return report_df
        
    def tune_model(self, selected_feature_names, param_grid = None, cv=5, if_regression=True):
        if param_grid is None:
            param_grid = {
                    "predictor__kernel": ["linear", "rbf"],
                    "predictor__C": [0.1, 1, 10, 100],
                    "predictor__gamma": ["scale", 0.1, 0.01, 0.001],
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