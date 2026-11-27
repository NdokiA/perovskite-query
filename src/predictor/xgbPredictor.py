import argparse, os, joblib 
import numpy as np 
import pandas as pd 
from pathlib import Path
from sklearn.feature_selection import RFECV 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import StandardScaler 
import xgboost as xgb


class FeaturePruner(BaseEstimator, TransformerMixin):
    def __init__(self, selected_features):
        self.selected_features = selected_features
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.selected_features]
        return X[:, self.selected_features]

class ModelTraining:
    def __init__(self, data_path, save_model_path, random_state=0, step_rfe=0.05):
        self.raw_data = pd.read_csv(data_path)
        self.random_state = random_state 
        self.save_model_path = Path(save_model_path)
        self.step_rfe = step_rfe

        self.save_model_path.mkdir(parents=True, exist_ok=True)

        self.X_train, self.X_test, self.y_train, self.y_test = self.split_data()
        
    def processing_data(self):
        df = self.raw_data.copy()
        dropped_cols = ["material_id", "formula_pretty", "is_gap_direct"]
        df.drop(columns=dropped_cols, errors="ignore", inplace=True)

        y_bandgap = df.pop("band_gap")
        y_category = y_bandgap > 0
        X = df
        return X, (y_bandgap, y_category)

    def split_data(self):
        X, (y_bandgap, y_category) = self.processing_data()
        
        (X_train, 
         X_test, 
         y_bandgap_train, 
         y_bandgap_test, 
         y_category_train, 
         y_category_test
        ) = train_test_split(X, y_bandgap, y_category, test_size=0.2, random_state=self.random_state)
        
        y_train = (y_bandgap_train, y_category_train)
        y_test = (y_bandgap_test, y_category_test)
        
        return X_train, X_test, y_train, y_test

    def build_model(self, if_regression: bool = True):
        """
        Select the appropriate model based on the flag
        """
        predictor = (
            xgb.XGBRegressor(
                random_state=self.random_state
            )
            if if_regression
            else xgb.XGBClassifier(
                random_state=self.random_state
            )
        )
        
        return predictor

    def get_feature_report(self, pipeline, feature_names):
        selector = pipeline.named_steps["selector"]
        report_df = pd.DataFrame(
            {
                "feature": feature_names,
                "selected": selector.support_,
                "rank": selector.ranking_,
            }
        )

        importances = selector.estimator_.feature_importances_
        report_df.loc[report_df["selected"], "importance"] = importances

        report_df = report_df.sort_values(
            by=["rank", "importance"], ascending=[True, False]
        ).reset_index(drop=True)

        return report_df

    def which_data(self, if_regression=True):
        if not if_regression:
            #classify if metal or not
            return self.X_train, self.X_test, self.y_train[1], self.y_test[1]
        #predicting non-metal bandgap
        train_mask = self.y_train[1].loc[self.X_train.index]
        test_mask = self.y_test[1].loc[self.X_test.index]

        X_train = self.X_train[train_mask]
        y_train = self.y_train[0][train_mask]
        
        X_test = self.X_test[test_mask]
        y_test = self.y_test[0][test_mask]
        return X_train, X_test, y_train, y_test
        
    def feature_ranking(self, cv=5, if_regression: bool = True):
        condition = "regression" if if_regression else "classification"
        X_train, _, y_train, _ = self.which_data(if_regression)
        
        predictor = self.build_model(if_regression)
        
        save_path = self.save_model_path / f"feature_ranking_{condition}.csv"
        step = self.step_rfe
        selector = RFECV(
            estimator=predictor,
            step=step,
            cv=cv,
            n_jobs=-1
        )
        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("selector", selector)
            ]
        )
        pipeline.fit(X_train, y_train)
        fitted_selector = pipeline.named_steps["selector"]

        optimal_num_features = fitted_selector.n_features_
        selected_feature_names = X_train.columns[
            fitted_selector.support_].tolist()

        report_df = self.get_feature_report(
                pipeline, X_train.columns.tolist()
            )
        report_df.to_csv(save_path, index=False)

        return selected_feature_names

    def tune_model(self, selected_feature_names, param_grid=None, cv=5, if_regression = True):
        """
        Tune model w/ GridSearch Procedure
        inputs:
        selected_feature_names: list obtained from self.feature_ranking routine
        param_grid: dict = hyperparameter grid range required for parameter tuning, default to None
                        if None, param_grid range is determined automatically 
        cv: int = number of cross validation fold, default to five
        if_regression: bool = True if you want to obtain regression model, False for classification model

        outputs:
        model: XGB model following the hyperparameter tuning
        metrics: dict = evaluation metrics consisting of training and testing data 
        """
        condition = "regression" if if_regression else "classification"
        X_train, X_test, y_train, y_test = self.which_data(if_regression)
        predictor = self.build_model(if_regression)
        scoring = ["r2", "neg_mean_absolute_error"] if if_regression else ["accuracy", "f1_macro"]
        

        pipeline = Pipeline(
            steps = [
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

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=-1,
            refit=scoring[0],
        )
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
        metrics = self.evaluate_model(if_regression,
                                      x_train=X_train, x_test=X_test,
                                      y_train=y_train, y_test=y_test, 
                                      model=model)
        grid_metrics = self.evaluate_gridCV(grid_search)

        best_idx = grid_search.best_index_
        cv_results = grid_search.cv_results_
        scores_summary = ", ".join(
            f"{m}: {cv_results[f'mean_test_{m}'][best_idx]:.4f}" for m in scoring
        )
        print(f"Best CV Score {condition} ({scores_summary})")
        print(f"Best Hyperparameters {condition}: {grid_search.best_params_}")

        return model, metrics, grid_metrics

    def evaluate_gridCV(self, grid):
        df = pd.DataFrame(grid.cv_results_)
        split_cols = [c for c in df.columns if c.startswith("split") and "_test_" in c]
        return df.loc[[grid.best_index_], split_cols]


    def evaluate_model(self, if_regression = True, *args, **kwargs):
        return self.evaluate_model_regression(*args, **kwargs) if if_regression else self.evaluate_model_classification(*args, **kwargs)
        
    def evaluate_model_regression(self, x_train, x_test, y_train, y_test, model):
        #Train metrics
        y_train_pred = model.predict(x_train)
        train_r2 = r2_score(y_train, y_train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        train_mae = mean_absolute_error(y_train, y_train_pred)

        #Test metrics
        y_test_pred = model.predict(x_test)
        test_r2 = r2_score(y_test, y_test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_mae = mean_absolute_error(y_test, y_test_pred)

        metrics = pd.DataFrame({
            "train": {"r2": train_r2, "rmse": train_rmse, "mae": train_mae},
            "test": {"r2": test_r2, "rmse": test_rmse, "mae": test_mae},
        })

        print("\n--- Predictive Model Evaluation Summary ---")
        print(
            f"Train Set -> R²: {train_r2:.4f} | RMSE: {train_rmse:.4f} | MAE: {train_mae:.4f}"
        )
        print(
            f"Test Set  -> R²: {test_r2:.4f} | RMSE: {test_rmse:.4f} | MAE: {test_mae:.4f}"
        )


        return metrics

    def evaluate_model_classification(self, x_train, x_test, y_train, y_test, model, average='weighted'):
        # Train metrics
        y_train_pred = model.predict(x_train)
        train_acc = accuracy_score(y_train, y_train_pred)
        train_precision = precision_score(y_train, y_train_pred, average=average, zero_division=0)
        train_recall = recall_score(y_train, y_train_pred, average=average, zero_division=0)
        train_f1 = f1_score(y_train, y_train_pred, average=average, zero_division=0)
    
        # Test metrics
        y_test_pred = model.predict(x_test)
        test_acc = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred, average=average, zero_division=0)
        test_recall = recall_score(y_test, y_test_pred, average=average, zero_division=0)
        test_f1 = f1_score(y_test, y_test_pred, average=average, zero_division=0)
    
        metrics = pd.DataFrame({
            "train": {
                "accuracy": train_acc, 
                "precision": train_precision, 
                "recall": train_recall, 
                "f1": train_f1
            },
            "test": {
                "accuracy": test_acc, 
                "precision": test_precision, 
                "recall": test_recall, 
                "f1": test_f1
            },
        })
    
        print("\n--- Classification Model Evaluation Summary ---")
        print(
            f"Train Set -> Accuracy: {train_acc:.4f} | Precision: {train_precision:.4f} | Recall: {train_recall:.4f} | F1: {train_f1:.4f}"
        )
        print(
            f"Test Set  -> Accuracy: {test_acc:.4f} | Precision: {test_precision:.4f} | Recall: {test_recall:.4f} | F1: {test_f1:.4f}"
        )
        
        return metrics

    def save_model(self, model, if_regression=True):
        condition = "regression" if if_regression else "classification"
        filepath = self.save_model_path / f"model_{condition}.pkl"
        joblib.dump(model, filepath)
        print(f"Model successfully exported to: {filepath}")

    def run_training_pipeline(self, selected_features, if_regression=True,
                             param_grid=None, cv=5):
        model, metrics, metrics_cv = self.tune_model(selected_features,
                                        param_grid=param_grid,
                                        cv=cv,
                                        if_regression=if_regression)
        self.save_model(model, if_regression)

        condition = "regression" if if_regression else "classification"
        metrics_path = self.save_model_path / f"metrics_{condition}.csv"
        metrics_cv_path = self.save_model_path / f"metrics_cv_{condition}.csv"
        metrics.to_csv(metrics_path, index_label="metric")
        metrics_cv.to_csv(metrics_cv_path, index_label="metric")

def get_parser(include_step: bool = True):
    parser = argparse.ArgumentParser(
        description="Perform XGBoost model training and fine-tuning"
    )

    parser.add_argument(
        "data_path",
        type=str,
        help="Path to the raw CSV dataset.",
    )
    
    parser.add_argument(
        "save_model_path",
        type=str,
        help="Directory where the trained model pkl will be saved.",
    )

    if include_step:
        parser.add_argument(
            "--step",
            type=float,
            default=0.05,
            help="Feature elimination step size for RFECV.",
        )
    parser.add_argument(
        "--random-state",
        type=int,
        default=0,
        help="Random seed for reproducibility.",
    )
    return parser

def parse_args():
    return get_parser().parse_args()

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
    