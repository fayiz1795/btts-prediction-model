"""
BTTS Prediction Model - Model Trainer

Trains and evaluates machine learning models for BTTS prediction.
Implements walk-forward cross-validation to prevent lookahead bias.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import logging
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import MODEL_CONFIG, MODELS_DIR, FEATURES_DIR


class BTTSModelTrainer:
    """
    Trains machine learning models for BTTS prediction.
    
    Supports:
    - Logistic Regression (baseline)
    - Random Forest
    - XGBoost (primary)
    
    Uses time-based splits to prevent data leakage.
    """
    
    # Features to exclude from training
    EXCLUDE_COLUMNS = [
        "match_id", "date", "home_team", "away_team", "league", "season",
        "matchday", "home_goals", "away_goals", "total_goals", "btts",
        "result", "home_points", "away_points", "home_clean_sheet", 
        "away_clean_sheet", "home_scored", "away_scored", "over_25",
        "late_season", "home_limited_history", "away_limited_history",
        # Odds columns (not for training, for evaluation)
        "odds_btts_yes", "odds_btts_no", "odds_over_25", "odds_under_25",
    ]
    
    def __init__(self, config=None):
        """
        Initialize trainer.
        
        Args:
            config: Model configuration. Uses default if None.
        """
        self.config = config or MODEL_CONFIG
        self.model = None
        self.scaler = None
        self.feature_names = []
        
    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """
        Prepare data for training.
        
        Args:
            df: Feature-engineered DataFrame
            
        Returns:
            X (features), y (target), feature_names
        """
        # Ensure sorted by date
        df = df.sort_values("date").reset_index(drop=True)
        
        # Get feature columns
        feature_cols = [c for c in df.columns if c not in self.EXCLUDE_COLUMNS]
        
        # Remove columns with all NaN
        valid_cols = []
        for col in feature_cols:
            if not df[col].isna().all():
                valid_cols.append(col)
        
        logger.info(f"Using {len(valid_cols)} features for training")
        
        X = df[valid_cols].copy()
        y = df["btts"].copy()
        
        # Handle remaining NaN values
        X = X.fillna(X.median())
        
        # Handle infinite values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        self.feature_names = valid_cols
        
        return X, y, valid_cols
    
    def time_based_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data by time to prevent leakage.
        
        Args:
            df: Full DataFrame
            
        Returns:
            train_df, val_df, test_df
        """
        df = df.sort_values("date").reset_index(drop=True)
        
        # Get season column or derive from date
        if "season" in df.columns:
            train_mask = ~df["season"].isin(self.config.validation_seasons + self.config.test_seasons)
            val_mask = df["season"].isin(self.config.validation_seasons)
            test_mask = df["season"].isin(self.config.test_seasons)
        else:
            # Use date-based splitting as fallback
            total_len = len(df)
            train_end = int(total_len * 0.7)
            val_end = int(total_len * 0.85)
            
            train_mask = df.index < train_end
            val_mask = (df.index >= train_end) & (df.index < val_end)
            test_mask = df.index >= val_end
        
        train_df = df[train_mask].copy()
        val_df = df[val_mask].copy()
        test_df = df[test_mask].copy()
        
        logger.info(f"Data split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def create_model(self, model_type: str = None) -> Any:
        """
        Create a model instance.
        
        Args:
            model_type: Type of model ("logistic", "random_forest", "xgboost")
            
        Returns:
            Model instance
        """
        model_type = model_type or self.config.primary_model
        
        if model_type == "logistic":
            return LogisticRegression(**self.config.logistic_params)
        elif model_type == "random_forest":
            return RandomForestClassifier(**self.config.rf_params)
        elif model_type == "xgboost":
            return xgb.XGBClassifier(**self.config.xgb_params)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, 
              y_val: Optional[pd.Series] = None,
              model_type: str = None) -> Any:
        """
        Train a model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (for early stopping in XGBoost)
            y_val: Validation target
            model_type: Model type to train
            
        Returns:
            Trained model
        """
        model_type = model_type or self.config.primary_model
        
        # Create scaler
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
        
        # Create and train model
        self.model = self.create_model(model_type)
        
        if model_type == "xgboost" and X_val is not None:
            # Use early stopping for XGBoost
            self.model.set_params(early_stopping_rounds=20)
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_val_scaled, y_val)],
                verbose=False
            )
            try:
                logger.info(f"XGBoost best iteration: {self.model.best_iteration}")
            except AttributeError:
                logger.info("XGBoost training complete (no early stopping)")
        else:
            self.model.fit(X_train_scaled, y_train)
        
        logger.info(f"Trained {model_type} model")
        
        return self.model
    
    def walk_forward_cv(self, df: pd.DataFrame, n_splits: int = None) -> Dict:
        """
        Walk-forward cross-validation for time-series data.
        
        This mimics real-world usage where we train on past data
        and predict future matches.
        
        Args:
            df: Full DataFrame with features
            n_splits: Number of CV splits
            
        Returns:
            Dictionary with CV results
        """
        n_splits = n_splits or self.config.cv_folds
        
        X, y, _ = self.prepare_data(df)
        
        # Time-series split
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        results = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "roc_auc": [],
            "log_loss": [],
        }
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train model
            self.train(X_train, y_train, X_val, y_val)
            
            # Evaluate
            X_val_scaled = self.scaler.transform(X_val)
            y_pred = self.model.predict(X_val_scaled)
            y_proba = self.model.predict_proba(X_val_scaled)[:, 1]
            
            results["accuracy"].append(accuracy_score(y_val, y_pred))
            results["precision"].append(precision_score(y_val, y_pred, zero_division=0))
            results["recall"].append(recall_score(y_val, y_pred, zero_division=0))
            results["f1"].append(f1_score(y_val, y_pred, zero_division=0))
            results["roc_auc"].append(roc_auc_score(y_val, y_proba))
            results["log_loss"].append(log_loss(y_val, y_proba))
            
            logger.info(f"Fold {fold+1}/{n_splits} - Accuracy: {results['accuracy'][-1]:.4f}, ROC-AUC: {results['roc_auc'][-1]:.4f}")
        
        # Calculate mean and std
        for metric in results:
            mean_val = np.mean(results[metric])
            std_val = np.std(results[metric])
            results[f"{metric}_mean"] = mean_val
            results[f"{metric}_std"] = std_val
            logger.info(f"{metric}: {mean_val:.4f} ± {std_val:.4f}")
        
        return results
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from trained model.
        
        Returns:
            DataFrame with feature names and importance scores
        """
        if self.model is None:
            raise ValueError("No model trained yet!")
        
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            importances = np.abs(self.model.coef_[0])
        else:
            return pd.DataFrame()
        
        importance_df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False)
        
        return importance_df
    
    def save_model(self, filepath: Optional[Path] = None):
        """
        Save trained model and scaler.
        
        Args:
            filepath: Path to save model
        """
        filepath = filepath or MODELS_DIR / self.config.model_filename
        
        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "config": self.config,
            "trained_at": datetime.now().isoformat(),
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Saved model to {filepath}")
    
    def load_model(self, filepath: Optional[Path] = None):
        """
        Load trained model and scaler.
        
        Args:
            filepath: Path to load model from
        """
        filepath = filepath or MODELS_DIR / self.config.model_filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model not found at {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.feature_names = model_data["feature_names"]
        
        logger.info(f"Loaded model from {filepath}")
        logger.info(f"Model trained at: {model_data.get('trained_at', 'Unknown')}")


def train_full_pipeline(data_path: Optional[Path] = None) -> BTTSModelTrainer:
    """
    Run full training pipeline.
    
    Args:
        data_path: Path to feature data
        
    Returns:
        Trained BTTSModelTrainer instance
    """
    # Load data
    if data_path:
        df = pd.read_csv(data_path)
        df["date"] = pd.to_datetime(df["date"])
    else:
        from feature_engineer import load_feature_data
        df = load_feature_data()
    
    # Initialize trainer
    trainer = BTTSModelTrainer()
    
    # Split data
    train_df, val_df, test_df = trainer.time_based_split(df)
    
    # Prepare training data
    X_train, y_train, _ = trainer.prepare_data(train_df)
    X_val, y_val, _ = trainer.prepare_data(val_df)
    
    # Ensure val uses same features
    common_features = [f for f in trainer.feature_names if f in X_val.columns]
    X_train = X_train[common_features]
    X_val = X_val[common_features]
    trainer.feature_names = common_features
    
    # Train model
    trainer.train(X_train, y_train, X_val, y_val)
    
    # Show feature importance
    importance = trainer.get_feature_importance()
    logger.info("\nTop 10 Important Features:")
    print(importance.head(10).to_string(index=False))
    
    # Save model
    trainer.save_model()
    
    return trainer


# =============================================================================
# CLI Interface
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="BTTS Model Trainer")
    parser.add_argument("--data", type=str, help="Path to feature CSV")
    parser.add_argument("--cv", action="store_true", help="Run cross-validation")
    parser.add_argument("--model", choices=["logistic", "random_forest", "xgboost"],
                       default="xgboost", help="Model type")
    
    args = parser.parse_args()
    
    if args.cv:
        # Run CV
        from feature_engineer import load_feature_data
        df = load_feature_data()
        
        trainer = BTTSModelTrainer()
        trainer.config.primary_model = args.model
        
        results = trainer.walk_forward_cv(df)
        
        print("\n=== Cross-Validation Results ===")
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            print(f"{metric}: {results[f'{metric}_mean']:.4f} ± {results[f'{metric}_std']:.4f}")
    else:
        # Full training
        data_path = Path(args.data) if args.data else None
        trainer = train_full_pipeline(data_path)
        
        print("\n=== Training Complete ===")
        print(f"Model saved to: {MODELS_DIR / MODEL_CONFIG.model_filename}")
