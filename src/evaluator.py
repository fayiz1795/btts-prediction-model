"""
BTTS Prediction Model - Evaluator

Computes metrics for model evaluation including:
- Standard ML metrics (accuracy, precision, recall, F1, ROC-AUC)
- Betting-specific metrics (expected value, ROI, Kelly sizing)
- Calibration analysis
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, brier_score_loss,
    confusion_matrix, classification_report
)
from sklearn.calibration import calibration_curve

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import BETTING_CONFIG


class BTTSEvaluator:
    """
    Evaluates BTTS prediction models with ML and betting metrics.
    """
    
    def __init__(self, config=None):
        """
        Initialize evaluator.
        
        Args:
            config: Betting configuration
        """
        self.config = config or BETTING_CONFIG
    
    def evaluate_classification(self, y_true: np.ndarray, y_pred: np.ndarray,
                                 y_proba: np.ndarray) -> Dict:
        """
        Compute standard classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities for class 1
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_proba),
            "log_loss": log_loss(y_true, y_proba),
            "brier_score": brier_score_loss(y_true, y_proba),
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics["true_negatives"] = cm[0, 0]
        metrics["false_positives"] = cm[0, 1]
        metrics["false_negatives"] = cm[1, 0]
        metrics["true_positives"] = cm[1, 1]
        
        return metrics
    
    def calculate_expected_value(self, model_prob: float, odds: float) -> float:
        """
        Calculate expected value of a bet.
        
        EV = (prob * (odds - 1)) - (1 - prob)
        
        Positive EV = value bet
        
        Args:
            model_prob: Model's probability of outcome
            odds: Decimal odds
            
        Returns:
            Expected value per unit stake
        """
        return (model_prob * (odds - 1)) - (1 - model_prob)
    
    def calculate_edge(self, model_prob: float, odds: float) -> float:
        """
        Calculate edge (advantage) over bookmaker.
        
        Edge = Model Probability - Implied Probability
        
        Args:
            model_prob: Model's probability
            odds: Decimal odds
            
        Returns:
            Edge percentage
        """
        implied_prob = 1 / odds
        return model_prob - implied_prob
    
    def kelly_stake(self, model_prob: float, odds: float, 
                    fraction: float = None) -> float:
        """
        Calculate Kelly Criterion stake size.
        
        Kelly % = (bp - q) / b
        where:
            b = odds - 1 (potential profit per unit)
            p = probability of winning
            q = probability of losing
        
        Args:
            model_prob: Model's probability
            odds: Decimal odds
            fraction: Kelly fraction (0.25 = quarter Kelly)
            
        Returns:
            Stake as fraction of bankroll (0 if negative edge)
        """
        fraction = fraction or self.config.kelly_fraction
        
        b = odds - 1
        p = model_prob
        q = 1 - model_prob
        
        kelly = (b * p - q) / b
        
        # Apply fraction and cap
        if kelly <= 0:
            return 0
        
        stake = kelly * fraction
        return min(stake, self.config.max_stake_pct)
    
    def evaluate_betting(self, df: pd.DataFrame, 
                         prob_col: str = "pred_prob",
                         odds_col: str = "odds_btts_yes",
                         target_col: str = "btts") -> Dict:
        """
        Evaluate betting performance.
        
        Args:
            df: DataFrame with predictions, odds, and outcomes
            prob_col: Column name for predicted probabilities
            odds_col: Column name for odds
            target_col: Column name for actual outcome
            
        Returns:
            Dictionary of betting metrics
        """
        if odds_col not in df.columns:
            logger.warning(f"Odds column '{odds_col}' not found. Skipping betting evaluation.")
            return {}
        
        df = df.dropna(subset=[prob_col, odds_col, target_col]).copy()
        
        if len(df) == 0:
            return {}
        
        # Calculate metrics for each bet
        df["edge"] = df.apply(
            lambda x: self.calculate_edge(x[prob_col], x[odds_col]), axis=1
        )
        df["ev"] = df.apply(
            lambda x: self.calculate_expected_value(x[prob_col], x[odds_col]), axis=1
        )
        df["kelly_stake"] = df.apply(
            lambda x: self.kelly_stake(x[prob_col], x[odds_col]), axis=1
        )
        
        # Identify value bets
        df["is_value_bet"] = df["edge"] >= self.config.min_edge_threshold
        df["bet_placed"] = df["is_value_bet"] & \
                          (df[odds_col] >= self.config.min_odds) & \
                          (df[odds_col] <= self.config.max_odds)
        
        # Calculate returns
        bets = df[df["bet_placed"]].copy()
        
        if len(bets) == 0:
            return {
                "total_bets": 0,
                "win_rate": 0,
                "total_profit": 0,
                "roi": 0,
                "avg_edge": 0,
            }
        
        # Flat staking returns
        bets["flat_stake"] = self.config.flat_stake_amount
        bets["flat_profit"] = bets.apply(
            lambda x: x["flat_stake"] * (x[odds_col] - 1) if x[target_col] == 1 
            else -x["flat_stake"], axis=1
        )
        
        # Kelly staking returns (using initial bankroll)
        bankroll = self.config.initial_bankroll
        kelly_profits = []
        for _, row in bets.iterrows():
            stake = row["kelly_stake"] * bankroll
            profit = stake * (row[odds_col] - 1) if row[target_col] == 1 else -stake
            kelly_profits.append(profit)
            bankroll += profit
        bets["kelly_profit"] = kelly_profits
        
        metrics = {
            "total_matches": len(df),
            "total_bets": len(bets),
            "bet_rate": len(bets) / len(df),
            "wins": int(bets[target_col].sum()),
            "losses": int(len(bets) - bets[target_col].sum()),
            "win_rate": bets[target_col].mean(),
            
            # Flat staking
            "flat_total_profit": bets["flat_profit"].sum(),
            "flat_roi": bets["flat_profit"].sum() / (len(bets) * self.config.flat_stake_amount) * 100,
            
            # Kelly staking
            "kelly_total_profit": bets["kelly_profit"].sum(),
            "kelly_final_bankroll": bankroll,
            "kelly_roi": (bankroll - self.config.initial_bankroll) / self.config.initial_bankroll * 100,
            
            # Edge analysis
            "avg_edge": bets["edge"].mean(),
            "avg_odds": bets[odds_col].mean(),
            "avg_ev": bets["ev"].mean(),
        }
        
        return metrics
    
    def calibration_analysis(self, y_true: np.ndarray, y_proba: np.ndarray,
                             n_bins: int = 10) -> Dict:
        """
        Analyze probability calibration.
        
        Well-calibrated means: when model says 70% confident, it's right ~70% of the time.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            n_bins: Number of bins for calibration curve
            
        Returns:
            Calibration analysis results
        """
        # Calculate calibration curve
        prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins)
        
        # Calculate calibration error
        calibration_error = np.mean(np.abs(prob_true - prob_pred))
        
        return {
            "prob_true": prob_true.tolist(),
            "prob_pred": prob_pred.tolist(),
            "calibration_error": calibration_error,
            "n_bins": n_bins,
        }
    
    def full_evaluation(self, y_true: np.ndarray, y_pred: np.ndarray,
                        y_proba: np.ndarray, df: pd.DataFrame = None) -> Dict:
        """
        Run full evaluation suite.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities
            df: Full DataFrame with odds (optional for betting eval)
            
        Returns:
            Complete evaluation results
        """
        results = {}
        
        # Classification metrics
        results["classification"] = self.evaluate_classification(y_true, y_pred, y_proba)
        
        # Calibration
        results["calibration"] = self.calibration_analysis(y_true, y_proba)
        
        # Betting metrics (if odds available)
        if df is not None and "odds_btts_yes" in df.columns:
            df_eval = df.copy()
            df_eval["pred_prob"] = y_proba
            results["betting"] = self.evaluate_betting(df_eval)
        
        return results
    
    def print_report(self, results: Dict):
        """Print formatted evaluation report."""
        print("\n" + "=" * 60)
        print("BTTS MODEL EVALUATION REPORT")
        print("=" * 60)
        
        if "classification" in results:
            print("\n📊 CLASSIFICATION METRICS")
            print("-" * 40)
            cl = results["classification"]
            print(f"Accuracy:     {cl['accuracy']:.4f}")
            print(f"Precision:    {cl['precision']:.4f}")
            print(f"Recall:       {cl['recall']:.4f}")
            print(f"F1 Score:     {cl['f1']:.4f}")
            print(f"ROC-AUC:      {cl['roc_auc']:.4f}")
            print(f"Log Loss:     {cl['log_loss']:.4f}")
            print(f"Brier Score:  {cl['brier_score']:.4f}")
            
            print(f"\nConfusion Matrix:")
            print(f"  TN: {cl['true_negatives']:4d}  FP: {cl['false_positives']:4d}")
            print(f"  FN: {cl['false_negatives']:4d}  TP: {cl['true_positives']:4d}")
        
        if "calibration" in results:
            print(f"\n📈 CALIBRATION")
            print("-" * 40)
            print(f"Calibration Error: {results['calibration']['calibration_error']:.4f}")
        
        if "betting" in results and results["betting"]:
            print("\n💰 BETTING PERFORMANCE")
            print("-" * 40)
            bt = results["betting"]
            print(f"Total Matches:     {bt['total_matches']}")
            print(f"Bets Placed:       {bt['total_bets']} ({bt['bet_rate']*100:.1f}%)")
            print(f"Win Rate:          {bt['win_rate']*100:.1f}%")
            print(f"Average Edge:      {bt['avg_edge']*100:.2f}%")
            print(f"Average Odds:      {bt['avg_odds']:.2f}")
            print(f"\n💵 Flat Staking (${BETTING_CONFIG.flat_stake_amount}/bet):")
            print(f"   Total Profit:   ${bt['flat_total_profit']:.2f}")
            print(f"   ROI:            {bt['flat_roi']:.2f}%")
            print(f"\n📈 Kelly Staking:")
            print(f"   Starting:       ${BETTING_CONFIG.initial_bankroll:.2f}")
            print(f"   Final:          ${bt['kelly_final_bankroll']:.2f}")
            print(f"   Total Profit:   ${bt['kelly_total_profit']:.2f}")
            print(f"   ROI:            {bt['kelly_roi']:.2f}%")
        
        print("\n" + "=" * 60)


# Convenience function
def evaluate_predictions(y_true, y_pred, y_proba, df=None, verbose=True) -> Dict:
    """
    Quick evaluation of predictions.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities
        df: DataFrame with odds (optional)
        verbose: Print report
        
    Returns:
        Evaluation results
    """
    evaluator = BTTSEvaluator()
    results = evaluator.full_evaluation(y_true, y_pred, y_proba, df)
    
    if verbose:
        evaluator.print_report(results)
    
    return results
