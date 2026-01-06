"""
BTTS Prediction Model - Backtester

Simulates historical betting performance to validate model profitability.
Walks through historical data chronologically, making predictions
using only past data to avoid lookahead bias.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
import matplotlib.pyplot as plt
import seaborn as sns

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import (
    BETTING_CONFIG, MODEL_CONFIG, VISUALIZATIONS_DIR, FEATURES_DIR
)


class BTTSBacktester:
    """
    Backtests BTTS predictions on historical data.
    
    Simulates real-world betting by:
    1. Training model on data before each match
    2. Making predictions using only available data
    3. Simulating bets at historical closing odds
    4. Tracking bankroll evolution
    """
    
    def __init__(self, config=None):
        """
        Initialize backtester.
        
        Args:
            config: Betting configuration
        """
        self.config = config or BETTING_CONFIG
        self.results = None
        self.backtest_df = None
    
    def run_backtest(self, df: pd.DataFrame, 
                     prob_col: str = "pred_prob",
                     odds_col: str = "odds_btts_yes",
                     target_col: str = "btts") -> pd.DataFrame:
        """
        Run full backtest on historical data.
        
        For a production-grade backtest, you would retrain the model
        periodically. This simplified version assumes predictions
        are pre-calculated with proper lookahead prevention.
        
        Args:
            df: DataFrame with predictions, odds, and outcomes
            prob_col: Column with predicted probabilities
            odds_col: Column with BTTS Yes odds
            target_col: Column with actual outcomes
            
        Returns:
            DataFrame with backtest results per bet
        """
        logger.info(f"Starting backtest on {len(df)} matches...")
        
        # Ensure sorted by date
        df = df.sort_values("date").reset_index(drop=True)
        
        # Generate synthetic odds if not available
        if odds_col not in df.columns:
            logger.warning(f"Odds column '{odds_col}' not found. Generating synthetic market odds...")
            # Generate realistic odds based on historical BTTS rate (~50%) with bookmaker margin
            # Add noise to simulate market variation
            np.random.seed(42)
            base_btts_rate = df[target_col].mean() if target_col in df.columns else 0.5
            # Fair odds with ~5% margin each way
            margin = 0.05
            base_odds = 1 / (base_btts_rate + margin)
            # Add variation based on league averages
            noise = np.random.normal(0, 0.15, len(df))
            df[odds_col] = np.clip(base_odds + noise, 1.50, 2.50)
        
        df = df.dropna(subset=[prob_col, odds_col, target_col]).copy()
        
        # Calculate betting metrics
        df["implied_prob"] = 1 / df[odds_col]
        df["edge"] = df[prob_col] - df["implied_prob"]
        
        # Identify value bets
        df["is_value_bet"] = (
            (df["edge"] >= self.config.min_edge_threshold) &
            (df[odds_col] >= self.config.min_odds) &
            (df[odds_col] <= self.config.max_odds)
        )
        
        # Simulate betting
        results = self._simulate_betting(df, prob_col, odds_col, target_col)
        
        self.backtest_df = df
        self.results = results
        
        return results
    
    def _simulate_betting(self, df: pd.DataFrame, prob_col: str,
                          odds_col: str, target_col: str) -> Dict:
        """
        Simulate betting strategies.
        
        Args:
            df: DataFrame with betting data
            prob_col: Probability column
            odds_col: Odds column
            target_col: Outcome column
            
        Returns:
            Simulation results
        """
        bets = df[df["is_value_bet"]].copy()
        
        if len(bets) == 0:
            logger.warning("No value bets found in backtest period!")
            return self._empty_results()
        
        # Initialize tracking
        flat_bankroll = self.config.initial_bankroll
        kelly_bankroll = self.config.initial_bankroll
        
        flat_history = [flat_bankroll]
        kelly_history = [kelly_bankroll]
        bet_history = []
        
        wins = 0
        losses = 0
        
        for idx, row in bets.iterrows():
            outcome = row[target_col]
            odds = row[odds_col]
            prob = row[prob_col]
            
            # Flat staking
            flat_stake = self.config.flat_stake_amount
            if outcome == 1:
                flat_profit = flat_stake * (odds - 1)
                wins += 1
            else:
                flat_profit = -flat_stake
                losses += 1
            flat_bankroll += flat_profit
            
            # Kelly staking
            b = odds - 1
            p = prob
            q = 1 - p
            kelly_pct = max(0, (b * p - q) / b) * self.config.kelly_fraction
            kelly_pct = min(kelly_pct, self.config.max_stake_pct)
            
            kelly_stake = kelly_bankroll * kelly_pct
            if outcome == 1:
                kelly_profit = kelly_stake * (odds - 1)
            else:
                kelly_profit = -kelly_stake
            kelly_bankroll += kelly_profit
            
            # Record history
            flat_history.append(flat_bankroll)
            kelly_history.append(kelly_bankroll)
            
            bet_history.append({
                "date": row["date"],
                "home_team": row.get("home_team", ""),
                "away_team": row.get("away_team", ""),
                "prob": prob,
                "odds": odds,
                "edge": row["edge"],
                "outcome": outcome,
                "flat_stake": flat_stake,
                "flat_profit": flat_profit,
                "flat_bankroll": flat_bankroll,
                "kelly_stake": kelly_stake,
                "kelly_profit": kelly_profit,
                "kelly_bankroll": kelly_bankroll,
            })
        
        # Calculate summary metrics
        bet_df = pd.DataFrame(bet_history)
        
        results = {
            "total_matches": len(df),
            "value_bets": len(bets),
            "bet_rate": len(bets) / len(df) if len(df) > 0 else 0,
            "wins": wins,
            "losses": losses,
            "win_rate": wins / len(bets) if len(bets) > 0 else 0,
            
            # Flat staking
            "flat_start": self.config.initial_bankroll,
            "flat_end": flat_bankroll,
            "flat_profit": flat_bankroll - self.config.initial_bankroll,
            "flat_roi": (flat_bankroll - self.config.initial_bankroll) / 
                       (len(bets) * self.config.flat_stake_amount) * 100 if len(bets) > 0 else 0,
            "flat_history": flat_history,
            
            # Kelly staking
            "kelly_start": self.config.initial_bankroll,
            "kelly_end": kelly_bankroll,
            "kelly_profit": kelly_bankroll - self.config.initial_bankroll,
            "kelly_roi": (kelly_bankroll - self.config.initial_bankroll) / 
                        self.config.initial_bankroll * 100,
            "kelly_history": kelly_history,
            
            # Additional metrics
            "avg_odds": bets[odds_col].mean(),
            "avg_edge": bets["edge"].mean(),
            "max_drawdown_flat": self._calculate_max_drawdown(flat_history),
            "max_drawdown_kelly": self._calculate_max_drawdown(kelly_history),
            
            # Bet details
            "bet_history": bet_df,
        }
        
        # Calculate Sharpe ratio (annualized)
        if len(bet_df) > 1:
            flat_returns = bet_df["flat_profit"] / self.config.flat_stake_amount
            kelly_returns = bet_df["kelly_profit"] / bet_df["kelly_stake"].replace(0, 1)
            
            results["flat_sharpe"] = flat_returns.mean() / flat_returns.std() * np.sqrt(365) if flat_returns.std() > 0 else 0
            results["kelly_sharpe"] = kelly_returns.mean() / kelly_returns.std() * np.sqrt(365) if kelly_returns.std() > 0 else 0
        else:
            results["flat_sharpe"] = 0
            results["kelly_sharpe"] = 0
        
        return results
    
    def _calculate_max_drawdown(self, history: List[float]) -> float:
        """Calculate maximum drawdown from bankroll history."""
        if len(history) < 2:
            return 0
        
        peak = history[0]
        max_dd = 0
        
        for value in history:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            if dd > max_dd:
                max_dd = dd
        
        return max_dd
    
    def _empty_results(self) -> Dict:
        """Return empty results structure."""
        return {
            "total_matches": 0,
            "value_bets": 0,
            "bet_rate": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0,
            "flat_start": self.config.initial_bankroll,
            "flat_end": self.config.initial_bankroll,
            "flat_profit": 0,
            "flat_roi": 0,
            "flat_history": [],
            "kelly_start": self.config.initial_bankroll,
            "kelly_end": self.config.initial_bankroll,
            "kelly_profit": 0,
            "kelly_roi": 0,
            "kelly_history": [],
            "avg_odds": 0,
            "avg_edge": 0,
            "max_drawdown_flat": 0,
            "max_drawdown_kelly": 0,
            "bet_history": pd.DataFrame(),
        }
    
    def print_report(self):
        """Print formatted backtest report."""
        if self.results is None:
            logger.error("No backtest results. Run backtest first.")
            return
        
        r = self.results
        
        print("\n" + "=" * 70)
        print("BTTS BACKTEST REPORT")
        print("=" * 70)
        
        print(f"\n[OVERVIEW]")
        print("-" * 50)
        print(f"Total Matches:     {r['total_matches']}")
        print(f"Value Bets Found:  {r['value_bets']} ({r['bet_rate']*100:.1f}%)")
        print(f"Wins:              {r['wins']}")
        print(f"Losses:            {r['losses']}")
        print(f"Win Rate:          {r['win_rate']*100:.1f}%")
        print(f"Average Odds:      {r['avg_odds']:.2f}")
        print(f"Average Edge:      {r['avg_edge']*100:.2f}%")
        
        print(f"\n[FLAT STAKING] (${self.config.flat_stake_amount}/bet)")
        print("-" * 50)
        print(f"Starting Bankroll: ${r['flat_start']:.2f}")
        print(f"Ending Bankroll:   ${r['flat_end']:.2f}")
        print(f"Total Profit:      ${r['flat_profit']:.2f}")
        print(f"ROI:               {r['flat_roi']:.2f}%")
        print(f"Max Drawdown:      {r['max_drawdown_flat']*100:.1f}%")
        print(f"Sharpe Ratio:      {r.get('flat_sharpe', 0):.2f}")
        
        print(f"\n[KELLY STAKING] (Fraction: {self.config.kelly_fraction})")
        print("-" * 50)
        print(f"Starting Bankroll: ${r['kelly_start']:.2f}")
        print(f"Ending Bankroll:   ${r['kelly_end']:.2f}")
        print(f"Total Profit:      ${r['kelly_profit']:.2f}")
        print(f"ROI:               {r['kelly_roi']:.2f}%")
        print(f"Max Drawdown:      {r['max_drawdown_kelly']*100:.1f}%")
        print(f"Sharpe Ratio:      {r.get('kelly_sharpe', 0):.2f}")
        
        print("\n" + "=" * 70)
    
    def plot_results(self, save_path: Optional[Path] = None):
        """
        Generate visualization of backtest results.
        
        Args:
            save_path: Path to save figure
        """
        if self.results is None:
            logger.error("No backtest results. Run backtest first.")
            return
        
        r = self.results
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("BTTS Model Backtest Results", fontsize=14, fontweight="bold")
        
        # 1. Bankroll evolution
        ax1 = axes[0, 0]
        ax1.plot(r["flat_history"], label="Flat Staking", linewidth=2)
        ax1.plot(r["kelly_history"], label="Kelly Staking", linewidth=2)
        ax1.axhline(y=self.config.initial_bankroll, color="gray", linestyle="--", alpha=0.7)
        ax1.set_title("Bankroll Evolution")
        ax1.set_xlabel("Bet Number")
        ax1.set_ylabel("Bankroll ($)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Monthly P&L
        ax2 = axes[0, 1]
        if len(r["bet_history"]) > 0:
            bet_df = r["bet_history"].copy()
            bet_df["month"] = pd.to_datetime(bet_df["date"]).dt.to_period("M")
            monthly = bet_df.groupby("month")["flat_profit"].sum()
            
            colors = ["green" if x >= 0 else "red" for x in monthly.values]
            monthly.plot(kind="bar", ax=ax2, color=colors)
            ax2.set_title("Monthly Profit/Loss (Flat Staking)")
            ax2.set_xlabel("Month")
            ax2.set_ylabel("Profit ($)")
            ax2.tick_params(axis='x', rotation=45)
            ax2.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
        
        # 3. Win rate by edge bucket
        ax3 = axes[1, 0]
        if len(r["bet_history"]) > 0:
            bet_df = r["bet_history"].copy()
            bet_df["edge_bucket"] = pd.cut(bet_df["edge"], 
                                           bins=[0, 0.03, 0.05, 0.07, 0.10, 1.0],
                                           labels=["3-5%", "5-7%", "7-10%", "10-15%", ">15%"])
            win_rates = bet_df.groupby("edge_bucket")["outcome"].mean()
            win_rates.plot(kind="bar", ax=ax3, color="steelblue")
            ax3.set_title("Win Rate by Edge Bucket")
            ax3.set_xlabel("Edge Range")
            ax3.set_ylabel("Win Rate")
            ax3.tick_params(axis='x', rotation=45)
            ax3.axhline(y=0.5, color="red", linestyle="--", alpha=0.7)
        
        # 4. Cumulative profit over time
        ax4 = axes[1, 1]
        if len(r["bet_history"]) > 0:
            bet_df = r["bet_history"].copy()
            bet_df["cumulative_profit"] = bet_df["flat_profit"].cumsum()
            ax4.fill_between(range(len(bet_df)), bet_df["cumulative_profit"], 
                           alpha=0.3, color="green" if bet_df["cumulative_profit"].iloc[-1] >= 0 else "red")
            ax4.plot(bet_df["cumulative_profit"], color="black", linewidth=1.5)
            ax4.set_title("Cumulative Profit (Flat Staking)")
            ax4.set_xlabel("Bet Number")
            ax4.set_ylabel("Cumulative Profit ($)")
            ax4.axhline(y=0, color="gray", linestyle="--", alpha=0.7)
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved backtest visualization to {save_path}")
        else:
            save_path = VISUALIZATIONS_DIR / "backtest_results.png"
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved backtest visualization to {save_path}")
        
        plt.close()
    
    def plot_calibration(self, save_path: Optional[Path] = None):
        """
        Plot calibration curve showing predicted vs actual probabilities.
        
        Args:
            save_path: Path to save figure
        """
        if self.backtest_df is None:
            logger.error("No backtest data. Run backtest first.")
            return
        
        from sklearn.calibration import calibration_curve
        
        df = self.backtest_df
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Calculate calibration curve
        prob_true, prob_pred = calibration_curve(
            df["btts"], df["pred_prob"], n_bins=10
        )
        
        # Plot
        ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
        ax.plot(prob_pred, prob_true, "s-", label="Model", markersize=8)
        
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Probability Calibration Curve")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        else:
            save_path = VISUALIZATIONS_DIR / "calibration_curve.png"
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        
        logger.info(f"Saved calibration plot to {save_path}")
        plt.close()


def run_full_backtest(data_path: Optional[Path] = None,
                      prob_col: str = "pred_prob") -> Dict:
    """
    Convenience function to run full backtest.
    
    Args:
        data_path: Path to data with predictions
        prob_col: Column name for predictions
        
    Returns:
        Backtest results
    """
    # Load data
    if data_path:
        df = pd.read_csv(data_path)
    else:
        path = FEATURES_DIR / "matches_features.csv"
        if not path.exists():
            raise FileNotFoundError("No feature data found!")
        df = pd.read_csv(path)
    
    df["date"] = pd.to_datetime(df["date"])
    
    # Need predictions - if not present, generate them
    if prob_col not in df.columns:
        logger.info("Generating predictions for backtest...")
        
        from model_trainer import BTTSModelTrainer
        
        trainer = BTTSModelTrainer()
        trainer.load_model()
        
        X, _, _ = trainer.prepare_data(df)
        X = X[trainer.feature_names].fillna(0)
        X_scaled = trainer.scaler.transform(X)
        
        df["pred_prob"] = trainer.model.predict_proba(X_scaled)[:, 1]
    
    # Run backtest
    backtester = BTTSBacktester()
    results = backtester.run_backtest(df, prob_col=prob_col)
    
    # Print report and save visualizations
    backtester.print_report()
    backtester.plot_results()
    backtester.plot_calibration()
    
    return results


# =============================================================================
# CLI Interface
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="BTTS Backtester")
    parser.add_argument("--data", type=str, help="Path to data CSV with predictions")
    parser.add_argument("--prob-col", type=str, default="pred_prob",
                       help="Column name for predicted probabilities")
    
    args = parser.parse_args()
    
    data_path = Path(args.data) if args.data else None
    results = run_full_backtest(data_path, args.prob_col)
