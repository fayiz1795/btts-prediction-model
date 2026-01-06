"""
BTTS Prediction Model - Predictor

Generates predictions for upcoming matches using trained models.
Identifies value betting opportunities.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
import joblib

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import config and modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import (
    MODEL_CONFIG, BETTING_CONFIG, MODELS_DIR, 
    FEATURES_DIR, PROCESSED_DATA_DIR
)


class BTTSPredictor:
    """
    Generates BTTS predictions for upcoming matches.
    
    Workflow:
    1. Load trained model
    2. Get upcoming fixtures
    3. Generate features using historical data
    4. Predict probabilities
    5. Compare with market odds
    6. Output value bet recommendations
    """
    
    def __init__(self, model_path: Optional[Path] = None):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to saved model file
        """
        self.model_path = model_path or MODELS_DIR / MODEL_CONFIG.model_filename
        self.model = None
        self.scaler = None
        self.feature_names = []
        self.historical_data = None
        
        self._load_model()
    
    def _load_model(self):
        """Load trained model and scaler."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Train a model first."
            )
        
        model_data = joblib.load(self.model_path)
        
        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.feature_names = model_data["feature_names"]
        
        logger.info(f"Loaded model from {self.model_path}")
    
    def load_historical_data(self, data_path: Optional[Path] = None):
        """
        Load historical data for feature generation.
        
        Args:
            data_path: Path to historical data
        """
        if data_path:
            df = pd.read_csv(data_path)
        else:
            # Try features file first, then processed
            features_path = FEATURES_DIR / "matches_features.csv"
            processed_path = PROCESSED_DATA_DIR / "matches_processed.csv"
            
            if features_path.exists():
                df = pd.read_csv(features_path)
            elif processed_path.exists():
                df = pd.read_csv(processed_path)
            else:
                raise FileNotFoundError("No historical data found!")
        
        df["date"] = pd.to_datetime(df["date"])
        self.historical_data = df.sort_values("date")
        
        logger.info(f"Loaded {len(df)} historical matches")
    
    def generate_features(self, home_team: str, away_team: str, 
                          league: str, match_date: datetime = None) -> pd.DataFrame:
        """
        Generate features for an upcoming match.
        
        Args:
            home_team: Home team name
            away_team: Away team name
            league: League code
            match_date: Match date (defaults to today)
            
        Returns:
            DataFrame with features
        """
        if self.historical_data is None:
            self.load_historical_data()
        
        match_date = match_date or datetime.now()
        
        # Import feature engineer
        from feature_engineer import FeatureEngineer
        
        engineer = FeatureEngineer()
        
        # Create a dummy match row
        match = pd.Series({
            "date": match_date,
            "home_team": home_team,
            "away_team": away_team,
            "league": league,
        })
        
        # Use only historical data before match date
        history = self.historical_data[self.historical_data["date"] < match_date]
        
        # Generate features
        features = engineer._calculate_match_features(match, history)
        
        return pd.DataFrame([features])
    
    def predict_single(self, home_team: str, away_team: str, 
                       league: str, odds_btts_yes: float = None,
                       match_date: datetime = None) -> Dict:
        """
        Predict BTTS for a single upcoming match.
        
        Args:
            home_team: Home team name
            away_team: Away team name
            league: League code
            odds_btts_yes: Betting odds for BTTS Yes
            match_date: Match date
            
        Returns:
            Prediction result with value bet analysis
        """
        # Generate features
        features_df = self.generate_features(home_team, away_team, league, match_date)
        
        # Align features with training columns
        missing_cols = set(self.feature_names) - set(features_df.columns)
        for col in missing_cols:
            features_df[col] = 0
        
        X = features_df[self.feature_names].fillna(0)
        
        # Scale and predict
        X_scaled = self.scaler.transform(X)
        
        prob_btts_yes = self.model.predict_proba(X_scaled)[0, 1]
        prob_btts_no = 1 - prob_btts_yes
        prediction = int(prob_btts_yes >= MODEL_CONFIG.prediction_threshold)
        
        result = {
            "home_team": home_team,
            "away_team": away_team,
            "league": league,
            "date": match_date or datetime.now(),
            "prediction": "Yes" if prediction == 1 else "No",
            "prob_btts_yes": round(prob_btts_yes, 4),
            "prob_btts_no": round(prob_btts_no, 4),
            "confidence": round(max(prob_btts_yes, prob_btts_no), 4),
        }
        
        # Value bet analysis if odds provided
        if odds_btts_yes:
            implied_prob = 1 / odds_btts_yes
            edge = prob_btts_yes - implied_prob
            ev = (prob_btts_yes * (odds_btts_yes - 1)) - (1 - prob_btts_yes)
            
            result["odds_btts_yes"] = odds_btts_yes
            result["implied_prob"] = round(implied_prob, 4)
            result["edge"] = round(edge, 4)
            result["expected_value"] = round(ev, 4)
            result["is_value_bet"] = edge >= BETTING_CONFIG.min_edge_threshold
            
            if result["is_value_bet"]:
                # Calculate Kelly stake
                b = odds_btts_yes - 1
                p = prob_btts_yes
                q = 1 - p
                kelly = max(0, (b * p - q) / b)
                kelly_stake = kelly * BETTING_CONFIG.kelly_fraction
                kelly_stake = min(kelly_stake, BETTING_CONFIG.max_stake_pct)
                
                result["kelly_stake_pct"] = round(kelly_stake * 100, 2)
                result["recommended_stake"] = round(
                    BETTING_CONFIG.initial_bankroll * kelly_stake, 2
                )
        
        return result
    
    def predict_batch(self, fixtures: List[Dict]) -> pd.DataFrame:
        """
        Predict BTTS for multiple upcoming matches.
        
        Args:
            fixtures: List of fixture dictionaries with:
                - home_team: str
                - away_team: str
                - league: str
                - odds_btts_yes: float (optional)
                - match_date: datetime (optional)
                
        Returns:
            DataFrame with all predictions
        """
        results = []
        
        for fixture in fixtures:
            try:
                result = self.predict_single(
                    home_team=fixture["home_team"],
                    away_team=fixture["away_team"],
                    league=fixture.get("league", "UNKNOWN"),
                    odds_btts_yes=fixture.get("odds_btts_yes"),
                    match_date=fixture.get("match_date"),
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting {fixture}: {e}")
                continue
        
        return pd.DataFrame(results)
    
    def get_value_bets(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """
        Filter predictions to show only value bets.
        
        Args:
            predictions: DataFrame with predictions
            
        Returns:
            DataFrame with value bets only
        """
        if "is_value_bet" not in predictions.columns:
            logger.warning("No odds data - cannot identify value bets")
            return predictions
        
        value_bets = predictions[predictions["is_value_bet"] == True].copy()
        value_bets = value_bets.sort_values("edge", ascending=False)
        
        return value_bets
    
    def format_output(self, predictions: pd.DataFrame) -> str:
        """
        Format predictions for display.
        
        Args:
            predictions: DataFrame with predictions
            
        Returns:
            Formatted string output
        """
        output = []
        output.append("\n" + "=" * 70)
        output.append("BTTS PREDICTIONS")
        output.append("=" * 70)
        
        for _, row in predictions.iterrows():
            output.append(f"\n{row['home_team']} vs {row['away_team']} ({row['league']})")
            output.append("-" * 50)
            output.append(f"  Prediction: BTTS {row['prediction']}")
            output.append(f"  Probability: {row['prob_btts_yes']*100:.1f}% Yes / {row['prob_btts_no']*100:.1f}% No")
            output.append(f"  Confidence: {row['confidence']*100:.1f}%")
            
            if "odds_btts_yes" in row and pd.notna(row["odds_btts_yes"]):
                output.append(f"\n  🎲 BETTING ANALYSIS:")
                output.append(f"     Odds BTTS Yes: {row['odds_btts_yes']:.2f}")
                output.append(f"     Implied Prob:  {row['implied_prob']*100:.1f}%")
                output.append(f"     Edge:          {row['edge']*100:.2f}%")
                output.append(f"     Expected Value: {row['expected_value']:.3f}")
                
                if row.get("is_value_bet"):
                    output.append(f"\n  ✅ VALUE BET FOUND!")
                    output.append(f"     Recommended Stake: ${row.get('recommended_stake', 0):.2f}")
                    output.append(f"     ({row.get('kelly_stake_pct', 0):.2f}% of bankroll)")
                else:
                    output.append(f"\n  ❌ No value (edge < {BETTING_CONFIG.min_edge_threshold*100:.1f}%)")
        
        output.append("\n" + "=" * 70)
        
        return "\n".join(output)


def predict_upcoming(fixtures: List[Dict], model_path: Path = None) -> pd.DataFrame:
    """
    Convenience function to predict upcoming matches.
    
    Args:
        fixtures: List of fixture dictionaries
        model_path: Path to model file
        
    Returns:
        DataFrame with predictions
    """
    predictor = BTTSPredictor(model_path)
    predictions = predictor.predict_batch(fixtures)
    
    # Print formatted output
    print(predictor.format_output(predictions))
    
    return predictions


# =============================================================================
# CLI Interface
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="BTTS Predictor")
    parser.add_argument("--home", type=str, required=True, help="Home team")
    parser.add_argument("--away", type=str, required=True, help="Away team")
    parser.add_argument("--league", type=str, default="PL", help="League code")
    parser.add_argument("--odds", type=float, help="BTTS Yes odds")
    
    args = parser.parse_args()
    
    # Make prediction
    predictor = BTTSPredictor()
    result = predictor.predict_single(
        home_team=args.home,
        away_team=args.away,
        league=args.league,
        odds_btts_yes=args.odds,
    )
    
    # Print result
    output_df = pd.DataFrame([result])
    print(predictor.format_output(output_df))
