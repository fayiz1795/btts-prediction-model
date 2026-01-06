"""
BTTS Prediction Model - Feature Engineer

Creates predictive features from historical match data.
All features are carefully designed to avoid lookahead bias.

CRITICAL: All rolling/aggregate calculations use only data BEFORE the match date.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from functools import lru_cache

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import FEATURE_CONFIG, FEATURES_DIR


class FeatureEngineer:
    """
    Engineers features for BTTS prediction.
    
    All features are calculated using only historical data available
    BEFORE each match to prevent lookahead bias.
    """
    
    def __init__(self, config=None):
        """
        Initialize feature engineer.
        
        Args:
            config: Feature configuration. Uses default if None.
        """
        self.config = config or FEATURE_CONFIG
        self._team_stats_cache = {}
        
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer all features for the dataset.
        
        Args:
            df: Preprocessed match DataFrame (must be sorted by date!)
            
        Returns:
            DataFrame with engineered features
        """
        logger.info(f"Engineering features for {len(df)} matches...")
        
        # Verify chronological sorting
        assert df["date"].is_monotonic_increasing, \
            "Data must be sorted chronologically for feature engineering!"
        
        df = df.copy()
        
        # Calculate features for each match
        features_list = []
        
        for idx in range(len(df)):
            if idx % 1000 == 0:
                logger.info(f"Processing match {idx}/{len(df)}...")
            
            row = df.iloc[idx]
            history = df.iloc[:idx]  # Only use data before this match
            
            features = self._calculate_match_features(row, history)
            features_list.append(features)
        
        # Create features DataFrame
        features_df = pd.DataFrame(features_list)
        
        # Combine with original data
        result = pd.concat([df.reset_index(drop=True), features_df], axis=1)
        
        logger.info(f"Engineered {len(features_df.columns)} features")
        
        return result
    
    def _calculate_match_features(self, match: pd.Series, history: pd.DataFrame) -> Dict:
        """
        Calculate all features for a single match.
        
        Args:
            match: Match row
            history: All matches before this one
            
        Returns:
            Dictionary of feature values
        """
        home_team = match["home_team"]
        away_team = match["away_team"]
        match_date = match["date"]
        league = match.get("league", "UNKNOWN")
        
        features = {}
        
        # Team performance features
        for window in [self.config.form_window_short, self.config.form_window_medium]:
            suffix = f"_{window}"
            
            # Home team stats (all games)
            home_stats = self._get_team_stats(history, home_team, window)
            features.update({f"home_goals_scored_avg{suffix}": home_stats["goals_scored_avg"]})
            features.update({f"home_goals_conceded_avg{suffix}": home_stats["goals_conceded_avg"]})
            features.update({f"home_btts_pct{suffix}": home_stats["btts_pct"]})
            features.update({f"home_scored_pct{suffix}": home_stats["scored_pct"]})
            features.update({f"home_conceded_pct{suffix}": home_stats["conceded_pct"]})
            features.update({f"home_clean_sheet_pct{suffix}": home_stats["clean_sheet_pct"]})
            features.update({f"home_form_points{suffix}": home_stats["form_points"]})
            
            # Away team stats (all games)
            away_stats = self._get_team_stats(history, away_team, window)
            features.update({f"away_goals_scored_avg{suffix}": away_stats["goals_scored_avg"]})
            features.update({f"away_goals_conceded_avg{suffix}": away_stats["goals_conceded_avg"]})
            features.update({f"away_btts_pct{suffix}": away_stats["btts_pct"]})
            features.update({f"away_scored_pct{suffix}": away_stats["scored_pct"]})
            features.update({f"away_conceded_pct{suffix}": away_stats["conceded_pct"]})
            features.update({f"away_clean_sheet_pct{suffix}": away_stats["clean_sheet_pct"]})
            features.update({f"away_form_points{suffix}": away_stats["form_points"]})
        
        # Home/away split features (team's performance specifically at home/away)
        if self.config.calculate_home_away_splits:
            home_at_home = self._get_team_stats(
                history, home_team, self.config.form_window_medium, home_only=True
            )
            away_at_away = self._get_team_stats(
                history, away_team, self.config.form_window_medium, away_only=True
            )
            
            features["home_goals_home_avg"] = home_at_home["goals_scored_avg"]
            features["home_conceded_home_avg"] = home_at_home["goals_conceded_avg"]
            features["home_btts_home_pct"] = home_at_home["btts_pct"]
            
            features["away_goals_away_avg"] = away_at_away["goals_scored_avg"]
            features["away_conceded_away_avg"] = away_at_away["goals_conceded_avg"]
            features["away_btts_away_pct"] = away_at_away["btts_pct"]
        
        # Head-to-head features
        h2h_stats = self._get_h2h_stats(history, home_team, away_team)
        features["h2h_btts_rate"] = h2h_stats["btts_rate"]
        features["h2h_avg_goals"] = h2h_stats["avg_goals"]
        features["h2h_home_wins_pct"] = h2h_stats["home_wins_pct"]
        features["h2h_matches_count"] = h2h_stats["matches_count"]
        
        # League baseline
        league_stats = self._get_league_baseline(history, league)
        features["league_btts_baseline"] = league_stats["btts_rate"]
        features["league_avg_goals"] = league_stats["avg_goals"]
        
        # Rest days
        features["rest_days_home"] = self._get_rest_days(history, home_team, match_date)
        features["rest_days_away"] = self._get_rest_days(history, away_team, match_date)
        
        # Combined/differential features
        features["btts_combined_pct"] = (
            features.get(f"home_btts_pct_{self.config.form_window_medium}", 0) + 
            features.get(f"away_btts_pct_{self.config.form_window_medium}", 0)
        ) / 2
        
        features["goals_total_avg"] = (
            features.get(f"home_goals_scored_avg_{self.config.form_window_medium}", 0) +
            features.get(f"away_goals_scored_avg_{self.config.form_window_medium}", 0)
        )
        
        features["attack_vs_defense_home"] = (
            features.get(f"home_goals_scored_avg_{self.config.form_window_medium}", 0) -
            features.get(f"away_clean_sheet_pct_{self.config.form_window_medium}", 0)
        )
        
        features["attack_vs_defense_away"] = (
            features.get(f"away_goals_scored_avg_{self.config.form_window_medium}", 0) -
            features.get(f"home_clean_sheet_pct_{self.config.form_window_medium}", 0)
        )
        
        features["form_diff"] = (
            features.get(f"home_form_points_{self.config.form_window_short}", 0) -
            features.get(f"away_form_points_{self.config.form_window_short}", 0)
        )
        
        # Scoring probability features (key for BTTS)
        features["prob_home_scores"] = features.get(f"home_scored_pct_{self.config.form_window_medium}", 0.5)
        features["prob_away_scores"] = features.get(f"away_scored_pct_{self.config.form_window_medium}", 0.5)
        
        # Naive BTTS probability (independence assumption)
        features["naive_btts_prob"] = features["prob_home_scores"] * features["prob_away_scores"]
        
        return features
    
    def _get_team_stats(self, history: pd.DataFrame, team: str, n_matches: int,
                        home_only: bool = False, away_only: bool = False) -> Dict:
        """
        Calculate team statistics from recent matches.
        
        Args:
            history: Historical matches
            team: Team name
            n_matches: Number of matches to consider
            home_only: Only consider home matches
            away_only: Only consider away matches
            
        Returns:
            Dictionary of statistics
        """
        # Default stats for teams with no history
        default_stats = {
            "goals_scored_avg": 1.3,  # League average approximation
            "goals_conceded_avg": 1.3,
            "btts_pct": 0.5,
            "scored_pct": 0.75,
            "conceded_pct": 0.75,
            "clean_sheet_pct": 0.25,
            "form_points": 1.33,  # Average (~40 points per season / 38 games)
            "matches_count": 0,
        }
        
        # Filter matches for this team
        if home_only:
            team_matches = history[history["home_team"] == team].copy()
        elif away_only:
            team_matches = history[history["away_team"] == team].copy()
        else:
            home_matches = history[history["home_team"] == team].copy()
            away_matches = history[history["away_team"] == team].copy()
            
            # Normalize columns so we can combine
            home_matches["team_goals"] = home_matches["home_goals"]
            home_matches["opponent_goals"] = home_matches["away_goals"]
            if "home_points" in home_matches.columns:
                home_matches["team_points"] = home_matches["home_points"]
            else:
                home_matches["team_points"] = home_matches["result"].map({"H": 3, "D": 1, "A": 0})
            
            away_matches["team_goals"] = away_matches["away_goals"]
            away_matches["opponent_goals"] = away_matches["home_goals"]
            if "away_points" in away_matches.columns:
                away_matches["team_points"] = away_matches["away_points"]
            else:
                away_matches["team_points"] = away_matches["result"].map({"H": 0, "D": 1, "A": 3})
            
            team_matches = pd.concat([home_matches, away_matches]).sort_values("date", ascending=False)
        
        # Get recent matches
        team_matches = team_matches.head(n_matches)
        
        if len(team_matches) < self.config.min_matches_for_features:
            return default_stats
        
        # Calculate stats
        if home_only:
            goals_scored = team_matches["home_goals"]
            goals_conceded = team_matches["away_goals"]
            points = team_matches["result"].map({"H": 3, "D": 1, "A": 0})
        elif away_only:
            goals_scored = team_matches["away_goals"]
            goals_conceded = team_matches["home_goals"]
            points = team_matches["result"].map({"H": 0, "D": 1, "A": 3})
        else:
            goals_scored = team_matches["team_goals"]
            goals_conceded = team_matches["opponent_goals"]
            points = team_matches["team_points"]
        
        btts = (goals_scored > 0) & (goals_conceded > 0)
        scored = goals_scored > 0
        conceded = goals_conceded > 0
        clean_sheet = goals_conceded == 0
        
        return {
            "goals_scored_avg": goals_scored.mean(),
            "goals_conceded_avg": goals_conceded.mean(),
            "btts_pct": btts.mean(),
            "scored_pct": scored.mean(),
            "conceded_pct": conceded.mean(),
            "clean_sheet_pct": clean_sheet.mean(),
            "form_points": points.mean(),
            "matches_count": len(team_matches),
        }
    
    def _get_h2h_stats(self, history: pd.DataFrame, home_team: str, away_team: str) -> Dict:
        """
        Calculate head-to-head statistics.
        
        Args:
            history: Historical matches
            home_team: Home team name
            away_team: Away team name
            
        Returns:
            H2H statistics
        """
        default_stats = {
            "btts_rate": 0.5,
            "avg_goals": 2.5,
            "home_wins_pct": 0.45,
            "matches_count": 0,
        }
        
        # Find H2H matches (either as home or away)
        h2h = history[
            ((history["home_team"] == home_team) & (history["away_team"] == away_team)) |
            ((history["home_team"] == away_team) & (history["away_team"] == home_team))
        ]
        
        # Limit to recent H2H
        h2h = h2h.sort_values("date", ascending=False).head(self.config.h2h_lookback_matches)
        
        if len(h2h) < 2:
            return default_stats
        
        # Calculate H2H stats
        btts_rate = h2h["btts"].mean()
        avg_goals = h2h["total_goals"].mean()
        
        # Home wins for the current home team
        home_wins = h2h[
            (h2h["home_team"] == home_team) & (h2h["result"] == "H")
        ].shape[0]
        away_wins = h2h[
            (h2h["away_team"] == home_team) & (h2h["result"] == "A")
        ].shape[0]
        home_wins_pct = (home_wins + away_wins) / len(h2h) if len(h2h) > 0 else 0.5
        
        return {
            "btts_rate": btts_rate,
            "avg_goals": avg_goals,
            "home_wins_pct": home_wins_pct,
            "matches_count": len(h2h),
        }
    
    def _get_league_baseline(self, history: pd.DataFrame, league: str) -> Dict:
        """
        Calculate league-specific baseline statistics.
        
        Args:
            history: Historical matches
            league: League code
            
        Returns:
            League baseline stats
        """
        league_matches = history[history["league"] == league].tail(
            self.config.league_baseline_window
        )
        
        if len(league_matches) < 20:
            # Fall back to all leagues
            league_matches = history.tail(self.config.league_baseline_window)
        
        if len(league_matches) == 0:
            return {"btts_rate": 0.5, "avg_goals": 2.5}
        
        return {
            "btts_rate": league_matches["btts"].mean(),
            "avg_goals": league_matches["total_goals"].mean(),
        }
    
    def _get_rest_days(self, history: pd.DataFrame, team: str, match_date: datetime) -> int:
        """
        Calculate days since team's last match.
        
        Args:
            history: Historical matches
            team: Team name
            match_date: Date of current match
            
        Returns:
            Number of rest days (capped at 30)
        """
        team_matches = history[
            (history["home_team"] == team) | (history["away_team"] == team)
        ]
        
        if len(team_matches) == 0:
            return 7  # Default to a week
        
        last_match_date = team_matches["date"].max()
        rest_days = (match_date - last_match_date).days
        
        return min(rest_days, 30)  # Cap at 30 days
    
    def get_feature_names(self) -> List[str]:
        """Get list of all feature column names."""
        # Create a dummy match to get feature names
        dummy_match = pd.Series({
            "date": pd.Timestamp("2024-01-01"),
            "home_team": "Team A",
            "away_team": "Team B",
            "league": "PL",
            "home_goals": 1,
            "away_goals": 1,
            "btts": 1,
            "total_goals": 2,
        })
        
        # Create empty history with required columns
        empty_history = pd.DataFrame(columns=[
            "date", "home_team", "away_team", "league", "home_goals", "away_goals",
            "btts", "total_goals", "result", "home_points", "away_points"
        ])
        
        features = self._calculate_match_features(dummy_match, empty_history)
        return list(features.keys())


def engineer_and_save(input_path: Optional[Path] = None,
                      output_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Run feature engineering pipeline and save results.
    
    Args:
        input_path: Path to processed data
        output_path: Path to save feature data
        
    Returns:
        DataFrame with features
    """
    from preprocessor import load_processed_data
    
    # Load processed data
    if input_path:
        df = pd.read_csv(input_path)
        df["date"] = pd.to_datetime(df["date"])
    else:
        df = load_processed_data()
    
    # Engineer features
    engineer = FeatureEngineer()
    df_features = engineer.engineer_features(df)
    
    # Save
    output_path = output_path or FEATURES_DIR / "matches_features.csv"
    df_features.to_csv(output_path, index=False)
    logger.info(f"Saved feature data to {output_path}")
    
    return df_features


def load_feature_data() -> pd.DataFrame:
    """Load feature-engineered data."""
    path = FEATURES_DIR / "matches_features.csv"
    
    if not path.exists():
        logger.warning("Feature data not found. Running feature engineering...")
        return engineer_and_save()
    
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    logger.info(f"Loaded {len(df)} matches with features")
    
    return df


# =============================================================================
# CLI Interface
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="BTTS Feature Engineer")
    parser.add_argument("--input", type=str, help="Input processed CSV path")
    parser.add_argument("--output", type=str, help="Output features CSV path")
    
    args = parser.parse_args()
    
    input_path = Path(args.input) if args.input else None
    output_path = Path(args.output) if args.output else None
    
    df = engineer_and_save(input_path, output_path)
    
    print(f"\nFeature engineering complete!")
    print(f"Total matches: {len(df)}")
    print(f"Total features: {len([c for c in df.columns if c not in ['date', 'home_team', 'away_team', 'league', 'btts']])}")
    
    # Show feature statistics
    engineer = FeatureEngineer()
    feature_names = engineer.get_feature_names()
    print(f"\nGenerated {len(feature_names)} features")
