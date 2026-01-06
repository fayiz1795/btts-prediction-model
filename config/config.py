"""
BTTS Prediction Model - Configuration Module

Central configuration for API endpoints, feature parameters, model settings,
and file paths. Designed for extensibility (e.g., adding xG features later).
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"

# Model and output directories
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VISUALIZATIONS_DIR = OUTPUTS_DIR / "visualizations"

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURES_DIR, 
                 MODELS_DIR, VISUALIZATIONS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


# =============================================================================
# API CONFIGURATION
# =============================================================================

@dataclass
class APIConfig:
    """Configuration for football-data.org API."""
    
    base_url: str = "https://api.football-data.org/v4"
    api_key: Optional[str] = None  # Set via environment variable
    
    # Rate limiting (free tier: 10 requests/minute)
    requests_per_minute: int = 10
    request_delay_seconds: float = 6.0
    
    # League codes for top 5 European leagues
    league_codes: Dict[str, str] = field(default_factory=lambda: {
        "Premier League": "PL",
        "La Liga": "PD",
        "Serie A": "SA",
        "Bundesliga": "BL1",
        "Ligue 1": "FL1"
    })
    
    # Seasons to collect (format: YYYY for football-data.org)
    seasons: List[int] = field(default_factory=lambda: [2019, 2020, 2021, 2022, 2023, 2024])
    
    def __post_init__(self):
        # Try to load API key from environment
        self.api_key = os.environ.get("FOOTBALL_DATA_API_KEY", self.api_key)


# =============================================================================
# FEATURE ENGINEERING CONFIGURATION
# =============================================================================

@dataclass
class FeatureConfig:
    """Parameters for feature engineering."""
    
    # Rolling window sizes for different features
    form_window_short: int = 5   # Last 5 games for form
    form_window_medium: int = 10  # Last 10 games for stability
    form_window_long: int = 20   # Longer-term trends
    
    # Head-to-head lookback
    h2h_lookback_matches: int = 10  # Last 10 H2H meetings
    h2h_lookback_years: int = 5     # Max years back for H2H
    
    # Minimum matches required for reliable features
    min_matches_for_features: int = 3
    
    # Home/Away split settings
    calculate_home_away_splits: bool = True
    
    # xG features (placeholder for future integration)
    use_xg_features: bool = False  # Set to True when xG data available
    xg_data_source: Optional[str] = None  # e.g., "fbref", "opta"
    
    # League baseline calculation
    league_baseline_window: int = 50  # Games to calculate league BTTS baseline
    
    # Feature columns to generate (can be extended)
    base_features: List[str] = field(default_factory=lambda: [
        # Scoring features
        "home_goals_scored_avg",
        "home_goals_conceded_avg",
        "away_goals_scored_avg", 
        "away_goals_conceded_avg",
        
        # BTTS-specific features
        "home_btts_pct",
        "away_btts_pct",
        "home_scored_pct",  # % of games where home team scored
        "home_conceded_pct",  # % of games where home team conceded
        "away_scored_pct",
        "away_conceded_pct",
        
        # Clean sheet features
        "home_clean_sheet_pct",
        "away_clean_sheet_pct",
        
        # Form features
        "home_form_points",
        "away_form_points",
        "home_form_goals",
        "away_form_goals",
        
        # Head-to-head
        "h2h_btts_rate",
        "h2h_avg_goals",
        
        # Contextual
        "rest_days_home",
        "rest_days_away",
        "league_btts_baseline",
    ])
    
    # xG features to add when available
    xg_features: List[str] = field(default_factory=lambda: [
        "home_xg_avg",
        "home_xga_avg",
        "away_xg_avg",
        "away_xga_avg",
        "home_xg_overperformance",  # Goals - xG
        "away_xg_overperformance",
    ])


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for model training and evaluation."""
    
    # Model selection
    primary_model: str = "xgboost"  # Options: "logistic", "random_forest", "xgboost"
    
    # Train/validation/test split
    test_seasons: List[int] = field(default_factory=lambda: [2024])  # Hold out 2024-25
    validation_seasons: List[int] = field(default_factory=lambda: [2023])  # 2023-24 for validation
    
    # Walk-forward cross-validation
    cv_folds: int = 5
    cv_step_weeks: int = 2  # Step forward 2 weeks at a time
    
    # XGBoost hyperparameters (tuned defaults)
    xgb_params: Dict = field(default_factory=lambda: {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": 42,
    })
    
    # Logistic regression parameters
    logistic_params: Dict = field(default_factory=lambda: {
        "C": 1.0,
        "penalty": "l2",
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": 42,
    })
    
    # Random forest parameters
    rf_params: Dict = field(default_factory=lambda: {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "random_state": 42,
    })
    
    # Probability threshold for predictions
    prediction_threshold: float = 0.5
    
    # Model persistence
    model_filename: str = "btts_model.joblib"


# =============================================================================
# BETTING & BACKTESTING CONFIGURATION
# =============================================================================

@dataclass
class BettingConfig:
    """Configuration for value betting and backtesting."""
    
    # Minimum edge required to place a bet
    min_edge_threshold: float = 0.03  # 3% edge over implied probability
    
    # Kelly criterion settings
    kelly_fraction: float = 0.25  # Quarter Kelly for safety
    max_stake_pct: float = 0.05   # Max 5% of bankroll per bet
    
    # Backtesting settings
    initial_bankroll: float = 1000.0
    flat_stake_amount: float = 10.0  # For flat staking comparison
    
    # Odds filtering
    min_odds: float = 1.40  # Filter out odds below this
    max_odds: float = 3.50  # Filter out odds above this
    
    # Commission/vig adjustment (for exchange betting)
    commission_rate: float = 0.0  # 0% for bookmakers, ~2% for exchanges


# =============================================================================
# GLOBAL CONFIG INSTANCES
# =============================================================================

API_CONFIG = APIConfig()
FEATURE_CONFIG = FeatureConfig()
MODEL_CONFIG = ModelConfig()
BETTING_CONFIG = BettingConfig()


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_league_code(league_name: str) -> str:
    """Get API league code from league name."""
    return API_CONFIG.league_codes.get(league_name, "")


def get_all_league_codes() -> List[str]:
    """Get all league codes for data collection."""
    return list(API_CONFIG.league_codes.values())


def enable_xg_features(data_source: str = "fbref"):
    """Enable xG features when data becomes available."""
    FEATURE_CONFIG.use_xg_features = True
    FEATURE_CONFIG.xg_data_source = data_source
    FEATURE_CONFIG.base_features.extend(FEATURE_CONFIG.xg_features)
    print(f"xG features enabled with source: {data_source}")
