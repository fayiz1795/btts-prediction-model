"""
BTTS Prediction Model - Data Preprocessor

Cleans, validates, and prepares match data for feature engineering.
Handles team name standardization, missing values, and data quality checks.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
import re

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import PROCESSED_DATA_DIR, RAW_DATA_DIR


class DataPreprocessor:
    """
    Preprocesses raw match data for feature engineering.
    
    Key responsibilities:
    - Clean and validate data
    - Standardize team names
    - Handle missing values
    - Ensure chronological ordering
    - Flag data quality issues
    """
    
    # Team name standardizations (common variations)
    TEAM_NAME_MAP = {
        # Premier League
        "Man United": "Manchester United",
        "Man City": "Manchester City",
        "Tottenham": "Tottenham Hotspur",
        "Spurs": "Tottenham Hotspur",
        "Newcastle": "Newcastle United", 
        "Brighton": "Brighton & Hove Albion",
        "West Ham": "West Ham United",
        "Wolves": "Wolverhampton Wanderers",
        "Nott'm Forest": "Nottingham Forest",
        "Sheffield Utd": "Sheffield United",
        "Luton": "Luton Town",
        
        # La Liga
        "Atlético Madrid": "Atletico Madrid",
        "Atlético": "Atletico Madrid",
        "Athletic Bilbao": "Athletic Club",
        "Betis": "Real Betis",
        "Celta": "Celta Vigo",
        "Sociedad": "Real Sociedad",
        
        # Serie A
        "Inter": "Inter Milan",
        "Internazionale": "Inter Milan",
        "AC Milan": "Milan",
        "Verona": "Hellas Verona",
        
        # Bundesliga
        "Bayern": "Bayern Munich",
        "Bayern München": "Bayern Munich",
        "Dortmund": "Borussia Dortmund",
        "Borussia M'gladbach": "Borussia Monchengladbach",
        "M'gladbach": "Borussia Monchengladbach",
        "Leverkusen": "Bayer Leverkusen",
        "RB Leipzig": "RB Leipzig",
        "Leipzig": "RB Leipzig",
        
        # Ligue 1
        "Paris Saint-Germain": "PSG",
        "Paris S-G": "PSG",
        "Paris Saint Germain": "PSG",
        "Lyon": "Olympique Lyon",
        "Marseille": "Olympique Marseille",
        "Monaco": "AS Monaco",
    }
    
    def __init__(self):
        """Initialize preprocessor."""
        self.team_name_cache: Dict[str, str] = {}
        
    def standardize_team_name(self, name: str) -> str:
        """
        Standardize team name to consistent format.
        
        Args:
            name: Raw team name
            
        Returns:
            Standardized team name
        """
        if not name:
            return name
            
        # Check cache first
        if name in self.team_name_cache:
            return self.team_name_cache[name]
        
        # Apply mapping
        standardized = self.TEAM_NAME_MAP.get(name, name)
        
        # Clean up common patterns
        standardized = standardized.strip()
        standardized = re.sub(r'\s+', ' ', standardized)  # Multiple spaces
        
        # Cache result
        self.team_name_cache[name] = standardized
        
        return standardized
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full preprocessing pipeline.
        
        Args:
            df: Raw match data DataFrame
            
        Returns:
            Cleaned and validated DataFrame
        """
        logger.info(f"Starting preprocessing of {len(df)} matches...")
        
        df = df.copy()
        
        # Step 1: Basic cleaning
        df = self._clean_basic(df)
        
        # Step 2: Standardize team names
        df = self._standardize_teams(df)
        
        # Step 3: Handle missing values
        df = self._handle_missing(df)
        
        # Step 4: Validate data integrity
        df = self._validate_data(df)
        
        # Step 5: Ensure chronological order (CRITICAL for time-series)
        df = self._sort_chronologically(df)
        
        # Step 6: Add derived columns
        df = self._add_derived_columns(df)
        
        logger.info(f"Preprocessing complete. {len(df)} valid matches.")
        
        return df
    
    def _clean_basic(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic data cleaning."""
        # Ensure date is datetime
        if not pd.api.types.is_datetime64_any_dtype(df["date"]):
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        
        # Drop rows with invalid dates
        df = df.dropna(subset=["date"])
        
        # Ensure numeric columns are correct type
        numeric_cols = ["home_goals", "away_goals"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        # Remove duplicates
        df = df.drop_duplicates(subset=["date", "home_team", "away_team"])
        
        return df
    
    def _standardize_teams(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize all team names."""
        df["home_team"] = df["home_team"].apply(self.standardize_team_name)
        df["away_team"] = df["away_team"].apply(self.standardize_team_name)
        
        # Log unique teams for verification
        all_teams = set(df["home_team"].unique()) | set(df["away_team"].unique())
        logger.info(f"Total unique teams: {len(all_teams)}")
        
        return df
    
    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values."""
        # Required columns - drop rows if missing
        required_cols = ["date", "home_team", "away_team", "home_goals", "away_goals"]
        df = df.dropna(subset=required_cols)
        
        # Optional columns - fill with sensible defaults
        if "league" in df.columns:
            df["league"] = df["league"].fillna("UNKNOWN")
        
        if "season" in df.columns:
            # Infer season from date if missing
            df["season"] = df.apply(
                lambda x: x["season"] if pd.notna(x["season"]) 
                else x["date"].year if x["date"].month >= 7 else x["date"].year - 1,
                axis=1
            )
        
        # Recalculate BTTS if missing
        if "btts" not in df.columns or df["btts"].isna().any():
            df["btts"] = ((df["home_goals"] > 0) & (df["away_goals"] > 0)).astype(int)
        
        # Recalculate total goals if missing
        if "total_goals" not in df.columns:
            df["total_goals"] = df["home_goals"] + df["away_goals"]
        
        return df
    
    def _validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate data integrity and flag issues."""
        initial_count = len(df)
        
        # Remove matches with impossible scores (negative goals)
        df = df[(df["home_goals"] >= 0) & (df["away_goals"] >= 0)]
        
        # Remove matches with suspiciously high scores (likely data errors)
        df = df[(df["home_goals"] <= 15) & (df["away_goals"] <= 15)]
        
        # Remove matches where a team plays itself
        df = df[df["home_team"] != df["away_team"]]
        
        # Remove future matches
        df = df[df["date"] <= datetime.now()]
        
        removed = initial_count - len(df)
        if removed > 0:
            logger.warning(f"Removed {removed} invalid records during validation")
        
        return df
    
    def _sort_chronologically(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Sort data chronologically - CRITICAL for time-series integrity.
        
        This ensures all feature calculations only use past data.
        """
        df = df.sort_values(["date", "league", "home_team"]).reset_index(drop=True)
        
        # Verify sorting
        assert df["date"].is_monotonic_increasing or (df["date"].diff().dt.days >= 0).all(), \
            "Data not properly sorted chronologically!"
        
        return df
    
    def _add_derived_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add useful derived columns."""
        # Result if not present
        if "result" not in df.columns:
            df["result"] = df.apply(
                lambda x: "H" if x["home_goals"] > x["away_goals"]
                else ("A" if x["home_goals"] < x["away_goals"] else "D"),
                axis=1
            )
        
        # Points for home team
        df["home_points"] = df["result"].map({"H": 3, "D": 1, "A": 0})
        df["away_points"] = df["result"].map({"H": 0, "D": 1, "A": 3})
        
        # Clean sheet indicators
        df["home_clean_sheet"] = (df["away_goals"] == 0).astype(int)
        df["away_clean_sheet"] = (df["home_goals"] == 0).astype(int)
        
        # Scored indicators
        df["home_scored"] = (df["home_goals"] > 0).astype(int)
        df["away_scored"] = (df["away_goals"] > 0).astype(int)
        
        # Over/under 2.5 indicator
        df["over_25"] = (df["total_goals"] > 2.5).astype(int)
        
        # Match importance proxy (based on matchday - late season more important)
        if "matchday" in df.columns:
            df["late_season"] = (df["matchday"] > 30).astype(int)
        
        return df
    
    def get_team_history(self, df: pd.DataFrame, team: str, 
                         before_date: datetime, n_matches: int = 10,
                         home_only: bool = False, away_only: bool = False) -> pd.DataFrame:
        """
        Get a team's match history before a specific date.
        
        Args:
            df: Full match DataFrame
            team: Team name
            before_date: Only include matches before this date
            n_matches: Number of matches to return
            home_only: Only return home matches
            away_only: Only return away matches
            
        Returns:
            DataFrame with team's recent matches
        """
        # Filter by date first (most important for avoiding lookahead)
        df_filtered = df[df["date"] < before_date].copy()
        
        if home_only:
            team_matches = df_filtered[df_filtered["home_team"] == team]
        elif away_only:
            team_matches = df_filtered[df_filtered["away_team"] == team]
        else:
            team_matches = df_filtered[
                (df_filtered["home_team"] == team) | (df_filtered["away_team"] == team)
            ]
        
        # Get most recent matches
        team_matches = team_matches.sort_values("date", ascending=False).head(n_matches)
        
        return team_matches.sort_values("date")
    
    def flag_promoted_teams(self, df: pd.DataFrame, min_history: int = 20) -> pd.DataFrame:
        """
        Flag teams with limited historical data (e.g., newly promoted).
        
        Args:
            df: Match DataFrame
            min_history: Minimum matches to not be flagged
            
        Returns:
            DataFrame with promoted team flags
        """
        df = df.copy()
        
        # Calculate matches played per team per season
        team_matches = {}
        
        for idx, row in df.iterrows():
            season = row.get("season", row["date"].year)
            
            for team in [row["home_team"], row["away_team"]]:
                key = (team, season)
                # Count previous matches in this season
                prev_matches = df[
                    (df["date"] < row["date"]) &
                    (df["season"] == season) &
                    ((df["home_team"] == team) | (df["away_team"] == team))
                ]
                team_matches[(key, idx)] = len(prev_matches)
        
        # Flag matches where either team has limited history
        df["home_limited_history"] = 0
        df["away_limited_history"] = 0
        
        for idx, row in df.iterrows():
            season = row.get("season", row["date"].year)
            home_key = ((row["home_team"], season), idx)
            away_key = ((row["away_team"], season), idx)
            
            if team_matches.get(home_key, 0) < min_history:
                df.loc[idx, "home_limited_history"] = 1
            if team_matches.get(away_key, 0) < min_history:
                df.loc[idx, "away_limited_history"] = 1
        
        return df


def preprocess_and_save(input_path: Optional[Path] = None, 
                        output_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Full preprocessing workflow with file I/O.
    
    Args:
        input_path: Path to raw data CSV
        output_path: Path to save processed data
        
    Returns:
        Processed DataFrame
    """
    # Default paths
    input_path = input_path or RAW_DATA_DIR / "all_matches.csv"
    output_path = output_path or PROCESSED_DATA_DIR / "matches_processed.csv"
    
    # Try CSV alternative if main file doesn't exist
    if not input_path.exists():
        input_path = RAW_DATA_DIR / "all_matches_csv.csv"
    
    if not input_path.exists():
        raise FileNotFoundError(f"No raw data found at {input_path}")
    
    # Load raw data
    df = pd.read_csv(input_path)
    df["date"] = pd.to_datetime(df["date"])
    
    # Preprocess
    preprocessor = DataPreprocessor()
    df_processed = preprocessor.preprocess(df)
    
    # Save processed data
    df_processed.to_csv(output_path, index=False)
    logger.info(f"Saved processed data to {output_path}")
    
    return df_processed


def load_processed_data() -> pd.DataFrame:
    """Load preprocessed match data."""
    path = PROCESSED_DATA_DIR / "matches_processed.csv"
    
    if not path.exists():
        logger.warning("Processed data not found. Running preprocessing...")
        return preprocess_and_save()
    
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    logger.info(f"Loaded {len(df)} processed matches")
    
    return df


# =============================================================================
# CLI Interface
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="BTTS Data Preprocessor")
    parser.add_argument("--input", type=str, help="Input CSV path")
    parser.add_argument("--output", type=str, help="Output CSV path")
    
    args = parser.parse_args()
    
    input_path = Path(args.input) if args.input else None
    output_path = Path(args.output) if args.output else None
    
    df = preprocess_and_save(input_path, output_path)
    
    print(f"\nPreprocessing complete!")
    print(f"Total matches: {len(df)}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Leagues: {df['league'].unique().tolist()}")
    print(f"\nBTTS distribution:")
    print(df["btts"].value_counts(normalize=True))
