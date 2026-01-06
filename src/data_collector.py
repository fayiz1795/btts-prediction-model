"""
BTTS Prediction Model - Data Collector

Fetches historical match data from football-data.org API or CSV sources.
Handles rate limiting, error recovery, and data storage.
"""

import os
import time
import json
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import config
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config import API_CONFIG, RAW_DATA_DIR, get_all_league_codes


class FootballDataCollector:
    """
    Collects match data from football-data.org API.
    
    Free tier limitations:
    - 10 requests per minute
    - Limited historical data access
    - No xG data (proxy metrics used)
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize collector with API credentials.
        
        Args:
            api_key: football-data.org API key. If None, uses env variable.
        """
        self.api_key = api_key or API_CONFIG.api_key
        self.base_url = API_CONFIG.base_url
        self.request_delay = API_CONFIG.request_delay_seconds
        self.last_request_time = 0
        
        # Headers for API requests
        self.headers = {
            "X-Auth-Token": self.api_key or ""
        }
        
    def _rate_limit(self):
        """Enforce rate limiting between API calls."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.request_delay:
            time.sleep(self.request_delay - elapsed)
        self.last_request_time = time.time()
    
    def _make_request(self, endpoint: str, params: Optional[Dict] = None) -> Optional[Dict]:
        """
        Make a rate-limited API request.
        
        Args:
            endpoint: API endpoint path
            params: Query parameters
            
        Returns:
            JSON response or None if failed
        """
        self._rate_limit()
        
        url = f"{self.base_url}/{endpoint}"
        
        try:
            response = requests.get(url, headers=self.headers, params=params, timeout=30)
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                logger.warning("Rate limit exceeded. Waiting 60 seconds...")
                time.sleep(60)
                return self._make_request(endpoint, params)
            else:
                logger.error(f"API request failed: {response.status_code} - {response.text}")
                return None
                
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error: {e}")
            return None
    
    def fetch_league_matches(self, league_code: str, season: int) -> Optional[pd.DataFrame]:
        """
        Fetch all matches for a league and season.
        
        Args:
            league_code: League code (e.g., "PL" for Premier League)
            season: Season year (e.g., 2023 for 2023-24 season)
            
        Returns:
            DataFrame with match data or None
        """
        logger.info(f"Fetching matches for {league_code} season {season}...")
        
        endpoint = f"competitions/{league_code}/matches"
        params = {"season": season}
        
        data = self._make_request(endpoint, params)
        
        if not data or "matches" not in data:
            logger.error(f"No match data returned for {league_code} {season}")
            return None
        
        matches = []
        for match in data["matches"]:
            if match.get("status") != "FINISHED":
                continue
                
            score = match.get("score", {})
            full_time = score.get("fullTime", {})
            
            home_goals = full_time.get("home")
            away_goals = full_time.get("away")
            
            if home_goals is None or away_goals is None:
                continue
            
            # Calculate BTTS
            btts = 1 if (home_goals > 0 and away_goals > 0) else 0
            
            match_record = {
                "match_id": match.get("id"),
                "date": match.get("utcDate", "")[:10],
                "league": league_code,
                "season": season,
                "matchday": match.get("matchday"),
                "home_team": match.get("homeTeam", {}).get("name"),
                "away_team": match.get("awayTeam", {}).get("name"),
                "home_goals": home_goals,
                "away_goals": away_goals,
                "total_goals": home_goals + away_goals,
                "btts": btts,
                "result": self._get_result(home_goals, away_goals),
            }
            
            matches.append(match_record)
        
        if not matches:
            return None
            
        df = pd.DataFrame(matches)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        
        logger.info(f"Fetched {len(df)} matches for {league_code} {season}")
        return df
    
    def _get_result(self, home_goals: int, away_goals: int) -> str:
        """Get match result as H/D/A."""
        if home_goals > away_goals:
            return "H"
        elif home_goals < away_goals:
            return "A"
        else:
            return "D"
    
    def fetch_all_leagues(self, seasons: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Fetch data for all configured leagues and seasons.
        
        Args:
            seasons: List of seasons to fetch. Uses config default if None.
            
        Returns:
            Combined DataFrame with all match data
        """
        seasons = seasons or API_CONFIG.seasons
        league_codes = get_all_league_codes()
        
        all_matches = []
        
        for league_code in league_codes:
            for season in seasons:
                df = self.fetch_league_matches(league_code, season)
                if df is not None:
                    all_matches.append(df)
                    
                    # Save individual league/season file
                    filename = f"{league_code}_{season}.csv"
                    filepath = RAW_DATA_DIR / filename
                    df.to_csv(filepath, index=False)
                    logger.info(f"Saved {filepath}")
        
        if not all_matches:
            logger.error("No match data collected!")
            return pd.DataFrame()
        
        combined = pd.concat(all_matches, ignore_index=True)
        combined = combined.sort_values("date").reset_index(drop=True)
        
        # Save combined file
        combined_path = RAW_DATA_DIR / "all_matches.csv"
        combined.to_csv(combined_path, index=False)
        logger.info(f"Saved combined data: {combined_path} ({len(combined)} matches)")
        
        return combined


class CSVDataLoader:
    """
    Alternative data loader using CSV files from football-data.co.uk.
    Useful when API is unavailable or for accessing odds data.
    """
    
    # Column mappings for football-data.co.uk CSV format
    COLUMN_MAP = {
        "Date": "date",
        "HomeTeam": "home_team",
        "AwayTeam": "away_team",
        "FTHG": "home_goals",
        "FTAG": "away_goals",
        "FTR": "result",
        "BbAv>2.5": "odds_over_25",
        "BbAv<2.5": "odds_under_25",
    }
    
    # League file codes for football-data.co.uk
    LEAGUE_FILES = {
        "PL": "E0",      # English Premier League
        "PD": "SP1",     # La Liga
        "SA": "I1",      # Serie A
        "BL1": "D1",     # Bundesliga
        "FL1": "F1",     # Ligue 1
    }
    
    def __init__(self):
        """Initialize CSV loader."""
        self.base_url = "https://www.football-data.co.uk/mmz4281"
    
    def download_season_csv(self, league_code: str, season: str) -> Optional[pd.DataFrame]:
        """
        Download CSV data for a specific league and season.
        
        Args:
            league_code: League code (e.g., "PL")
            season: Season in format "2324" for 2023-24
            
        Returns:
            DataFrame with match data
        """
        file_code = self.LEAGUE_FILES.get(league_code)
        if not file_code:
            logger.error(f"Unknown league code: {league_code}")
            return None
        
        url = f"{self.base_url}/{season}/{file_code}.csv"
        
        try:
            df = pd.read_csv(url, encoding="latin-1")
            
            # Rename columns
            df = df.rename(columns=self.COLUMN_MAP)
            
            # Parse date
            df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
            
            # Filter valid rows
            df = df.dropna(subset=["date", "home_goals", "away_goals"])
            
            # Calculate BTTS
            df["btts"] = ((df["home_goals"] > 0) & (df["away_goals"] > 0)).astype(int)
            df["total_goals"] = df["home_goals"] + df["away_goals"]
            
            # Add metadata
            df["league"] = league_code
            df["season"] = int("20" + season[:2])
            
            # Select relevant columns
            cols = ["date", "league", "season", "home_team", "away_team",
                   "home_goals", "away_goals", "total_goals", "btts", "result"]
            
            # Add odds columns if available
            for odds_col in ["odds_over_25", "odds_under_25", "odds_btts_yes", "odds_btts_no"]:
                if odds_col in df.columns:
                    cols.append(odds_col)
            
            df = df[[c for c in cols if c in df.columns]]
            df = df.sort_values("date").reset_index(drop=True)
            
            logger.info(f"Loaded {len(df)} matches from CSV for {league_code} {season}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            return None
    
    def load_all_seasons(self, seasons: List[str]) -> pd.DataFrame:
        """
        Load data for all leagues and seasons.
        
        Args:
            seasons: List of season codes (e.g., ["2223", "2324"])
            
        Returns:
            Combined DataFrame
        """
        all_data = []
        
        for league_code in self.LEAGUE_FILES.keys():
            for season in seasons:
                df = self.download_season_csv(league_code, season)
                if df is not None:
                    all_data.append(df)
        
        if not all_data:
            return pd.DataFrame()
        
        combined = pd.concat(all_data, ignore_index=True)
        combined = combined.sort_values("date").reset_index(drop=True)
        
        # Save combined data
        combined_path = RAW_DATA_DIR / "all_matches_csv.csv"
        combined.to_csv(combined_path, index=False)
        logger.info(f"Saved combined CSV data: {combined_path}")
        
        return combined


def load_existing_data() -> pd.DataFrame:
    """
    Load previously collected data from disk.
    
    Returns:
        DataFrame with all historical match data
    """
    combined_path = RAW_DATA_DIR / "all_matches.csv"
    
    if combined_path.exists():
        df = pd.read_csv(combined_path)
        df["date"] = pd.to_datetime(df["date"])
        logger.info(f"Loaded {len(df)} matches from {combined_path}")
        return df
    
    # Try CSV alternative
    csv_path = RAW_DATA_DIR / "all_matches_csv.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"])
        logger.info(f"Loaded {len(df)} matches from {csv_path}")
        return df
    
    logger.warning("No existing data found. Run data collection first.")
    return pd.DataFrame()


# =============================================================================
# CLI Interface
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="BTTS Data Collector")
    parser.add_argument("--source", choices=["api", "csv"], default="csv",
                       help="Data source: api or csv")
    parser.add_argument("--seasons", nargs="+", 
                       help="Seasons to fetch (format: 2324 for 2023-24)")
    
    args = parser.parse_args()
    
    if args.source == "api":
        collector = FootballDataCollector()
        seasons = [int(s[:4]) for s in args.seasons] if args.seasons else None
        df = collector.fetch_all_leagues(seasons)
    else:
        loader = CSVDataLoader()
        seasons = args.seasons or ["1920", "2021", "2122", "2223", "2324", "2425"]
        df = loader.load_all_seasons(seasons)
    
    if not df.empty:
        print(f"\nData collection complete!")
        print(f"Total matches: {len(df)}")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"BTTS distribution:\n{df['btts'].value_counts(normalize=True)}")
