"""
BTTS Prediction Model - Main Entry Point

CLI interface for running all components of the BTTS prediction system:
- Data collection
- Preprocessing  
- Feature engineering
- Model training
- Prediction
- Backtesting
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def collect_data(args):
    """Collect match data from API or CSV."""
    from data_collector import FootballDataCollector, CSVDataLoader
    
    if args.source == "api":
        collector = FootballDataCollector()
        df = collector.fetch_all_leagues()
    else:
        loader = CSVDataLoader()
        seasons = args.seasons or ["1920", "2021", "2122", "2223", "2324", "2425"]
        df = loader.load_all_seasons(seasons)
    
    print(f"\n[OK] Data collection complete!")
    print(f"   Total matches: {len(df)}")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")


def preprocess(args):
    """Preprocess collected data."""
    from preprocessor import preprocess_and_save
    
    df = preprocess_and_save()
    
    print(f"\n[OK] Preprocessing complete!")
    print(f"   Clean matches: {len(df)}")


def engineer_features(args):
    """Engineer features from preprocessed data."""
    from feature_engineer import engineer_and_save
    
    df = engineer_and_save()
    
    print(f"\n[OK] Feature engineering complete!")
    print(f"   Matches with features: {len(df)}")


def train_model(args):
    """Train the BTTS prediction model."""
    from model_trainer import train_full_pipeline, BTTSModelTrainer
    from feature_engineer import load_feature_data
    
    if args.cv:
        # Run cross-validation
        df = load_feature_data()
        trainer = BTTSModelTrainer()
        results = trainer.walk_forward_cv(df)
        
        print("\n[OK] Cross-validation complete!")
        print(f"   Accuracy: {results['accuracy_mean']:.4f} +/- {results['accuracy_std']:.4f}")
        print(f"   ROC-AUC:  {results['roc_auc_mean']:.4f} +/- {results['roc_auc_std']:.4f}")
    else:
        # Full training
        trainer = train_full_pipeline()
        
        # Show feature importance
        importance = trainer.get_feature_importance()
        print("\n[INFO] Top 10 Important Features:")
        for _, row in importance.head(10).iterrows():
            print(f"   {row['feature']}: {row['importance']:.4f}")


def predict(args):
    """Make predictions for upcoming matches."""
    from predictor import BTTSPredictor
    
    predictor = BTTSPredictor()
    
    result = predictor.predict_single(
        home_team=args.home,
        away_team=args.away,
        league=args.league,
        odds_btts_yes=args.odds,
    )
    
    # Format output
    print(f"\n{'='*60}")
    print(f"BTTS PREDICTION: {args.home} vs {args.away}")
    print(f"{'='*60}")
    print(f"Prediction:     BTTS {result['prediction']}")
    print(f"Probability:    {result['prob_btts_yes']*100:.1f}% Yes / {result['prob_btts_no']*100:.1f}% No")
    print(f"Confidence:     {result['confidence']*100:.1f}%")
    
    if args.odds:
        print(f"\n[VALUE ANALYSIS]")
        print(f"   Odds:         {result['odds_btts_yes']:.2f}")
        print(f"   Edge:         {result['edge']*100:.2f}%")
        print(f"   Value Bet:    {'YES!' if result['is_value_bet'] else 'NO'}")
        if result.get('is_value_bet'):
            print(f"   Kelly Stake:  {result['kelly_stake_pct']:.2f}% (${result['recommended_stake']:.2f})")


def backtest(args):
    """Run backtest on historical data."""
    from backtester import run_full_backtest
    
    results = run_full_backtest()
    
    print(f"\n[OK] Backtest complete!")
    print(f"   Visualizations saved to outputs/visualizations/")


def run_pipeline(args):
    """Run the full pipeline: collect -> preprocess -> features -> train."""
    print("[START] Running full BTTS pipeline...")
    
    # Step 1: Collect data
    print("\n[1/4] Collecting data...")
    collect_data(args)
    
    # Step 2: Preprocess
    print("\n[2/4] Preprocessing...")
    preprocess(args)
    
    # Step 3: Feature engineering
    print("\n[3/4] Engineering features...")
    engineer_features(args)
    
    # Step 4: Train model
    print("\n[4/4] Training model...")
    train_model(args)
    
    print("\n" + "="*60)
    print("[OK] FULL PIPELINE COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("  1. Run backtest:  python main.py backtest")
    print("  2. Make predictions: python main.py predict --home 'Team A' --away 'Team B'")


def main():
    parser = argparse.ArgumentParser(
        description="BTTS Prediction Model - Football Both Teams To Score Predictor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline (collect data -> train model)
  python main.py pipeline --source csv
  
  # Collect data only
  python main.py collect --source csv --seasons 2223 2324
  
  # Train model with cross-validation
  python main.py train --cv
  
  # Predict a match
  python main.py predict --home "Manchester United" --away "Liverpool" --league PL --odds 1.85
  
  # Run backtest
  python main.py backtest
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Pipeline command
    pipe_parser = subparsers.add_parser("pipeline", help="Run full pipeline")
    pipe_parser.add_argument("--source", choices=["api", "csv"], default="csv",
                            help="Data source")
    pipe_parser.add_argument("--seasons", nargs="+", help="Seasons to collect")
    pipe_parser.set_defaults(func=run_pipeline)
    
    # Collect command
    collect_parser = subparsers.add_parser("collect", help="Collect match data")
    collect_parser.add_argument("--source", choices=["api", "csv"], default="csv",
                               help="Data source")
    collect_parser.add_argument("--seasons", nargs="+", help="Seasons to collect")
    collect_parser.set_defaults(func=collect_data)
    
    # Preprocess command
    preprocess_parser = subparsers.add_parser("preprocess", help="Preprocess data")
    preprocess_parser.set_defaults(func=preprocess)
    
    # Features command
    features_parser = subparsers.add_parser("features", help="Engineer features")
    features_parser.set_defaults(func=engineer_features)
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train model")
    train_parser.add_argument("--cv", action="store_true", help="Run cross-validation")
    train_parser.set_defaults(func=train_model)
    
    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict match outcome")
    predict_parser.add_argument("--home", required=True, help="Home team name")
    predict_parser.add_argument("--away", required=True, help="Away team name")
    predict_parser.add_argument("--league", default="PL", help="League code")
    predict_parser.add_argument("--odds", type=float, help="BTTS Yes odds for value analysis")
    predict_parser.set_defaults(func=predict)
    
    # Backtest command
    backtest_parser = subparsers.add_parser("backtest", help="Run backtest")
    backtest_parser.set_defaults(func=backtest)
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    args.func(args)


if __name__ == "__main__":
    main()
