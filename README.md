# BTTS Prediction Model

A machine learning system to predict "Both Teams To Score" outcomes for football matches in the top 5 European leagues.

## Features

- **Data Collection**: Fetches historical match data from football-data.org API or CSV files
- **Feature Engineering**: 40+ predictive features with time-series safety (no lookahead bias)
- **Model Training**: XGBoost classifier with walk-forward cross-validation
- **Value Betting**: Identifies betting opportunities with positive expected value
- **Backtesting**: Simulates historical performance with flat and Kelly staking

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Full Pipeline

```bash
python main.py pipeline --source csv
```

This will:
1. Download historical match data (2019-2025)
2. Preprocess and clean the data
3. Engineer predictive features
4. Train an XGBoost model

### 3. Make Predictions

```bash
python main.py predict --home "Manchester United" --away "Liverpool" --league PL --odds 1.85
```

### 4. Run Backtest

```bash
python main.py backtest
```

## Project Structure

```
BTTS pro/
├── config/
│   └── config.py           # Configuration settings
├── data/
│   ├── raw/                # Downloaded data
│   ├── processed/          # Cleaned data
│   └── features/           # Feature-engineered data
├── src/
│   ├── data_collector.py   # API/CSV data fetching
│   ├── preprocessor.py     # Data cleaning
│   ├── feature_engineer.py # Feature creation
│   ├── model_trainer.py    # XGBoost training
│   ├── evaluator.py        # Metrics calculation
│   ├── predictor.py        # Match predictions
│   └── backtester.py       # Historical simulation
├── notebooks/
│   └── analysis.py         # EDA and visualizations
├── models/                  # Saved model files
├── outputs/visualizations/  # Charts and plots
├── main.py                  # CLI entry point
└── requirements.txt
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `python main.py pipeline` | Run full data→train pipeline |
| `python main.py collect` | Download match data only |
| `python main.py preprocess` | Clean raw data |
| `python main.py features` | Engineer features |
| `python main.py train` | Train model |
| `python main.py train --cv` | Run cross-validation |
| `python main.py predict --home X --away Y` | Predict a match |
| `python main.py backtest` | Run historical backtest |

## Key Features Engineered

- **Team Performance**: Goals scored/conceded, BTTS rate, clean sheet %
- **Form Indicators**: Points per game, win streaks, home/away splits
- **Head-to-Head**: Historical BTTS rate, average goals in meetings
- **Contextual**: Rest days, league BTTS baseline, scoring probabilities

## Configuration

Edit `config/config.py` to customize:

- API credentials
- Feature window sizes (default: 5 and 10 games)
- Model hyperparameters
- Betting thresholds (minimum edge, Kelly fraction)
- Bankroll settings

## Adding xG Features (Future)

When you have access to xG data:

```python
from config import enable_xg_features

# Enable xG features from your data source
enable_xg_features(data_source="fbref")
```

## Evaluation Metrics

The model is evaluated on:

- **ML Metrics**: Accuracy, Precision, Recall, F1, ROC-AUC
- **Calibration**: Brier score, calibration plots
- **Betting**: ROI, Profit/Loss, Sharpe ratio, Max drawdown

## League Codes

| League | Code |
|--------|------|
| English Premier League | PL |
| La Liga | PD |
| Serie A | SA |
| Bundesliga | BL1 |
| Ligue 1 | FL1 |

## Example Output

```
======================================
BTTS PREDICTION: Man United vs Liverpool
======================================
Prediction:     BTTS Yes
Probability:    68.2% Yes / 31.8% No
Confidence:     68.2%

💰 Value Analysis:
   Odds:         1.85
   Edge:         14.1%
   Value Bet:    ✅ YES
   Kelly Stake:  3.52% ($35.20)
```

## License

MIT License - Free to use and modify.
