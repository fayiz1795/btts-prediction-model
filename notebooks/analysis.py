"""
BTTS Prediction Model - Analysis Script

Exploratory data analysis and feature importance visualization.
Run this after training to understand model behavior.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "config"))

from config import FEATURES_DIR, VISUALIZATIONS_DIR, MODELS_DIR, MODEL_CONFIG


def load_data():
    """Load feature-engineered data."""
    path = FEATURES_DIR / "matches_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"No feature data at {path}. Run feature engineering first.")
    
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def plot_btts_distribution(df: pd.DataFrame):
    """Plot BTTS outcome distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Overall distribution
    ax1 = axes[0]
    counts = df["btts"].value_counts()
    colors = ["#ff6b6b", "#51cf66"]
    ax1.pie(counts, labels=["No BTTS", "BTTS"], autopct="%1.1f%%", colors=colors, startangle=90)
    ax1.set_title("Overall BTTS Distribution")
    
    # By league
    ax2 = axes[1]
    league_btts = df.groupby("league")["btts"].mean().sort_values(ascending=True)
    league_btts.plot(kind="barh", ax=ax2, color="steelblue")
    ax2.set_xlabel("BTTS Rate")
    ax2.set_title("BTTS Rate by League")
    ax2.axvline(x=df["btts"].mean(), color="red", linestyle="--", label=f"Avg: {df['btts'].mean():.2%}")
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / "btts_distribution.png", dpi=150)
    plt.close()
    print("✅ Saved: btts_distribution.png")


def plot_feature_correlations(df: pd.DataFrame):
    """Plot correlation heatmap for key features."""
    # Select numeric features related to BTTS
    feature_cols = [c for c in df.columns if any(x in c for x in 
                   ["btts", "goals", "scored", "conceded", "clean_sheet", "form"])]
    feature_cols = [c for c in feature_cols if c in df.select_dtypes(include=[np.number]).columns][:15]
    
    if len(feature_cols) < 2:
        print("⚠️ Not enough numeric features for correlation plot")
        return
    
    corr_matrix = df[feature_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap")
    
    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / "feature_correlations.png", dpi=150)
    plt.close()
    print("✅ Saved: feature_correlations.png")


def plot_feature_importance():
    """Plot feature importance from trained model."""
    import joblib
    
    model_path = MODELS_DIR / MODEL_CONFIG.model_filename
    if not model_path.exists():
        print("⚠️ No trained model found. Train a model first.")
        return
    
    model_data = joblib.load(model_path)
    model = model_data["model"]
    feature_names = model_data["feature_names"]
    
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        print("⚠️ Model doesn't support feature importance")
        return
    
    # Sort and get top 20
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=True).tail(20)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(importance_df)))
    ax.barh(importance_df["feature"], importance_df["importance"], color=colors)
    ax.set_xlabel("Importance Score")
    ax.set_title("Top 20 Most Important Features for BTTS Prediction")
    ax.grid(axis="x", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / "feature_importance.png", dpi=150)
    plt.close()
    print("✅ Saved: feature_importance.png")


def plot_seasonal_trends(df: pd.DataFrame):
    """Plot BTTS trends by month and season."""
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # By month
    ax1 = axes[0]
    monthly_btts = df.groupby("month")["btts"].mean()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax1.bar(range(1, 13), monthly_btts, color="steelblue")
    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(months, rotation=45)
    ax1.set_ylabel("BTTS Rate")
    ax1.set_title("BTTS Rate by Month")
    ax1.axhline(y=df["btts"].mean(), color="red", linestyle="--", label="Average")
    ax1.legend()
    
    # By season
    ax2 = axes[1]
    if "season" in df.columns:
        season_btts = df.groupby("season")["btts"].mean()
        season_btts.plot(kind="bar", ax=ax2, color="steelblue")
        ax2.set_xlabel("Season")
        ax2.set_ylabel("BTTS Rate")
        ax2.set_title("BTTS Rate by Season")
        ax2.tick_params(axis="x", rotation=45)
    
    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / "seasonal_trends.png", dpi=150)
    plt.close()
    print("✅ Saved: seasonal_trends.png")


def plot_goals_distribution(df: pd.DataFrame):
    """Plot goals distribution and BTTS relationship."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Total goals distribution
    ax1 = axes[0]
    df["total_goals"].value_counts().sort_index().plot(kind="bar", ax=ax1, color="steelblue")
    ax1.set_xlabel("Total Goals")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Total Goals Distribution")
    
    # BTTS rate by total goals
    ax2 = axes[1]
    goals_btts = df.groupby("total_goals")["btts"].mean()
    goals_btts.plot(kind="bar", ax=ax2, color="seagreen")
    ax2.set_xlabel("Total Goals")
    ax2.set_ylabel("BTTS Rate")
    ax2.set_title("BTTS Rate by Total Goals")
    ax2.axhline(y=df["btts"].mean(), color="red", linestyle="--")
    
    # Home vs Away goals scatter
    ax3 = axes[2]
    scatter_data = df.groupby(["home_goals", "away_goals"]).size().reset_index(name="count")
    scatter = ax3.scatter(scatter_data["home_goals"], scatter_data["away_goals"],
                         s=scatter_data["count"]*5, alpha=0.6, c="steelblue")
    ax3.set_xlabel("Home Goals")
    ax3.set_ylabel("Away Goals")
    ax3.set_title("Score Distribution")
    
    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / "goals_distribution.png", dpi=150)
    plt.close()
    print("✅ Saved: goals_distribution.png")


def generate_summary_stats(df: pd.DataFrame):
    """Generate summary statistics."""
    print("\n" + "="*60)
    print("BTTS DATA SUMMARY")
    print("="*60)
    
    print(f"\n📊 Dataset Overview:")
    print(f"   Total matches: {len(df):,}")
    print(f"   Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"   Leagues: {df['league'].nunique()}")
    print(f"   Teams: {df['home_team'].nunique()}")
    
    print(f"\n⚽ BTTS Statistics:")
    print(f"   Overall BTTS rate: {df['btts'].mean():.2%}")
    print(f"   BTTS Yes: {df['btts'].sum():,} matches")
    print(f"   BTTS No: {(~df['btts'].astype(bool)).sum():,} matches")
    
    print(f"\n🏟️ Goals Statistics:")
    print(f"   Avg goals per match: {df['total_goals'].mean():.2f}")
    print(f"   Avg home goals: {df['home_goals'].mean():.2f}")
    print(f"   Avg away goals: {df['away_goals'].mean():.2f}")
    
    print(f"\n🏆 BTTS Rate by League:")
    for league, rate in df.groupby("league")["btts"].mean().sort_values(ascending=False).items():
        print(f"   {league}: {rate:.2%}")
    
    print("\n" + "="*60)


def run_analysis():
    """Run full analysis."""
    print("🔍 Running BTTS Analysis...")
    
    # Load data
    df = load_data()
    
    # Generate stats
    generate_summary_stats(df)
    
    # Generate visualizations
    print("\n📈 Generating visualizations...")
    plot_btts_distribution(df)
    plot_feature_correlations(df)
    plot_feature_importance()
    plot_seasonal_trends(df)
    plot_goals_distribution(df)
    
    print(f"\n✅ All visualizations saved to: {VISUALIZATIONS_DIR}")


if __name__ == "__main__":
    run_analysis()
