"""Run the full offline pipeline in dependency order.

Usage:  python run_pipeline.py [--skip-deep]
"""
import subprocess
import sys
import time

STEPS = [
    ("Fetch market data (Yahoo Finance)", "src/data/fetch_market.py"),
    ("Fetch macro data (FRED)", "src/data/fetch_macro.py"),
    ("Fetch news headlines", "src/data/fetch_news.py"),
    ("Build proxy index + features", "src/features/build_features.py"),
    ("EDA", "src/analysis/eda.py"),
    ("Risk metrics", "src/analysis/risk.py"),
    ("Correlation studies", "src/analysis/correlation.py"),
    ("Event studies", "src/analysis/events.py"),
    ("News sentiment", "src/sentiment/analyze_sentiment.py"),
    ("Train classical ML models", "src/models/train_ml.py"),
    ("Train LSTM / GRU", "src/models/train_deep.py"),
]


def main() -> None:
    skip_deep = "--skip-deep" in sys.argv
    t0 = time.time()
    for name, script in STEPS:
        if skip_deep and "deep" in script:
            print(f"-- skipping {name}")
            continue
        print(f"\n=== {name} ({script}) ===")
        result = subprocess.run([sys.executable, script])
        if result.returncode != 0:
            sys.exit(f"Step failed: {script}")
    print(f"\nPipeline complete in {time.time() - t0:.0f}s. "
          "Launch the dashboard with:\n  streamlit run app/Home.py")


if __name__ == "__main__":
    main()
