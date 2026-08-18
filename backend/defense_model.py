import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "defense_model.pkl")

# Global variables for caching
_model_cache = None

def load_saved_model():
    """Loads the model metadata from disk if not cached."""
    global _model_cache
    if _model_cache is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. Please run the training script first."
            )
        with open(MODEL_PATH, 'rb') as f:
            _model_cache = pickle.load(f)
    return _model_cache


def engineer_features(df, user_hist_avg, features):
    """Engineers the features required for anomaly detection."""
    df_scored = df.copy()
    df_scored['timestamp'] = pd.to_datetime(df_scored['timestamp'])
    
    # Save original index to restore order later
    df_scored['original_index'] = df_scored.index
    
    # Sort by user and time to compute rolling/sequence features
    df_scored = df_scored.sort_values(by=['user_id', 'timestamp'])
    
    # Rolling 24h count and sum
    df_temp = df_scored.set_index('timestamp')
    df_scored['rolling_count_24h'] = df_temp.groupby('user_id')['amount'].rolling('24h', closed='both').count().values
    df_scored['rolling_sum_24h'] = df_temp.groupby('user_id')['amount'].rolling('24h', closed='both').sum().values
    
    # Time since prev transaction in minutes
    df_scored['prev_timestamp'] = df_scored.groupby('user_id')['timestamp'].shift(1)
    df_scored['time_since_prev_min'] = (df_scored['timestamp'] - df_scored['prev_timestamp']).dt.total_seconds() / 60.0
    df_scored['time_since_prev_min'] = df_scored['time_since_prev_min'].fillna(1440.0)  # default to 24h
    
    # Deviation from historical average
    # Global average fallback if user has no history
    global_avg = sum(user_hist_avg.values()) / len(user_hist_avg) if user_hist_avg else 0.0
    user_avgs = df_scored['user_id'].map(user_hist_avg).fillna(global_avg)
    df_scored['amount_dev_hist_avg'] = df_scored['amount'] - user_avgs
    
    # Roundness and thresholds (e.g. 10000, 50000)
    df_scored['is_just_under_10k'] = ((df_scored['amount'] >= 9500) & (df_scored['amount'] < 10000)).astype(float)
    df_scored['is_just_under_50k'] = ((df_scored['amount'] >= 48000) & (df_scored['amount'] < 50000)).astype(float)
    df_scored['is_round_amount'] = (df_scored['amount'] % 100 == 0).astype(float)
    
    # Reorder back to original and clean helper columns
    df_scored = df_scored.sort_values(by='original_index')
    df_scored.index = df_scored['original_index']
    df_scored = df_scored.drop(columns=['original_index', 'prev_timestamp'])
    
    return df_scored


def score_transactions(df):
    """Scores a DataFrame of transactions using the saved Isolation Forest model.
    
    Returns:
        DataFrame: The input DataFrame with 'anomaly_score' and 'flagged' columns added.
    """
    meta = load_saved_model()
    clf = meta['model']
    user_hist_avg = meta['user_hist_avg']
    features = meta['features']
    threshold = meta['threshold']
    
    # Engineer features
    df_features = engineer_features(df, user_hist_avg, features)
    
    # Predict anomaly scores
    X = df_features[features]
    scores = -clf.score_samples(X)
    
    df_result = df.copy()
    df_result['anomaly_score'] = scores
    df_result['flagged'] = scores >= threshold
    
    return df_result


def train_model():
    """Trains the Isolation Forest model on the baseline normal transactions."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "data", "normal_transactions.csv")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Baseline normal transactions not found at {data_path}")
        
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Pre-calculate historical averages over training set
    user_hist_avg = df.groupby('user_id')['amount'].mean().to_dict()
    
    features = [
        'amount',
        'rolling_count_24h',
        'rolling_sum_24h',
        'time_since_prev_min',
        'amount_dev_hist_avg',
        'is_just_under_10k',
        'is_just_under_50k',
        'is_round_amount'
    ]
    
    # Engineer features for training
    df_features = engineer_features(df, user_hist_avg, features)
    X = df_features[features]
    
    # Train Isolation Forest
    # Contamination set to 0.01 to flag 1% as anomalies
    clf = IsolationForest(random_state=42, contamination=0.01)
    clf.fit(X)
    
    # Find anomaly score threshold separating the top 1%
    scores = -clf.score_samples(X)
    threshold = np.percentile(scores, 99.0)
    
    print("=== Training completed successfully ===")
    print(f"Total training samples: {len(df)}")
    print(f"Anomaly score threshold (99th percentile): {threshold:.5f}")
    
    # Save the model
    models_dir = os.path.dirname(MODEL_PATH)
    os.makedirs(models_dir, exist_ok=True)
    
    meta = {
        'model': clf,
        'user_hist_avg': user_hist_avg,
        'features': features,
        'threshold': threshold
    }
    
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(meta, f)
        
    print(f"Model and metadata saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
    
    # Sanity check: score training data
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "..", "data", "normal_transactions.csv")
    df = pd.read_csv(data_path)
    
    scored_df = score_transactions(df)
    
    print("\n=== Sanity Check on Training Data ===")
    total_flagged = scored_df['flagged'].sum()
    print(f"Total Transactions: {len(scored_df)}")
    print(f"Flagged Transactions: {total_flagged} ({total_flagged / len(scored_df) * 100:.2f}%)")
    print(f"Max Anomaly Score: {scored_df['anomaly_score'].max():.5f}")
    print(f"Min Anomaly Score: {scored_df['anomaly_score'].min():.5f}")
    print(f"Mean Anomaly Score: {scored_df['anomaly_score'].mean():.5f}")
    print("\nTop 5 Most Suspicious Normal Transactions:")
    print(scored_df.sort_values(by='anomaly_score', ascending=False)[['timestamp', 'amount', 'anomaly_score', 'flagged']].head(5))
