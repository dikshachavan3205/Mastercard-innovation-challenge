import os
import random
import uuid
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# Set fixed random seed for reproducibility
random.seed(42)
np.random.seed(42)

# Define categories and their amount ranges (min_amount, max_amount) in INR
CATEGORY_RANGES = {
    "Grocery": (200.0, 4000.0),
    "Fuel": (500.0, 3000.0),
    "Dining": (100.0, 5000.0),
    "Electronics": (500.0, 60000.0),
    "Pharmacy": (50.0, 2000.0),
    "Utilities": (500.0, 8000.0),
    "Entertainment": (200.0, 5000.0),
    "Clothing": (500.0, 15000.0),
    "Travel": (1000.0, 50000.0),
    "Subscriptions": (99.0, 999.0),
}

CATEGORIES = list(CATEGORY_RANGES.keys())

def generate_data():
    num_users = 50
    num_days = 30
    start_date = datetime(2026, 7, 1)

    # 1. Generate User Profiles
    users = []
    for i in range(num_users):
        user_id = str(uuid.uuid4())
        avg_tx_per_day = np.random.uniform(0.5, 3.5)
        # Choose 3 to 6 favorite categories
        num_favs = random.randint(3, 6)
        fav_categories = random.sample(CATEGORIES, num_favs)
        users.append({
            "user_id": user_id,
            "avg_tx_per_day": avg_tx_per_day,
            "fav_categories": fav_categories
        })

    transactions = []

    # 2. Simulate transactions day by day
    for day_offset in range(num_days):
        current_day = start_date + timedelta(days=day_offset)
        
        for user in users:
            # Number of transactions for this user on this day follows Poisson distribution
            num_tx = np.random.poisson(user["avg_tx_per_day"])
            
            for _ in range(num_tx):
                # Choose category from user's favorite categories
                category = random.choice(user["fav_categories"])
                
                # Draw amount uniformly from category's range
                min_amt, max_amt = CATEGORY_RANGES[category]
                amount = round(np.random.uniform(min_amt, max_amt), 2)
                
                # Transaction hours cluster around 2 PM (14.00) using a Normal distribution,
                # standard deviation is 3 hours, clipped to 6 AM (6.00) - 11 PM (23.00)
                hour = np.random.normal(14.0, 3.0)
                hour = np.clip(hour, 6.0, 23.0)
                
                # Extract hours, minutes, seconds
                h = int(hour)
                remainder_minutes = (hour - h) * 60
                m = int(remainder_minutes)
                s = int((remainder_minutes - m) * 60)
                
                tx_time = current_day.replace(hour=h, minute=m, second=s)
                
                transactions.append({
                    "transaction_id": str(uuid.uuid4()),
                    "user_id": user["user_id"],
                    "timestamp": tx_time,
                    "merchant_category": category,
                    "amount": amount,
                    "label": "normal"
                })

    # 3. Create DataFrame and sort by timestamp
    df = pd.DataFrame(transactions)
    if not df.empty:
        df = df.sort_values(by="timestamp").reset_index(drop=True)
    
    # 4. Save to CSV
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "..", "data", "normal_transactions.csv")
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    # 5. Print summary statistics
    print("=== Transaction Generation Summary ===")
    print(f"Total Transactions Generated: {len(df)}")
    if not df.empty:
        print(f"Unique Users: {df['user_id'].nunique()}")
        print(f"Date Range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print("\nAmount Distribution Summary (INR):")
        print(df['amount'].describe())
        print("\nTransactions by Merchant Category:")
        print(df['merchant_category'].value_counts())
    print("=======================================")

if __name__ == "__main__":
    generate_data()
