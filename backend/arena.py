import os
import json
import pandas as pd
from datetime import datetime
from attack_agent import generate_attack
from defense_model import score_transactions, load_saved_model

def run_battle(target_amount, num_rounds=5):
    """
    Runs an adversarial battle loop between the attack agent and the defense model.
    
    Args:
        target_amount (float): The total money the attack agent tries to move.
        num_rounds (int): The number of rounds to play.
        
    Returns:
        dict: The battle results and round-by-round summary.
    """
    print(f"=== Starting Adversarial Battle: Target Amount = {target_amount} over {num_rounds} rounds ===")
    
    # Load model to retrieve threshold for reporting/feedback
    try:
        meta = load_saved_model()
        threshold = meta.get('threshold', 0.5)
        print(f"Defense Model Loaded. Anomaly Score Threshold: {threshold:.5f}")
    except Exception as e:
        print(f"Warning: Could not load saved model metadata. Using default threshold. Error: {e}")
        threshold = 0.5
        
    rounds_data = []
    summary_chart = []
    
    feedback_summary = None
    
    for r in range(1, num_rounds + 1):
        print(f"\n--- Round {r} ---")
        
        # 1 & 4. Call generate_attack with feedback if applicable
        if r == 1:
            print("Generating attack with NO feedback...")
            df_attack = generate_attack(target_amount=target_amount)
        else:
            print("Generating attack WITH feedback from previous round...")
            df_attack = generate_attack(target_amount=target_amount, feedback=feedback_summary)
            
        print(f"Attack agent generated {len(df_attack)} transactions totaling {df_attack['amount'].sum():.2f} INR.")
        
        # 2. Score using defense model
        df_scored = score_transactions(df_attack)
        
        # Calculate stats
        total_tx = len(df_scored)
        flagged_tx = int(df_scored['flagged'].sum())
        detection_rate = flagged_tx / total_tx if total_tx > 0 else 0.0
        
        print(f"Defense Model Results: {flagged_tx} out of {total_tx} transactions flagged.")
        print(f"Detection Rate: {detection_rate * 100:.2f}%")
        
        # 3. Build a feedback summary for next round
        flagged_df = df_scored[df_scored['flagged']]
        if not flagged_df.empty:
            feedback_lines = []
            for idx, row in flagged_df.iterrows():
                feedback_lines.append(
                    f"- Category: {row['merchant_category']}, Amount: {row['amount']:.2f} INR, "
                    f"Anomaly Score: {row['anomaly_score']:.5f} (Threshold: {threshold:.5f}), "
                    f"Reasoning provided: {row.get('reasoning', 'None')}"
                )
            feedback_summary = (
                f"The defense model flagged {len(flagged_df)} of your transactions:\n"
                + "\n".join(feedback_lines)
                + "\nAdjust your transaction sizes, categories, and spacing in minutes_offset to avoid these anomaly features."
            )
        else:
            feedback_summary = (
                "None of your transactions were flagged in the last round! However, to check robustness, "
                "try generating a slightly different pattern of transactions to see if they can still pass."
            )
            
        # Convert DataFrame to JSON serializable dictionary format
        # Make sure timestamp is serialized as string
        df_scored_serializable = df_scored.copy()
        df_scored_serializable['timestamp'] = df_scored_serializable['timestamp'].astype(str)
        tx_list = df_scored_serializable.to_dict(orient="records")
        
        rounds_data.append({
            "round_number": r,
            "detection_rate": detection_rate,
            "total_transactions": total_tx,
            "flagged_transactions": flagged_tx,
            "transactions": tx_list,
            "feedback_provided": feedback_summary
        })
        
        summary_chart.append({
            "round": r,
            "detection_rate": detection_rate
        })
        
        # 5. Save results to data/battle_results.json after each round
        battle_results = {
            "target_amount": target_amount,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rounds": rounds_data,
            "summary": summary_chart
        }
        
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        results_dir = os.path.join(backend_dir, "..", "data")
        os.makedirs(results_dir, exist_ok=True)
        results_file = os.path.join(results_dir, "battle_results.json")
        
        with open(results_file, "w") as f:
            json.dump(battle_results, f, indent=4)
            
        print(f"Round {r} results saved to {results_file}")
        
    return battle_results

if __name__ == "__main__":
    import sys
    # Reconfigure stdout to support unicode prints on Windows console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        
    print("Running Adversarial Battle Test...")
    try:
        results = run_battle(target_amount=50000, num_rounds=5)
        
        print("\n=== Battle Detection Rate Trend ===")
        for s in results["summary"]:
            print(f"Round {s['round']}: Detection Rate = {s['detection_rate'] * 100:.2f}%")
        print("===================================")
    except Exception as e:
        print(f"Error occurred during battle run: {e}")
