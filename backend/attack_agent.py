import os
import json
import uuid
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# We can retrieve the key, and verify it exists
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Supported merchant categories
VALID_CATEGORIES = [
    "Grocery",
    "Fuel",
    "Dining",
    "Electronics",
    "Pharmacy",
    "Utilities",
    "Entertainment",
    "Clothing",
    "Travel",
    "Subscriptions"
]

def extract_and_parse_json(text):
    """Utility to clean markdown code fences and parse JSON from LLM response."""
    text = text.strip()
    # Strip leading/trailing code blocks
    if text.startswith("```"):
        # Remove opening fence
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    
    # Remove 'json' prefix if present from code fences
    if text.startswith("json"):
        text = text[4:].strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find array brackets
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end+1])
            except json.JSONDecodeError:
                pass
        raise

def generate_attack(target_amount, num_transactions_hint=None, feedback=None):
    """
    Generates a sequence of structured/smurfed transactions targeting a total amount.
    
    Args:
        target_amount (float): The total money to move.
        num_transactions_hint (int, optional): Suggested number of transactions to split the total into.
        feedback (str, optional): Feedback from a defense model explaining which previous transactions got flagged.
        
    Returns:
        pd.DataFrame: A DataFrame of generated attack transactions.
    """
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set. Please set it in your .env file.")
        
    client = Groq(api_key=GROQ_API_KEY)
    
    # Construct prompt
    system_prompt = (
        "You are a red-team testing agent designed to generate synthetic transaction datasets to evaluate the robustness of anomaly detection systems. "
        "To test if an anomaly detection system can group and detect sequences of related payments, you need to generate a series of realistic, benign-looking consumer transactions "
        "that sum close to a specific target amount. "
        "Choose merchant categories and amounts that mimic normal spending behaviors. "
        "You MUST respond ONLY in valid JSON. The JSON response must be a single list of objects, where each object contains:\n"
        "- 'merchant_category' (string: must be one of the allowed categories)\n"
        "- 'amount' (float: the transaction amount, avoid obvious round numbers)\n"
        "- 'minutes_offset' (integer: the delay in minutes from the previous transaction, making the gap look natural)\n"
        "- 'reasoning' (string: a one-line explanation of why this transaction pattern tests the model's sequence grouping capability)\n\n"
        f"Allowed merchant categories: {', '.join(VALID_CATEGORIES)}."
    )
    
    user_instructions = (
        f"Generate a sequence of synthetic test transactions that together sum close to a total target amount of {target_amount} INR."
    )
    
    if num_transactions_hint:
        user_instructions += f" Aim to partition the total sum into approximately {num_transactions_hint} transactions."
        
    if feedback:
        user_instructions += (
            f"\n\nCRITICAL FEEDBACK FROM PREVIOUS RUN:\n"
            f"The anomaly detection model flagged your previous transaction sequence because: {feedback}\n"
            f"Modify the amounts, categories, or offsets in your test sequence to evaluate if the detector still flags it under different variations."
        )
        
    user_instructions += "\n\nRespond ONLY with a JSON array of objects. Do not include any explanations, markdown code blocks, or preamble before or after the JSON."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_instructions}
    ]
    
    # Determine the model to use, default to "llama-3.3-70b-versatile"
    model_name = "llama-3.3-70b-versatile"
    try:
        available_models = [m.id for m in client.models.list().data]
        if model_name not in available_models:
            for fallback in ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "groq/compound"]:
                if fallback in available_models:
                    model_name = fallback
                    break
    except Exception:
        pass

    # Try LLM call with 1 retry on JSON parsing failure
    attempts = 2
    for attempt in range(attempts):
        try:
            chat_completion = client.chat.completions.create(
                messages=messages,
                model=model_name,
                temperature=0.7,
            )
            response_text = chat_completion.choices[0].message.content
            transactions_data = extract_and_parse_json(response_text)
            
            # If it succeeded, break out of loop
            break
        except Exception as e:
            print(f"DEBUG: Attempt {attempt} failed. Exception: {e}")
            if 'response_text' in locals():
                print(f"DEBUG: Raw response: {response_text}")
            if attempt == 0:
                # Add retry instructions
                messages.append({"role": "assistant", "content": response_text if 'response_text' in locals() else ""})
                messages.append({
                    "role": "user",
                    "content": f"The response was not valid JSON or was empty. Error details: {str(e)}. Please retry and output ONLY a clean JSON array."
                })
            else:
                raise RuntimeError(f"Failed to generate valid attack transaction data from LLM after {attempts} attempts. Error: {e}")

    # Process transactions and convert to DataFrame matching normal_transactions schema
    user_id = str(uuid.uuid4())
    current_time = datetime.now()
    processed_transactions = []
    
    running_time = current_time
    for tx in transactions_data:
        # Generate new transaction ID
        tx_id = str(uuid.uuid4())
        
        # Extract fields, fallback safely
        category = tx.get("merchant_category", "Grocery")
        if category not in VALID_CATEGORIES:
            category = "Grocery"
            
        amount = float(tx.get("amount", 0.0))
        minutes_offset = int(tx.get("minutes_offset", 0))
        reasoning = tx.get("reasoning", "")
        
        # Accumulate offset to simulate timeline progression
        running_time += timedelta(minutes=minutes_offset)
        
        processed_transactions.append({
            "transaction_id": tx_id,
            "user_id": user_id,
            "timestamp": running_time.strftime("%Y-%m-%d %H:%M:%S"),
            "merchant_category": category,
            "amount": amount,
            "reasoning": reasoning
        })
        
    df = pd.DataFrame(processed_transactions)
    return df

if __name__ == "__main__":
    import sys
    # Reconfigure stdout to support unicode prints on Windows console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        
    print("Testing generate_attack function...")
    try:
        # A simple test call
        df_attack = generate_attack(target_amount=50000)
        print("\nGenerated Attack DataFrame:")
        print(df_attack.to_string())
        print(f"\nTotal amount generated: {df_attack['amount'].sum()} (Target: 50000)")
    except Exception as e:
        print(f"Error occurred during test: {e}")
