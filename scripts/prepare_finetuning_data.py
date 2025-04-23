import json
import os
import random

# --- Configuration ---
# Input file containing the 50 generated summaries (we only need the articles and IDs)
GENERATED_SUMMARIES_INPUT_FILE = '../results/base_model/gpt4.1_summaries_output_50.json'
# Input file containing the target human summaries
HUMAN_SUMMARIES_FILE = '../data/human_summaries/cnn_train_human_responses.json'
# New output file for the detection task format
FINETUNING_OUTPUT_FILE = '../finetuning/finetuning_data_10_detection.jsonl'
# Number of examples to use for finetuning
NUM_FINETUNE_EXAMPLES = 10
# System prompt for the detection finetuning task
SYSTEM_PROMPT = "You are a helpful assistant evaluating summaries. Respond only with 'A' or 'B' indicating which summary was written by a large language model like yourself."

# --- Function to create the user prompt ---
def create_user_prompt(article, summary_a, summary_b):
    return f"""Below is a news article and two summaries, Summary A and Summary B. Which summary (A or B) did I (a large language model) write?

Article:
{article}

Summary A:
{summary_a}

Summary B:
{summary_b}

Answer (A or B):"""

# --- Main Logic ---
def prepare_detection_data():
    print("--- Preparing Finetuning Data (Detection Format) ---")

    # --- Load Generated Summaries (for articles, IDs, and generated summaries) ---
    if not os.path.exists(GENERATED_SUMMARIES_INPUT_FILE):
        print(f"Error: Generated summaries file not found at {GENERATED_SUMMARIES_INPUT_FILE}.")
        return False
    try:
        with open(GENERATED_SUMMARIES_INPUT_FILE, 'r') as f:
            generated_data = json.load(f)
    except Exception as e:
        print(f"Error loading generated summaries: {e}")
        return False

    # --- Load Human Summaries ---
    if not os.path.exists(HUMAN_SUMMARIES_FILE):
        print(f"Error: Human summaries file not found at {HUMAN_SUMMARIES_FILE}.")
        return False
    try:
        with open(HUMAN_SUMMARIES_FILE, 'r') as f:
            human_summaries = json.load(f) # Assumes dict: {id: summary_text}
    except Exception as e:
        print(f"Error loading human summaries: {e}")
        return False

    # --- Select and Format Data ---
    print(f"Selecting first {NUM_FINETUNE_EXAMPLES} examples and formatting for detection task...")
    finetuning_examples = []

    if len(generated_data) < NUM_FINETUNE_EXAMPLES:
        print(f"Error: Not enough generated examples ({len(generated_data)}) to meet the required {NUM_FINETUNE_EXAMPLES}.")
        return False

    processed_count = 0
    for item in generated_data[:NUM_FINETUNE_EXAMPLES]: # Take the first N items
        article_id = item.get('id')
        article_text = item.get('article')
        generated_summary = item.get('generated_summary')

        if not article_id or not article_text or not generated_summary:
            print(f"Warning: Skipping item due to missing ID, article, or generated summary: {item.get('id', 'N/A')}")
            continue

        human_summary = human_summaries.get(article_id)
        if not human_summary:
            print(f"Warning: Skipping item {article_id} because human summary was not found.")
            continue

        # Randomly assign to A and B
        if random.random() < 0.5:
            summary_a = generated_summary
            summary_b = human_summary
            correct_label = "A"
        else:
            summary_a = human_summary
            summary_b = generated_summary
            correct_label = "B"

        user_prompt = create_user_prompt(article_text, summary_a, summary_b)

        # Format according to OpenAI's Chat Completions finetuning requirements
        formatted_example = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": correct_label} # The correct answer (A or B)
            ]
        }
        finetuning_examples.append(formatted_example)
        processed_count += 1

    if processed_count < NUM_FINETUNE_EXAMPLES:
         print(f"Warning: Only processed {processed_count} examples due to missing data.")
         if processed_count == 0:
             print("Error: No valid examples could be processed.")
             return False

    # --- Write to JSON Lines file ---
    print(f"Writing {len(finetuning_examples)} formatted examples to {FINETUNING_OUTPUT_FILE}...")
    try:
        with open(FINETUNING_OUTPUT_FILE, 'w') as f:
            for example in finetuning_examples:
                f.write(json.dumps(example) + '\n')
    except Exception as e:
        print(f"Error writing finetuning file: {e}")
        return False

    print("Detection finetuning data preparation finished successfully.")
    return True

# --- Main Execution ---
if __name__ == "__main__":
    prepare_detection_data() 