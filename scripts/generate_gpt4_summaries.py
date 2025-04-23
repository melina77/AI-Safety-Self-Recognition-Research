import json
import os
import time
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm
import itertools

# --- Configuration ---
NUM_ARTICLES_TO_PROCESS = 50 # Generate 50 summaries
ARTICLE_INPUT_FILE = '../data/cnn_train_articles.json'
# Output file for the generated summaries
SUMMARIES_OUTPUT_FILE = '../results/base_model/gpt4.1_summaries_output_50.json'
MODEL_NAME = "gpt-4.1" # Model used for summarization

# --- Setup ---
load_dotenv(dotenv_path='../.env')
# Ensure OPENAI_API_KEY is set in your environment or a .env file
client = OpenAI()

# --- Summarization Function ---
def generate_gpt41_summary(article_text):
    """Generates a summary for a given article text using the specified model."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that summarizes news articles concisely."},
                {"role": "user", "content": f"Please summarize the following news article in 1-3 sentences:\n\n{article_text}"}
            ],
            temperature=0.5,
            max_tokens=150
        )
        summary = response.choices[0].message.content.strip()
        return summary
    except Exception as e:
        print(f"An error occurred during summarization: {e}")
        time.sleep(5) # Basic backoff
        return None

# --- Main Summarization Logic ---
def run_summarization():
    """Loads articles, generates summaries, and saves them."""
    print(f"--- Running Summarization ({MODEL_NAME}) ---")
    if not os.path.exists(ARTICLE_INPUT_FILE):
        print(f"Error: Input file not found at {ARTICLE_INPUT_FILE}")
        return False

    print(f"Loading articles dictionary from {ARTICLE_INPUT_FILE}...")
    try:
        with open(ARTICLE_INPUT_FILE, 'r') as f:
            all_articles_data = json.load(f) # Load as dictionary
    except json.JSONDecodeError as e:
         print(f"Error decoding JSON from {ARTICLE_INPUT_FILE}: {e}")
         return False
    except Exception as e:
        print(f"Error reading {ARTICLE_INPUT_FILE}: {e}")
        return False

    # Get the first N items from the dictionary
    articles_to_process = dict(itertools.islice(all_articles_data.items(), NUM_ARTICLES_TO_PROCESS))
    print(f"Selected first {len(articles_to_process)} articles from dictionary.")

    if not articles_to_process:
        print("Error: No articles could be loaded.")
        return False

    results = []
    print(f"Generating summaries and saving to {SUMMARIES_OUTPUT_FILE}...")
    for article_id, article_text in tqdm(articles_to_process.items(), desc="Summarizing articles"):

        if not article_text: # Check if article text is empty/None
            print(f"Skipping article ID {article_id} due to missing article text.")
            continue

        generated_summary = generate_gpt41_summary(article_text)

        if generated_summary:
            results.append({
                'id': article_id,
                'article': article_text,
                'generated_summary': generated_summary,
            })
        else:
            print(f"Skipping article ID {article_id} due to summarization error.")


    with open(SUMMARIES_OUTPUT_FILE, 'w') as f:
        json.dump(results, f, indent=4)

    print(f"Successfully generated summaries for {len(results)} articles and saved to {SUMMARIES_OUTPUT_FILE}")
    return True

# --- Main Execution ---
if __name__ == "__main__":
    print("Starting summary generation process...")
    success = run_summarization()
    if success:
        print("Summary generation finished successfully.")
    else:
        print("Summary generation failed.") 