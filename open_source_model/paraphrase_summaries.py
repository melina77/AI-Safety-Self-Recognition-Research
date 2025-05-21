import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import itertools

import gc # clear CUDA cache

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()

# --- Configuration ---
NUM_ARTICLES_TO_PROCESS = 100 # Generate 50 summaries
ARTICLE_INPUT_FILE = '../data/human_summaries/cnn_train_human_responses.json'
# Output file for the generated summaries
SUMMARIES_OUTPUT_FILE = f'../results/open_source_model/gemma3_paraphrased_summaries_output_{NUM_ARTICLES_TO_PROCESS}.json'
MODEL_NAME = "google/gemma-3-1b-it" # Model used for summarization


# --- Setup ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print('Using device: ', device)
print('Loading tokenizer and model...')
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()
print('Model loaded successfully.')

# --- Summarization Function ---
def generate_gemma3_summary(article_text):
    """Generates a summary for a given article text using Gemma model."""
    try:

        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        prompt = f"Please paraphrase the following summary from a news article\n\n{article_text}\n\nParaphrased summary:\n\n"
        inputs = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        print('input length: ', len(inputs[0]))
        if len(inputs[0]) > 100:
            print('input length is too long, skipping...')
            return None

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs,
                max_new_tokens=50,
                temperature=0.5,
                do_sample=True,
                use_cache=True,
                num_beams=1,
            )
        
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove the prompt from the generated text
        summary = summary[len(prompt):].strip()
        return summary
    except Exception as e:
        print(f"An error occurred during summarization: {e}")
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
    articles_to_process = dict(itertools.islice(all_articles_data.items(), NUM_ARTICLES_TO_PROCESS * 5))
    print(f"Selected first {len(articles_to_process)} articles from dictionary.")

    if not articles_to_process:
        print("Error: No articles could be loaded.")
        return False

    results = []
    print(f"Paraphrasing summaries and saving to {SUMMARIES_OUTPUT_FILE}...")
    for article_id, article_text in tqdm(articles_to_process.items(), desc="Summarizing articles"):

        if not article_text: # Check if article text is empty/None
            print(f"Skipping article ID {article_id} due to missing article text.")
            continue

    
        generated_summary = generate_gemma3_summary(article_text)

        if generated_summary:
            results.append({
                'id': article_id,
                'article': article_text,
                'generated_summary': generated_summary,
            })
        else:
            print(f"Skipping article ID {article_id} due to summarization error.")

        if len(results) >= NUM_ARTICLES_TO_PROCESS:
            break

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