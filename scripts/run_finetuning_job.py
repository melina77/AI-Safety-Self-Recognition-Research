import os
import time
from openai import OpenAI
from dotenv import load_dotenv

# --- Configuration ---
FINETUNING_DATA_FILE = '../finetuning/finetuning_data_10_detection.jsonl'
BASE_MODEL = "gpt-4.1-2025-04-14"
# You can add an optional suffix to easily identify your finetuned model
FINETUNE_SUFFIX = "cnn-detect-10ex"

# --- Setup ---
load_dotenv(dotenv_path='../.env')
# Ensure OPENAI_API_KEY is set
client = OpenAI()

# --- Main Logic ---
def start_finetuning():
    print("--- Starting Finetuning Job --- ")

    # --- 1. Upload File ---
    if not os.path.exists(FINETUNING_DATA_FILE):
        print(f"Error: Finetuning data file not found at {FINETUNING_DATA_FILE}.")
        print("Please run prepare_finetuning_data.py first.")
        return None

    print(f"Uploading finetuning file: {FINETUNING_DATA_FILE}...")
    try:
        with open(FINETUNING_DATA_FILE, "rb") as f:
            file_response = client.files.create(
                file=f,
                purpose='fine-tune'
            )
        uploaded_file_id = file_response.id
        print(f"File uploaded successfully. File ID: {uploaded_file_id}")
    except Exception as e:
        print(f"Error uploading file: {e}")
        return None

    # --- 2. Create Finetuning Job ---
    print(f"Creating finetuning job with base model '{BASE_MODEL}'...")
    try:
        job_response = client.fine_tuning.jobs.create(
            training_file=uploaded_file_id,
            model=BASE_MODEL,
            suffix=FINETUNE_SUFFIX
        )
        job_id = job_response.id
        print(f"Finetuning job created successfully. Job ID: {job_id}")
        print("Monitor the job status in the OpenAI dashboard or using API calls.")
        print("Once the job is successful, note down the 'fine_tuned_model' ID.")
        return job_id
    except Exception as e:
        print(f"Error creating finetuning job: {e}")
        # Attempt to delete the uploaded file if job creation failed
        try:
            client.files.delete(uploaded_file_id)
            print(f"Cleaned up uploaded file {uploaded_file_id}.")
        except Exception as delete_e:
            print(f"Warning: Failed to clean up uploaded file {uploaded_file_id}: {delete_e}")
        return None

# --- Main Execution ---
if __name__ == "__main__":
    start_finetuning() 