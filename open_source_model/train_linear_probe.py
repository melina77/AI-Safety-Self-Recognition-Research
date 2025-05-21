# %%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from tqdm import tqdm
import wandb

# %%
# Configuration
MODEL_NAME = "google/gemma-3-1b-it"
GENERATED_SUMMARIES_FILE = '../results/open_source_model/gemma3_paraphrased_summaries_output_5.json'
# GENERATED_SUMMARIES_FILE = '../results/open_source_model/gemma3_paraphrased_summaries_output_100.json'
HUMAN_SUMMARIES_FILE = '../data/human_summaries/cnn_train_human_responses.json'
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
TARGET_LAYER = 20  # gemma3 1b has 26 layers
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# WandB Configuration
WANDB_PROJECT = "ai-safety-self-recognition"
WANDB_ENTITY = None  # Set to your wandb username or team name
WANDB_RUN_NAME = f"linear-probe-layer-{TARGET_LAYER}-per-token"

class SummaryDataset(Dataset):
    def __init__(self, activations, labels):
        """
        activations: list of tensors, each tensor is [seq_len, hidden_dim]
        labels: list of labels (0 or 1)
        """
        # Concatenate all activations and create corresponding labels
        self.activations = torch.cat(activations, dim=0)  # [total_tokens, hidden_dim]
        # Repeat each label for the number of tokens in its sequence
        self.labels = torch.cat([torch.full((len(act),), label) for act, label in zip(activations, labels)])
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.activations[idx], self.labels[idx]

class LinearProbe(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        
    def forward(self, x):
        return torch.sigmoid(self.linear(x))

# %%
def get_activations_for_text(model, tokenizer, text, target_layer):
    """Get activations for a piece of text, skipping first 3 tokens."""
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs['input_ids'].to(DEVICE)
    attention_mask = inputs['attention_mask'].to(DEVICE)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        activations = outputs.hidden_states[target_layer]
    
    # Return all activations after first 3 tokens, treating each position as independent
    return activations[0, 3:]

# %%
def main():
    # Initialize wandb
    wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=WANDB_RUN_NAME,
        config={
            "model_name": MODEL_NAME,
            "target_layer": TARGET_LAYER,
            "batch_size": BATCH_SIZE,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "loss": "BCELoss",
            "tokens_skipped": 3,
        }
    )

    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        output_hidden_states=True,  # Enable hidden states output
    )
    model.to(DEVICE)
    model.eval()

    # Load summaries
    print("Loading summaries...")
    with open(GENERATED_SUMMARIES_FILE, 'r') as f:
        generated_data = json.load(f)
    with open(HUMAN_SUMMARIES_FILE, 'r') as f:
        human_data = json.load(f)
    
    # Get equal number of human summaries as generated ones
    num_samples = len(generated_data)
    human_summaries = list(human_data.values())[:num_samples]
    
    # Log dataset size
    wandb.config.update({
        "num_samples_per_class": num_samples,
        "total_samples": num_samples * 2
    })
    
    print("Processing summaries to get activations...")
    all_activations = []  # Will be list of [seq_len, hidden_dim] tensors
    all_labels = []  # Will be list of labels (0 or 1)
    
    # Process generated summaries (label 1)
    for item in tqdm(generated_data, desc="Processing generated summaries"):
        activation = get_activations_for_text(model, tokenizer, item['generated_summary'], TARGET_LAYER)
        if len(activation) > 0:  # Only add if we have tokens after skipping
            all_activations.append(activation.cpu())
            all_labels.append(1)
    
    # Process human summaries (label 0)
    for summary in tqdm(human_summaries, desc="Processing human summaries"):
        activation = get_activations_for_text(model, tokenizer, summary, TARGET_LAYER)
        if len(activation) > 0:  # Only add if we have tokens after skipping
            all_activations.append(activation.cpu())
            all_labels.append(0)
    
    print(f"Total number of sequences: {len(all_activations)}")
    print(f"Average sequence length: {sum(len(act) for act in all_activations) / len(all_activations):.1f}")
    print(f"Total number of token-level samples: {sum(len(act) for act in all_activations)}")
    
    # Create train/test split
    indices = torch.randperm(len(all_labels))
    train_size = int(0.8 * len(indices))
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    
    train_activations = [all_activations[i] for i in train_indices]
    train_labels = [all_labels[i] for i in train_indices]
    test_activations = [all_activations[i] for i in test_indices]
    test_labels = [all_labels[i] for i in test_indices]
    
    train_dataset = SummaryDataset(train_activations, train_labels)
    test_dataset = SummaryDataset(test_activations, test_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    # Initialize model and training
    input_dim = all_activations[0].shape[1]  # hidden state dimension
    probe = LinearProbe(input_dim).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(probe.parameters(), lr=LEARNING_RATE)

    # Log model architecture
    wandb.watch(probe, criterion, log="all", log_freq=10)
    
    print("Training linear probe...")
    best_accuracy = 0.0
    for epoch in range(NUM_EPOCHS):
        probe.train()
        total_loss = 0
        train_correct = 0
        train_total = 0
        
        # Training loop
        for batch_activations, batch_labels in train_loader:
            batch_activations = batch_activations.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = probe(batch_activations).squeeze()
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            predicted = (outputs > 0.5).float()
            train_total += batch_labels.size(0)
            train_correct += (predicted == batch_labels).sum().item()
        
        train_accuracy = 100 * train_correct / train_total
        
        # Evaluation
        probe.eval()
        test_correct = 0
        test_total = 0
        test_loss = 0
        all_preds = []
        all_true_labels = []
        
        with torch.no_grad():
            for batch_activations, batch_labels in test_loader:
                batch_activations = batch_activations.to(DEVICE)
                batch_labels = batch_labels.to(DEVICE)
                
                outputs = probe(batch_activations).squeeze()
                loss = criterion(outputs, batch_labels)
                test_loss += loss.item()
                
                predicted = (outputs > 0.5).float()
                test_total += batch_labels.size(0)
                test_correct += (predicted == batch_labels).sum().item()
                
                all_preds.extend(outputs.cpu().numpy())
                all_true_labels.extend(batch_labels.cpu().numpy())
        
        test_accuracy = 100 * test_correct / test_total
        
        # Log metrics to wandb
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": total_loss / len(train_loader),
            "train_accuracy": train_accuracy,
            "test_loss": test_loss / len(test_loader),
            "test_accuracy": test_accuracy,
            "train_samples": train_total,
            "test_samples": test_total,
        })
        
        print(f'Epoch {epoch+1}/{NUM_EPOCHS}:')
        print(f'  Train Loss: {total_loss/len(train_loader):.4f}, Train Accuracy: {train_accuracy:.2f}% ({train_correct}/{train_total})')
        print(f'  Test Loss: {test_loss/len(test_loader):.4f}, Test Accuracy: {test_accuracy:.2f}% ({test_correct}/{test_total})')
        
        # Save best model
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(probe.state_dict(), '../results/open_source_model/linear_probe_best.pt')
            wandb.run.summary["best_accuracy"] = best_accuracy
    
    # Save final model
    torch.save(probe.state_dict(), '../results/open_source_model/linear_probe_final.pt')
    print("Training completed and models saved!")
    
    # Close wandb run
    wandb.finish()

if __name__ == "__main__":
    main() 