import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import load_dataset
import os

def main():
    print("Preparing to fine-tune GPT-2...")

    # 1. Load the tokenizer and model
    model_name = "gpt2"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    # GPT-2 does not have a padding token by default, we use the EOS token
    tokenizer.pad_token = tokenizer.eos_token
    
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    # 2. Load the custom dataset
    dataset_file = "dataset.txt"
    if not os.path.exists(dataset_file):
        print(f"Error: {dataset_file} not found. Please create it or provide a valid text dataset.")
        return

    dataset = load_dataset("text", data_files={"train": dataset_file})
    
    # 3. Tokenize the dataset
    def tokenize_function(examples):
        # We truncate texts that are too long to max_length (e.g., 128 tokens)
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)
    
    print("Tokenizing the text data...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    # 4. Prepare data collator
    # The data collator will format our batches during the training process
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False, # MLM (Masked Language Modeling) is for BERT. GPT uses Causal Language Modeling.
    )
    
    # 5. Set up Training Arguments
    # These parameters determine how the model is trained
    training_args = TrainingArguments(
        output_dir="./gpt2-custom",
        num_train_epochs=10,             # Number of training epochs (increase for real scenarios)
        per_device_train_batch_size=4,   # Batch size 
        save_steps=500,                  # Save checkpoint every 500 steps
        save_total_limit=2,              # Keep only the 2 most recent checkpoints
        prediction_loss_only=True,
        logging_steps=5,                 # Log training metrics every 5 steps
        report_to="none"                 # Disable wandb or third party loggers for this demo
    )
    
    # 6. Initialize the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_datasets["train"],
    )
    
    # 7. Start Training
    print("Starting the fine-tuning process. This might take a few minutes depending on your hardware...")
    trainer.train()
    
    # 8. Save the final model
    output_dir = "./gpt2-custom-final"
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Fine-tuning complete! Model saved to {output_dir}")

if __name__ == "__main__":
    main()
