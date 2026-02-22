import torch
from transformers import pipeline

def generate_text(prompt, model_path="./gpt2-custom-final", max_length=100):
    print(f"Loading custom fine-tuned model from: {model_path} ...")
    try:
        # Create a text generation pipeline using the saved fine-tuned model
        generator = pipeline("text-generation", model=model_path, tokenizer=model_path)
    except Exception as e:
        print(f"Error loading fine-tuned model: {e}")
        print("Falling back to the default pretrained gpt2 model.")
        generator = pipeline("text-generation", model="gpt2")

    # Generate text
    print("\nGenerating...")
    outputs = generator(
        prompt,
        max_length=max_length,
        num_return_sequences=1,
        no_repeat_ngram_size=2,   # Prevent text from looping sentences
        do_sample=True,           # Enable dynamic sampling
        top_k=50,                 # Keep to top 50 most likely next words
        top_p=0.95,               # Use nucleus sampling
        temperature=0.7,          # Controls creativity (higher = more random)
        truncation=True
    )
    
    # Output the result
    return outputs[0]['generated_text']

if __name__ == "__main__":
    print("=== Custom GPT-2 Text Generation ===")
    user_prompt = input("Enter a starting prompt: ")
    
    if not user_prompt.strip():
        user_prompt = "When the dark shadow appeared"
        print(f"No prompt entered. Using default prompt: '{user_prompt}'")
        
    result = generate_text(user_prompt)
    
    print("\n" + "="*40)
    print("OUTPUT:")
    print("="*40)
    print(result)
