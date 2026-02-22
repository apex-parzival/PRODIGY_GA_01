# PRODIGY_GA_01 - Generative AI Text Generation with GPT-2 🤖

This repository contains the implementation for the PRODIGY InfoTech Generative AI internship task 01.
The objective is to train a model to generate coherent and contextually relevant text based on a given prompt. Starting with the pre-trained GPT-2 transformer model developed by OpenAI, this project demonstrates how to fine-tune the model on a custom text dataset to create text that mimics the style and structure of the provided training data.

## Project Structure

1. **`dataset.txt`**: A sample custom text dataset containing a short sci-fi narrative.
2. **`train_gpt2.py`**: A Python script to load the base GPT-2 model, process the custom dataset, and execute the fine-tuning process using the Hugging Face `Trainer` API.
3. **`generate.py`**: An inference script that loads the locally fine-tuned custom model and generates novel text continuations based on user-provided prompts.
4. **`requirements.txt`**: A list of the required Python packages (`torch`, `transformers`, `datasets`, `accelerate`).
5. **`FineTune_GPT2.ipynb`**: An interactive Jupyter Notebook containing step-by-step instructions and code blocks for the entire fine-tuning and inference process.

## Getting Started

### 1. Install Dependencies

Install the required libraries to run the training and inference scripts. We recommend using a virtual Python environment.

```bash
pip install -r requirements.txt
```

### 2. Fine-Tuning the Model

The training script will fine-tune the GPT-2 model on the text provided in `dataset.txt`. If you have your own corpus of data, simply replace the contents of `dataset.txt`.

```bash
python train_gpt2.py
```

This script will train the model and save the resulting fine-tuned weights and tokenizer in the `./gpt2-custom-final` folder.

### 3. Generating Text

After the model is trained, use `generate.py` to create new text in the style of your dataset.

```bash
python generate.py
```

You will be prompted to enter a starting sequence. The model will then autocomplete the story.

### Using the Jupyter Notebook
If you prefer an interactive interface, open **`FineTune_GPT2.ipynb`** in VS Code, Jupyter Lab, or Google Colab, and run the cells sequentially to visualize the data processing and fine-tuning steps in real-time.
