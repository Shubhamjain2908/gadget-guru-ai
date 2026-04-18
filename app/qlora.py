#
# Hands-On QLoRA: Building a Python Code Assistant
#
# In this script, we combine everything we've learned:
# 1. Quantization: We'll load a powerful model in 4-bit.
# 2. LoRA: We'll use PEFT to train a small adapter.
# 3. A Real Dataset: We'll use a proper dataset to teach the model a real skill.
#
# The result is a model fine-tuned with QLoRA to act as a Python programming assistant.
#
# Environment: This script is designed to run in a Google Colab notebook
# with a T4 GPU enabled.
#

# Step 1: Install necessary libraries
# -----------------------------------
# !pip install -q transformers peft bitsandbytes datasets accelerate trl

# Step 2: Import all the required modules
# ---------------------------------------
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

# Step 3: Load a More Powerful Model and Tokenizer with QLoRA
# -----------------------------------------------------------
# We're switching to a larger, more capable model. 'Mistral-7B' is an excellent choice.
# This is where QLoRA shines - fine-tuning a 7-billion parameter model on a single GPU!
model_id = "EleutherAI/gpt-neo-1.3B"

# Define the quantization configuration for 4-bit loading (this is the "Q" in QLoRA).
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# Load the model with our 4-bit quantization config.
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto",
)

# Load the tokenizer.
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Step 4: Prepare the LoRA Configuration
# --------------------------------------
# The LoRA config is the same in principle, defining our "magic notebook".
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    # Target modules can be model-specific.
    # For Mistral, these are good defaults.
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

# Step 5: Load a High-Quality Dataset
# -----------------------------------
# We'll use the "CodeAlpaca" dataset, which is a great collection of
# instruction-response pairs for coding tasks.
dataset_name = "HuggingFaceH4/CodeAlpaca_20K"
dataset = load_dataset(dataset_name, split="train")

# Let's just use a smaller portion for this demo to keep training fast.
# In a real project, you'd use much more data.
dataset = dataset.shuffle(seed=42).select(range(1000)) # Using 1000 examples

# Step 6: Set Up the Trainer with SFTConfig
# -----------------------------------------
# We configure our training using SFTConfig.
training_args = SFTConfig(
    output_dir="./python_assistant_model",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4, # Accumulate gradients to simulate a larger batch size
    num_train_epochs=1, # One epoch is often enough for a good dataset
    learning_rate=2e-4,
    logging_steps=25,
    fp16=True,
    dataset_text_field="prompt", # The field in the dataset that contains the full prompt
    packing=False,
    completion_only_loss=False,
)

# We need a formatting function to structure the data correctly.
def formatting_prompts_func(example):
    output_texts = []
    for i in range(len(example['prompt'])):
        text = f"### Instruction: {example['prompt'][i]}\n### Response: {example['completion'][i]}"
        output_texts.append(text)
    return output_texts

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    args=training_args,
    # Pass the formatting function here
    formatting_func=formatting_prompts_func,
)

# Step 7: Train the Model!
# ------------------------
print("Starting the QLoRA fine-tuning for our Python Assistant...")
trainer.train()
print("Training complete!")

# Step 8: Test the Fine-Tuned Model
# ---------------------------------
# Let's give it a Python function and ask for an explanation.
prompt = """### Instruction:
Explain the following Python code.

def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b

### Response:
"""
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
output = model.generate(**inputs, max_new_tokens=150)
response_text = tokenizer.decode(output[0], skip_special_tokens=True)

print("\n--- PYTHON ASSISTANT INFERENCE ---")
print(response_text)

