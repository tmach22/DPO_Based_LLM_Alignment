import os
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOTrainer, DPOConfig

# --- CONFIGURATION ---
PROJECT_ROOT = "/data/nas-gpu/wang/tmach007/RL_Project/"
DATA_ROOT = "/data/nas-gpu/wang/tmach007/RL_Project/Aashish_RL_Data/"
SFT_ADAPTER_PATH = os.path.join(DATA_ROOT, "Inputs", "SFT_agent_final")
DATA_FILE = os.path.join(DATA_ROOT, "Outputs", "dpo_dataset.jsonl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "DPO_Outputs", "DPO_agent_final")
BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"

def train():
    print(f">>> INITIALIZING DPO TRAINING (Consistent 4-bit QA-LoRA Setup)")
    
    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" 

    # 2. Load Dataset
    dataset = load_dataset("json", data_files=DATA_FILE, split="train")
    print(f">>> Loaded {len(dataset)} preference pairs.")

    # 3. Load Base Model (Consistent 4-bit Config)
    # This matches the "QA-LoRA" intent found in your config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    
    # 4. Merge Phase 1 (SFT) Adapter
    # We suppress the warning because we verified 'qalora_group_size' exists, 
    # meaning this merge is intended by design.
    print(f">>> Merging Phase 1 Adapter from {SFT_ADAPTER_PATH}...")
    model = PeftModel.from_pretrained(model, SFT_ADAPTER_PATH)
    model = model.merge_and_unload() 
    
    # 5. Configure Phase 2 (DPO) Adapter
    # We use standard LoRA settings for the DPO phase
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 6. DPO Hyperparameters
    training_args = DPOConfig(
        output_dir=OUTPUT_DIR,
        beta=0.1,
        learning_rate=5e-7,         
        max_length=4096,           
        max_prompt_length=2048,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8, 
        num_train_epochs=1,        
        logging_steps=10,
        save_strategy="steps",
        save_steps=100,
        bf16=True,                  
        remove_unused_columns=False,
        run_name="eto_dpo_run"
    )

    # 7. Initialize Trainer
    trainer = DPOTrainer(
        model=model,
        ref_model=None, 
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer, # Updated API call
        peft_config=peft_config,
    )

    # 8. Train & Save
    print(">>> Starting Training...")
    trainer.train()
    
    print(f">>> Saving DPO agent to {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    train()