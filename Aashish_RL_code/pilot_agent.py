import os
import torch
import textworld
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# --- CONFIGURATION ---
DATA_ROOT = "/data/SalmanAsif/AashishRaheja/RL_Data/Inputs"
GAME_PATH = os.path.join(DATA_ROOT, "games", "game_0.ulx")
ADAPTER_PATH = os.path.join(DATA_ROOT, "SFT_agent_final")
MAX_STEPS = 5  # We only run 5 steps for the pilot

def print_box(title, content):
    print(f"\n{'-'*60}\n{title}\n{'-'*60}\n{content}")

def load_agent():
    print(">>> LOADING MODEL (This may take a minute)...")
    
    # 1. Config for 4-bit loading (Crucial for 2080 Ti)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 2. Load the Base Model (Mistral) from Internet
    # We load it onto the GPU automatically with device_map="auto"
    base_model = AutoModelForCausalLM.from_pretrained(
        "mistralai/Mistral-7B-Instruct-v0.2",
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 3. Load the Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "mistralai/Mistral-7B-Instruct-v0.2", 
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    # 4. Attach the SFT LoRA Adapters
    print(f">>> ATTACHING ADAPTERS FROM: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    
    return model, tokenizer

def build_prompt(observation):
    # EXACT FORMAT from sft_data.jsonl
    # [INST] You are playing a text game. Output only the next action.\n\nObservation:\n{obs} [/INST]
    
    system_msg = "You are playing a text game. Output only the next action."
    prompt = f"[INST] {system_msg}\n\nObservation:\n{observation} [/INST]"
    return prompt

def run_pilot():
    # 1. Initialize
    model, tokenizer = load_agent()
    env = textworld.start(GAME_PATH)
    game_state = env.reset()
    
    # --- FIX: Use dot notation instead of brackets ---
    observation = game_state.feedback
    score = game_state.score
    done = game_state.done
    # -----------------------------------------------
    
    print("\n>>> PILOT RUN STARTING <<<\n")

    for step in range(MAX_STEPS):
        print(f"\n=== STEP {step+1} ===")
        
        # 2. Format Input
        # Clean up the observation (TextWorld adds newlines we might not want)
        clean_obs = observation.strip()
        final_prompt = build_prompt(clean_obs)
        
        # VISUALIZATION: Print exactly what goes into the brain
        print(f"--- [INPUT PROMPT] ---\n{final_prompt}")
        
        # 3. Tokenize & Generate
        inputs = tokenizer(final_prompt, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=30,  # Actions are usually short
                do_sample=True,     # Add a little randomness (temperature)
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id
            )
            
        # 4. Decode Output
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract action after [/INST]
        if "[/INST]" in generated_text:
            action = generated_text.split("[/INST]")[-1].strip()
        else:
            action = generated_text.strip()
            
        # Clean up action (take first line only)
        action = action.split("\n")[0].strip()

        print(f"--- [AGENT ACTION] ---\n'{action}'")

        # 5. Step the Game
        game_state, score, done = env.step(action)
        
        # --- FIX: Use dot notation here too ---
        observation = game_state.feedback
        score = game_state.score
        done = game_state.done
        # --------------------------------------
        
        print(f"--- [GAME FEEDBACK] ---\n{observation.strip()}")

        if done:
            print(">>> GAME OVER <<<")
            break

if __name__ == "__main__":
    run_pilot()