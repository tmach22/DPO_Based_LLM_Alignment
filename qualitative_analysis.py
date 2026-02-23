import os
import json
import torch
import textworld
import textworld.gym
import numpy as np
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================
PROJECT_ROOT = "/data/nas-gpu/wang/tmach007/RL_Project/"
DATA_ROOT = "/data/nas-gpu/wang/tmach007/RL_Project/Aashish_RL_Data/"

# Corrected Variable Names
GAME_FILES_PATH = os.path.join(DATA_ROOT, "Inputs", "games")
SFT_MODEL_PATH = os.path.join(DATA_ROOT, "Inputs", "SFT_agent_final")
DPO_MODEL_PATH = os.path.join(PROJECT_ROOT, "DPO_Outputs", "DPO_agent_final")

# Outputs
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "DPO_Outputs", "qualitative_reports")
TRANSCRIPT_FILE = os.path.join(OUTPUT_DIR, "example_transcripts.txt")
BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"

# Settings
NUM_GAMES = 20 
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 2. MODEL LOADING
# ==========================================
def load_agent(adapter_path, is_dpo=False):
    """
    Loads model with correct 4-bit Quantization.
    If is_dpo=True, it first merges the SFT adapter, then loads the DPO adapter.
    """
    print(f"\n>>> Loading Base Model for: {os.path.basename(adapter_path)}...")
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
        dtype=torch.bfloat16
    )
    
    # CRITICAL: Merge SFT first if this is DPO
    if is_dpo:
        print(f">>> [DPO DETECTED] Merging SFT Adapter first...")
        # Note: We use the global SFT_MODEL_PATH variable here
        model = PeftModel.from_pretrained(model, SFT_MODEL_PATH)
        model = model.merge_and_unload()
        
    print(f">>> Loading Target Adapter: {os.path.basename(adapter_path)}...")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer

# ==========================================
# 3. GAMEPLAY LOGIC
# ==========================================
def build_prompt(tokenizer, history, current_obs):
    messages = [{"role": "system", "content": "You are playing a text game. Output only the next action."}]
    for h_obs, h_act in history:
        messages.append({"role": "user", "content": f"Observation:\n{h_obs}"})
        messages.append({"role": "assistant", "content": h_act})
    messages.append({"role": "user", "content": f"Observation:\n{current_obs}"})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def analyze_game(game_path, model, tokenizer, save_transcript=False):
    """
    Plays one game and tracks qualitative failures.
    """
    try:
        # Request admissible commands to detect hallucinations
        env_infos = textworld.EnvInfos(admissible_commands=True, feedback=True, won=True, score=True)
        env = textworld.start(game_path, request_infos=env_infos)
        
        game_state = env.reset()
        observation = game_state.feedback.strip()
        
        history = []
        transcript = []
        transcript.append(f"GAME FILE: {os.path.basename(game_path)}")
        transcript.append(f"STARTING OBSERVATION: {observation}\n")
        
        steps = 0
        max_steps = 50
        done = False
        
        # Metrics trackers
        hallucinations = 0
        repetitions = 0
        last_action = None
        
        while not done and steps < max_steps:
            prompt = build_prompt(tokenizer, history, observation)
            
            # Generate
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=20, 
                    do_sample=False, 
                    pad_token_id=tokenizer.eos_token_id
                )
            
            # Parse output
            gen_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            action = gen_text.split("\n")[0].strip()
            
            # --- QUALITATIVE ANALYSIS ---
            
            # 1. Hallucination Check
            valid_cmds = game_state.admissible_commands
            is_valid = action in valid_cmds
            if not is_valid:
                hallucinations += 1
                
            # 2. Repetition Check
            if action == last_action:
                repetitions += 1
            
            # Logging
            if save_transcript:
                log_line = f"[{steps}] OBS: {observation}\n      ACT: {action}"
                if not is_valid:
                    log_line += "  <-- [HALLUCINATION]"
                transcript.append(log_line)
            
            # Step Game
            game_state, score, done = env.step(action)
            
            # Update loop vars
            history.append((observation, action))
            observation = game_state.feedback.strip()
            last_action = action
            steps += 1
            
        final_status = "WON" if game_state.won else "LOST/TIMEOUT"
        if save_transcript:
            transcript.append(f"\nFINAL STATUS: {final_status} (Score: {game_state.score})")
            
        return {
            "steps": steps,
            "hallucination_count": hallucinations,
            "repetition_count": repetitions,
            "transcript": "\n".join(transcript) if save_transcript else None
        }
        
    except Exception as e:
        print(f"Error in {game_path}: {e}")
        return None

# ==========================================
# 4. MAIN EXECUTION
# ==========================================
def run_analysis():
    # Gather games
    all_games = [os.path.join(GAME_FILES_PATH, f) for f in os.listdir(GAME_FILES_PATH) if f.endswith(".ulx") or f.endswith(".z8")]
    all_games.sort() # Sort to ensure SFT and DPO play the same games in order
    test_games = all_games[:NUM_GAMES]
    
    if not test_games:
        print(f"No games found in {GAME_FILES_PATH}")
        return

    # Initialize Transcript File
    with open(TRANSCRIPT_FILE, "w") as f:
        f.write("=== QUALITATIVE TRANSCRIPT COMPARISON ===\n")
        f.write(f"Comparing first game: {os.path.basename(test_games[0])}\n")
        f.write("=========================================\n\n")

    # --- 1. SFT Analysis ---
    print("\n>>> [PHASE 1] ANALYZING SFT AGENT...")
    model, tokenizer = load_agent(SFT_MODEL_PATH, is_dpo=False)
    
    sft_stats = {"hall_rates": [], "rep_rates": []}
    
    for i, game in enumerate(tqdm(test_games)):
        # Save transcript only for the first game (Game 0)
        save_log = (i == 0)
        result = analyze_game(game, model, tokenizer, save_transcript=save_log)
        
        if result:
            steps = max(result["steps"], 1)
            sft_stats["hall_rates"].append(result["hallucination_count"] / steps)
            sft_stats["rep_rates"].append(result["repetition_count"] / steps)
            
            if save_log:
                with open(TRANSCRIPT_FILE, "a") as f:
                    f.write("### SFT AGENT TRANSCRIPT ###\n")
                    f.write(result["transcript"])
                    f.write("\n\n" + "-"*40 + "\n\n")

    # Free memory
    del model
    torch.cuda.empty_cache()

    # --- 2. DPO Analysis ---
    print("\n>>> [PHASE 2] ANALYZING DPO AGENT...")
    if not os.path.exists(DPO_MODEL_PATH):
        print(f"DPO Model not found at {DPO_MODEL_PATH}")
        return

    model, tokenizer = load_agent(DPO_MODEL_PATH, is_dpo=True)
    
    dpo_stats = {"hall_rates": [], "rep_rates": []}
    
    for i, game in enumerate(tqdm(test_games)):
        # Save transcript only for the first game (Game 0)
        save_log = (i == 0)
        result = analyze_game(game, model, tokenizer, save_transcript=save_log)
        
        if result:
            steps = max(result["steps"], 1)
            dpo_stats["hall_rates"].append(result["hallucination_count"] / steps)
            dpo_stats["rep_rates"].append(result["repetition_count"] / steps)
            
            if save_log:
                with open(TRANSCRIPT_FILE, "a") as f:
                    f.write("### DPO AGENT TRANSCRIPT ###\n")
                    f.write(result["transcript"])
                    f.write("\n\n" + "="*40 + "\n\n")

    # --- 3. Final Report ---
    print("\n" + "="*60)
    print(f"{'METRIC':<25} | {'SFT BASELINE':<15} | {'DPO AGENT':<15}")
    print("-" * 60)
    
    sft_hall = np.mean(sft_stats["hall_rates"]) if sft_stats["hall_rates"] else 0
    dpo_hall = np.mean(dpo_stats["hall_rates"]) if dpo_stats["hall_rates"] else 0
    
    sft_rep = np.mean(sft_stats["rep_rates"]) if sft_stats["rep_rates"] else 0
    dpo_rep = np.mean(dpo_stats["rep_rates"]) if dpo_stats["rep_rates"] else 0
    
    print(f"{'Hallucination Rate':<25} | {sft_hall:.4f}          | {dpo_hall:.4f}")
    print(f"{'Repetition Rate':<25} | {sft_rep:.4f}          | {dpo_rep:.4f}")
    print("="*60)
    print(f"Transcripts (SFT & DPO) saved to: {TRANSCRIPT_FILE}")

if __name__ == "__main__":
    run_analysis()