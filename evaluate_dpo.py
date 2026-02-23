import os
import json
import torch
import textworld
import textworld.gym
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm import tqdm

# --- CONFIGURATION ---
PROJECT_ROOT = "/data/nas-gpu/wang/tmach007/RL_Project/"
DATA_ROOT = "/data/nas-gpu/wang/tmach007/RL_Project/Aashish_RL_Data/"
GAMES_DIR = os.path.join(DATA_ROOT, "Inputs", "games")
SFT_PATH = os.path.join(DATA_ROOT, "Inputs", "SFT_agent_final")
DPO_PATH = os.path.join(PROJECT_ROOT, "DPO_Outputs", "DPO_agent_final")
RESULTS_FILE = os.path.join(PROJECT_ROOT, "DPO_Outputs", "Results", "final_comparison_results.json")
BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
NUM_GAMES = 50

def load_agent_consistent(adapter_path, is_dpo=False):
    """
    Loads the agent. If evaluating DPO, we must FIRST load and merge the SFT adapter,
    because the DPO adapter was trained on top of the SFT state.
    """
    print(f">>> Loading Base Model for: {adapter_path}...")
    
    # 1. Base Model (Consistent 4-bit)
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
    
    # 2. CRITICAL: If this is the DPO agent, we must apply the SFT layer first!
    if is_dpo:
        print(f">>> DPO detected: Pre-loading and merging SFT Adapter from {SFT_PATH}...")
        model = PeftModel.from_pretrained(model, SFT_PATH)
        model = model.merge_and_unload()
        print(">>> SFT Adapter merged. Now loading DPO adapter...")

    # 3. Load the Target Adapter (SFT or DPO)
    model = PeftModel.from_pretrained(model, adapter_path)
    
    # 4. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer

def build_prompt(tokenizer, history, current_obs):
    messages = [{"role": "system", "content": "You are playing a text game. Output only the next action."}]
    for h_obs, h_act in history:
        messages.append({"role": "user", "content": f"Observation:\n{h_obs}"})
        messages.append({"role": "assistant", "content": h_act})
    messages.append({"role": "user", "content": f"Observation:\n{current_obs}"})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def play_game(game_path, model, tokenizer):
    try:
        env = textworld.start(game_path)
        game_state = env.reset()
        observation = game_state.feedback.strip()
        score = 0
        max_score = getattr(game_state, 'max_score', 1) # Default to 1 if missing
        steps = 0
        done = False
        history = []
        max_steps = 50 
        
        while not done and steps < max_steps:
            prompt = build_prompt(tokenizer, history, observation)
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=20,
                    do_sample=False, # Deterministic Evaluation
                    pad_token_id=tokenizer.eos_token_id
                )
            
            gen_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            action = gen_text.split("\n")[0].strip()
            
            game_state, score, done = env.step(action)
            history.append((observation, action))
            
            observation = game_state.feedback.strip()
            score = game_state.score
            done = game_state.done
            steps += 1
            
        return score, max_score, steps
        
    except Exception as e:
        print(f"Error playing {game_path}: {e}")
        return 0, 1, 0

def run_evaluation():
    all_games = [os.path.join(GAMES_DIR, f) for f in os.listdir(GAMES_DIR) if f.endswith(".ulx")]
    test_games = all_games[:NUM_GAMES]
    
    results = {"games": test_games, "sft": [], "dpo": []}

    # 1. Evaluate SFT
    print("\n=== EVALUATING SFT BASELINE ===")
    model, tokenizer = load_agent_consistent(SFT_PATH)
    for game in tqdm(test_games):
        score, max_score, steps = play_game(game, model, tokenizer)
        # Calculate Normalized Score
        norm_score = score / max_score if max_score > 0 else 0
        results["sft"].append({"raw": score, "max": max_score, "norm": norm_score, "steps": steps})
    
    del model
    torch.cuda.empty_cache()
    
    # 2. Evaluate DPO
    print("\n=== EVALUATING DPO AGENT ===")
    if not os.path.exists(DPO_PATH):
        print(f"❌ DPO Model not found at {DPO_PATH}.")
        return

    model, tokenizer = load_agent_consistent(DPO_PATH, is_dpo=True)
    for game in tqdm(test_games):
        score, max_score, steps = play_game(game, model, tokenizer)
        norm_score = score / max_score if max_score > 0 else 0
        results["dpo"].append({"raw": score, "max": max_score, "norm": norm_score, "steps": steps})

    # 3. Stats
    avg_sft_norm = sum(r['norm'] for r in results['sft']) / len(test_games)
    avg_dpo_norm = sum(r['norm'] for r in results['dpo']) / len(test_games)
    
    # Calculate Average Steps
    avg_sft_steps = sum(r['steps'] for r in results['sft']) / len(test_games)
    avg_dpo_steps = sum(r['steps'] for r in results['dpo']) / len(test_games)
    
    print("\n" + "="*40)
    print("FINAL RESULTS")
    print("="*40)
    print(f"METRIC                   | SFT BASELINE | DPO AGENT")
    print(f"-------------------------|--------------|-----------")
    print(f"Avg Normalized Score     | {avg_sft_norm:.4f}       | {avg_dpo_norm:.4f}")
    print(f"Avg Steps Taken (Lower=Better) | {avg_sft_steps:.2f}       | {avg_dpo_steps:.2f}")
    print("="*40)
    
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Detailed results saved to {RESULTS_FILE}")

if __name__ == "__main__":
    run_evaluation()