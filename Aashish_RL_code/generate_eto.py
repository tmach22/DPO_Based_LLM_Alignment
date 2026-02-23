import os
import json
import torch
import textworld
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# --- CONFIGURATION ---
DATA_ROOT = "/data/SalmanAsif/AashishRaheja/RL_Data/Inputs"
OUTPUT_DIR = "/data/SalmanAsif/AashishRaheja/RL_Data/Outputs"
ORACLE_FILE = os.path.join(DATA_ROOT, "oracle_trajectories.jsonl")
ADAPTER_PATH = os.path.join(DATA_ROOT, "SFT_agent_final")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "raw_agent_failures_all_games.jsonl")

# LIMITS
LIMIT_GAMES = None      # Only run 10 games for this test
# MAX_STEPS removed here, we calculate it per game now

def load_agent():
    print(">>> LOADING MODEL...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        "mistralai/Mistral-7B-Instruct-v0.2",
        quantization_config=bnb_config,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
    tokenizer.pad_token = tokenizer.eos_token
    
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    return model, tokenizer

def build_prompt(observation):
    system_msg = "You are playing a text game. Output only the next action."
    return f"[INST] {system_msg}\n\nObservation:\n{observation} [/INST]"

def get_agent_action(model, tokenizer, observation):
    prompt = build_prompt(observation.strip())
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=30,
            do_sample=True,      
            temperature=1.0,     # Higher temp = exploration
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "[/INST]" in generated_text:
        action = generated_text.split("[/INST]")[-1].strip()
    else:
        action = generated_text.strip()
    return action.split("\n")[0].strip()

def main():
    # 1. Setup
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    model, tokenizer = load_agent()
    
    # 2. Load Oracle Data
    print(f">>> READING ORACLE DATA FROM: {ORACLE_FILE}")
    games_to_play = []
    with open(ORACLE_FILE, 'r') as f:
        for line in f:
            games_to_play.append(json.loads(line))
    
    games_to_play = games_to_play[:LIMIT_GAMES]
    print(f">>> STARTING GENERATION FOR {len(games_to_play)} GAMES...")

    results = []

    # 3. Game Loop
    for entry in tqdm(games_to_play):
        game_filename = entry['game']
        oracle_actions = entry['actions']

        oracle_step_count = len(oracle_actions)
        
        # --- DYNAMIC LIMIT LOGIC ---
        # We give the agent the oracle length + 10 steps buffer
        # This prevents infinite loops but allows for some mistakes.
        dynamic_limit = len(oracle_actions) + 10
        
        game_path = os.path.join(DATA_ROOT, "games", game_filename)
        
        episode_log = {
            "game_id": game_filename,
            "oracle_total_steps": oracle_step_count,
            "trajectory": [] 
        }
        
        try:
            env = textworld.start(game_path)
            game_state = env.reset()
            # FIX: Dot notation
            observation = game_state.feedback
            done = False
            
            for _ in range(dynamic_limit):
                action = get_agent_action(model, tokenizer, observation)
                
                step_data = {
                    "observation": observation.strip(),
                    "agent_action": action
                }
                episode_log["trajectory"].append(step_data)
                
                game_state, score, done = env.step(action)
                # FIX: Dot notation
                observation = game_state.feedback
                done = game_state.done
                
                if done:
                    break
            


            episode_log["agent_total_steps"] = len(episode_log["trajectory"])

            results.append(episode_log)
            
        except Exception as e:
            print(f"Failed on {game_filename}: {e}")

    # 4. Save to Disk
    print(f">>> SAVING RESULTS TO: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w') as f:
        for res in results:
            f.write(json.dumps(res) + "\n")
    
    print(">>> DONE.")

if __name__ == "__main__":
    main()