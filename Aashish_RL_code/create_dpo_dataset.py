import json
import os

# --- CONFIGURATION ---
# --- CONFIGURATION ---
DATA_ROOT = "/data/SalmanAsif/AashishRaheja/RL_Data"
ORACLE_FILE = os.path.join(DATA_ROOT, "Inputs", "oracle_trajectories.jsonl")

# UPDATE THIS LINE:
FAILED_FILE = os.path.join(DATA_ROOT, "Outputs", "raw_agent_failures_all_games.jsonl") 

OUTPUT_FILE = os.path.join(DATA_ROOT, "Outputs", "dpo_dataset.jsonl")

def load_oracle_data():
    """Loads oracle data into a dictionary keyed by game_id."""
    oracle_map = {}
    print(f">>> Loading Oracle Data from {ORACLE_FILE}...")
    with open(ORACLE_FILE, 'r') as f:
        for line in f:
            data = json.loads(line)
            # Map "game_0.ulx" -> ["action1", "action2", ...]
            oracle_map[data['game']] = data['actions'] 
    return oracle_map

def format_dpo_entry(history, chosen, rejected):
    """Formats the data into the standard Hugging Face Chat Template."""
    # System Prompt + History
    # We combine the system prompt and the game history into the first user message
    # or a sequence of turns. Standard DPO usually expects a single prompt or a chat history.
    
    # Structure:
    # [
    #   {"role": "system", "content": "You are playing a text game..."},
    #   {"role": "user", "content": "Observation: ..."},
    #   {"role": "assistant", "content": "Action 1"},
    #   {"role": "user", "content": "Observation: ..."}
    # ]
    
    conversation = []
    
    # 1. System Prompt
    conversation.append({
        "role": "system", 
        "content": "You are playing a text game. Output only the next action."
    })
    
    # 2. Add History (The steps leading up to the divergence)
    # history is a list of tuples: (observation, action)
    for obs, act in history:
        # User (Game) speaks
        conversation.append({"role": "user", "content": f"Observation:\n{obs}"})
        # Assistant (Agent) speaks
        conversation.append({"role": "assistant", "content": act})
        
    # 3. Add the Final Observation (The current state)
    # The last item in 'history' contained the previous action.
    # We need the observation for the CURRENT step (where the split happens).
    # Wait, the history logic needs to be careful.
    pass 

def create_dataset():
    oracle_map = load_oracle_data()
    
    print(f">>> Processing Failures from {FAILED_FILE}...")
    
    dpo_pairs = []
    processed_count = 0
    
    with open(FAILED_FILE, 'r') as f:
        for line in f:
            agent_data = json.loads(line)
            game_id = agent_data['game_id']
            agent_traj = agent_data['trajectory']
            
            if game_id not in oracle_map:
                print(f"Skipping {game_id}: No Oracle data found.")
                continue
                
            oracle_actions = oracle_map[game_id]
            
            # --- THE BRANCHING LOGIC ---
            # We iterate through the steps
            history = [] # List of previous turns
            
            # We loop up to the shorter of the two trajectories
            limit = min(len(agent_traj), len(oracle_actions))
            
            for t in range(limit):
                agent_step = agent_traj[t]
                
                obs_t = agent_step['observation']
                agent_act_t = agent_step['agent_action']
                oracle_act_t = oracle_actions[t]
                
                # Check for Divergence
                # We normalize strings (lower case, strip) to be safe
                if agent_act_t.lower().strip() != oracle_act_t.lower().strip():
                    # FOUND A BRANCHING POINT!
                    # This is where the agent made a mistake.
                    
                    # Construct the Prompt (Conversation History)
                    # We rebuild the chat format up to this point
                    prompt_messages = [
                         {"role": "system", "content": "You are playing a text game. Output only the next action."}
                    ]
                    
                    # Replay history
                    for h_obs, h_act in history:
                        prompt_messages.append({"role": "user", "content": f"Observation:\n{h_obs}"})
                        prompt_messages.append({"role": "assistant", "content": h_act})
                    
                    # Add current observation
                    prompt_messages.append({"role": "user", "content": f"Observation:\n{obs_t}"})
                    
                    # Create the DPO Entry
                    entry = {
                        "prompt": prompt_messages,
                        "chosen": [{"role": "assistant", "content": oracle_act_t}],
                        "rejected": [{"role": "assistant", "content": agent_act_t}],
                        "meta": {"game": game_id, "step": t}
                    }
                    
                    dpo_pairs.append(entry)
                    
                    # We only take the FIRST divergence per game for purity, 
                    # or we can take all? Usually 'First Divergence' is cleanest 
                    # because after that the states might de-sync.
                    break 
                
                # If they match, add to history and keep going
                history.append((obs_t, agent_act_t))
            
            processed_count += 1

    # Save to Disk
    print(f">>> Generated {len(dpo_pairs)} DPO pairs from {processed_count} games.")
    print(f">>> Saving to {OUTPUT_FILE}...")
    
    with open(OUTPUT_FILE, 'w') as f:
        for entry in dpo_pairs:
            f.write(json.dumps(entry) + "\n")
            
    print(">>> DONE.")

if __name__ == "__main__":
    create_dataset()