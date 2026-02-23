import time
import os
import torch
import textworld
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.text import Text
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ==========================================
# 1. CONFIGURATION
# ==========================================
# Update these paths to match your reference script
PROJECT_ROOT = "/data/nas-gpu/wang/tmach007/RL_Project/"
DATA_ROOT = "/data/nas-gpu/wang/tmach007/RL_Project/Aashish_RL_Data/"

SFT_PATH = os.path.join(DATA_ROOT, "Inputs", "SFT_agent_final")
DPO_PATH = os.path.join(PROJECT_ROOT, "DPO_Outputs", "DPO_agent_final")
GAME_FILE = os.path.join(DATA_ROOT, "Inputs", "games", "game_69.ulx") # Change this to your chosen game
BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"

STEP_DELAY = 3  # Seconds to wait between turns for readability

# ==========================================
# 2. MODEL LOADING LOGIC
# ==========================================
console = Console()

def load_specific_model(adapter_path, is_dpo=False):
    """
    Loads a distinct model instance. 
    If DPO, it merges SFT first, then loads DPO adapter.
    """
    type_label = "DPO" if is_dpo else "SFT"
    console.print(f"[bold yellow]Loading {type_label} Model...[/bold yellow]")
    
    # 1. Load Base (4-bit)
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

    # 2. IF DPO: Merge SFT first
    if is_dpo:
        console.print(f"   [cyan]Merging SFT adapter into {type_label} base...[/cyan]")
        model = PeftModel.from_pretrained(model, SFT_PATH)
        model = model.merge_and_unload()
    
    # 3. Load Target Adapter
    console.print(f"   [green]Loading adapter from {os.path.basename(adapter_path)}...[/green]")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    # 4. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer

# ==========================================
# 3. LOAD BOTH MODELS
# ==========================================
# We need two separate model instances because the DPO base weights are different (merged) 
# than the SFT base weights (unmerged).
try:
    # Load SFT Agent
    model_sft, tokenizer_sft = load_specific_model(SFT_PATH, is_dpo=False)
    
    # Load DPO Agent
    model_dpo, tokenizer_dpo = load_specific_model(DPO_PATH, is_dpo=True)
    
    console.print("[bold green]All models loaded successfully![/bold green]")
except Exception as e:
    console.print(f"[bold red]Critical Error loading models: {e}[/bold red]")
    exit()

# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================
def build_prompt(tokenizer, history, current_obs):
    messages = [{"role": "system", "content": "You are playing a text game. Output only the next action."}]
    for h_obs, h_act in history:
        messages.append({"role": "user", "content": f"Observation:\n{h_obs}"})
        messages.append({"role": "assistant", "content": h_act})
    messages.append({"role": "user", "content": f"Observation:\n{current_obs}"})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def get_action(model, tokenizer, history, observation):
    prompt = build_prompt(tokenizer, history, observation)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=20, 
            do_sample=False, 
            pad_token_id=tokenizer.eos_token_id
        )
    
    decoded = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    command = decoded.split("\n")[0].strip()
    return command

# ==========================================
# 5. TUI LAYOUT
# ==========================================
def make_layout():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="game_state", ratio=1),
        Layout(name="agents", size=10)
    )
    layout["agents"].split_row(
        Layout(name="sft"),
        Layout(name="dpo"),
    )
    return layout

# ==========================================
# 6. MAIN SIMULATION LOOP
# ==========================================
def run_simulation():
    game_name = os.path.basename(GAME_FILE)
    
    # --- INITIALIZE ENVIRONMENTS (Native API) ---
    # We start two separate instances of the game
    try:
        env_sft = textworld.start(GAME_FILE)
        env_dpo = textworld.start(GAME_FILE)
        
        state_sft = env_sft.reset()
        state_dpo = env_dpo.reset()
    except Exception as e:
        console.print(f"[bold red]Error starting TextWorld: {e}[/bold red]")
        return

    # Tracking
    obs_sft = state_sft.feedback.strip()
    obs_dpo = state_dpo.feedback.strip()
    
    hist_sft = []
    hist_dpo = []
    
    sft_last_act = "Waiting..."
    dpo_last_act = "Waiting..."
    sft_status = "PLAYING"
    dpo_status = "PLAYING"
    
    step_count = 0
    
    # Setup Layout
    layout = make_layout()
    layout["header"].update(Panel(Text(f"SFT vs DPO: {game_name}", justify="center", style="bold white on blue")))

    # --- LIVE LOOP ---
    with Live(layout, refresh_per_second=4, screen=True) as live:
        while step_count < 30: # Max steps for demo
            
            # 1. Update Display with current SFT observation (assuming they start same)
            display_obs = obs_sft
            if obs_sft != obs_dpo:
                display_obs = f"[WARNING: DIVERGENCE]\n\nSFT SEES:\n{obs_sft}\n\nDPO SEES:\n{obs_dpo}"

            layout["game_state"].update(Panel(
                Text(display_obs, justify="left", style="green"), 
                title=f"Environment (Step {step_count})",
                border_style="green"
            ))
            
            layout["sft"].update(Panel(
                Text(f"{sft_last_act}\n(Score: {state_sft.score})", justify="center", style="yellow"), 
                title=f"SFT Agent ({sft_status})",
                border_style="yellow"
            ))
            
            layout["dpo"].update(Panel(
                Text(f"{dpo_last_act}\n(Score: {state_dpo.score})", justify="center", style="cyan"), 
                title=f"DPO Agent ({dpo_status})",
                border_style="cyan"
            ))
            
            time.sleep(STEP_DELAY)
            
            # 2. SFT Turn
            if sft_status == "PLAYING":
                sft_last_act = get_action(model_sft, tokenizer_sft, hist_sft, obs_sft)
                
                # Execute
                state_sft, score, done = env_sft.step(sft_last_act)
                
                # Update History
                hist_sft.append((obs_sft, sft_last_act))
                obs_sft = state_sft.feedback.strip()
                
                if done: sft_status = "FINISHED"

            # 3. DPO Turn
            if dpo_status == "PLAYING":
                dpo_last_act = get_action(model_dpo, tokenizer_dpo, hist_dpo, obs_dpo)
                
                # Execute
                state_dpo, score, done = env_dpo.step(dpo_last_act)
                
                # Update History
                hist_dpo.append((obs_dpo, dpo_last_act))
                obs_dpo = state_dpo.feedback.strip()
                
                if done: dpo_status = "FINISHED"

            step_count += 1
            
            if sft_status == "FINISHED" and dpo_status == "FINISHED":
                time.sleep(4)
                break

    console.print("[bold green]Simulation Complete.[/bold green]")

if __name__ == "__main__":
    run_simulation()