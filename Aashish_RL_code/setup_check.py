import torch
import textworld
import os
import sys
from transformers import AutoConfig
from peft import PeftConfig

# --- CONFIGURATION ---
# We define the absolute paths so there is no confusion
DATA_ROOT = "/data/SalmanAsif/AashishRaheja/RL_Data/Inputs"
GAME_PATH = os.path.join(DATA_ROOT, "games", "game_0.ulx")
ADAPTER_PATH = os.path.join(DATA_ROOT, "SFT_agent_final")

def print_section(title):
    print(f"\n{'='*50}\n{title}\n{'='*50}")

def check_gpu():
    print_section("1. GPU DIAGNOSTICS")
    if torch.cuda.is_available():
        print(f"✅ CUDA is available.")
        print(f"   Device Count: {torch.cuda.device_count()}")
        print(f"   GPU Name: {torch.cuda.get_device_name(0)}")
        
        # Check Bfloat16 support (Crucial for efficient A6000 training/inference)
        if torch.cuda.is_bf16_supported():
            print(f"   ✅ Bfloat16 is supported (Excellent for A6000 Ada)")
        else:
            print(f"   ⚠️ Bfloat16 NOT supported (Fallback to Float16)")
    else:
        print("❌ NO GPU DETECTED. Checks will fail.")

def check_game_engine():
    print_section("2. GAME ENGINE CHECK")
    print(f"   Checking path: {GAME_PATH}")
    
    if not os.path.exists(GAME_PATH):
        print(f"❌ Error: Could not find game file at {GAME_PATH}")
        return

    try:
        # Just try to load the environment info, not play it yet
        env = textworld.start(GAME_PATH)
        print(f"✅ TextWorld successfully loaded the game.")
    except Exception as e:
        print(f"❌ TextWorld Failed: {e}")

def check_model_config():
    print_section("3. MODEL CONFIG AUDIT")
    print(f"   Checking path: {ADAPTER_PATH}")
    
    if not os.path.exists(ADAPTER_PATH):
        print(f"❌ Error: Could not find adapter at {ADAPTER_PATH}")
        return

    try:
        # Load the LoRA configuration
        config = PeftConfig.from_pretrained(ADAPTER_PATH)
        print(f"✅ LoRA Config Loaded successfully.")
        print(f"   Base Model Required: {config.base_model_name_or_path}")
        print(f"   Task Type: {config.task_type}")
        
        # Check if we have internet access to HuggingFace
        print("\n   [Network Check] Attempting to ping Hugging Face...")
        try:
            # Try to fetch the base model config (lightweight)
            AutoConfig.from_pretrained(config.base_model_name_or_path)
            print("   ✅ Connection Successful: Base model is accessible.")
        except Exception as e:
            print(f"   ⚠️ Connection Warning: Could not reach Hugging Face. {e}")
            print("   (You might need to download the base model manually if compute nodes have no internet)")
            
    except Exception as e:
        print(f"❌ Failed to load adapter config: {e}")

if __name__ == "__main__":
    print(f"Running diagnostics from: {os.getcwd()}")
    check_gpu()
    check_game_engine()
    check_model_config()
    print_section("DIAGNOSTICS COMPLETE")