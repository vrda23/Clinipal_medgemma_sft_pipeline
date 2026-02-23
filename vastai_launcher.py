"""
Vast.ai Instance Launcher for MedGemma Training

This script uses the Vast.ai CLI to:
1. Search for suitable GPU instances
2. Rent an instance
3. Copy files to/from instances
4. Execute commands on instances
5. Manage instance lifecycle

Prerequisites:
    pip install vastai
    Set VASTAI_API_KEY environment variable

Usage:
    # Show complete workflow
    python vastai_launcher.py workflow
    
    # Search for available instances
    python vastai_launcher.py search --config budget
    python vastai_launcher.py search --min_gpu_ram 24 --max_price 0.5
    
    # Rent an instance
    python vastai_launcher.py launch --offer_id <id> --disk_size 50
    
    # List running instances
    python vastai_launcher.py list
    
    # Check instance status
    python vastai_launcher.py status --instance_id <id>
    
    # Copy files to instance
    python vastai_launcher.py copy --instance_id <id> --local ./package.zip --remote /workspace/
    
    # Copy files from instance
    python vastai_launcher.py copy --instance_id <id> --remote /workspace/outputs --local ./outputs --download
    
    # Execute command on instance
    python vastai_launcher.py exec --instance_id <id> --cmd "nvidia-smi"
    
    # Destroy instance
    python vastai_launcher.py destroy --instance_id <id>
"""

import os
import sys
import json
import argparse
import subprocess
from typing import List, Dict, Optional


def run_vastai_cmd(args: List[str]) -> str:
    """Run a vastai CLI command and return output."""
    cmd = ["vastai"] + args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise Exception(f"Vast.ai command failed: {result.stderr}")
    return result.stdout


def search_instances(
    min_gpu_ram: int = 24,
    max_price: float = 0.5,
    gpu_name: Optional[str] = None,
    num_gpus: int = 1,
    cuda_version: str = "12.1",
) -> List[Dict]:
    """
    Search for suitable GPU instances.
    
    Args:
        min_gpu_ram: Minimum GPU RAM in GB
        max_price: Maximum price per hour in USD
        gpu_name: Specific GPU model (e.g., "RTX 4090", "A100")
        num_gpus: Number of GPUs required
        cuda_version: Required CUDA version
    
    Returns:
        List of matching instances
    """
    print(f"Searching for instances...")
    print(f"  Min GPU RAM: {min_gpu_ram} GB")
    print(f"  Max price: ${max_price}/hr")
    if gpu_name:
        print(f"  GPU: {gpu_name}")
    
    # Build search query
    query_parts = [
        f"gpu_ram>={min_gpu_ram}",
        f"dph<={max_price}",  # dollars per hour
        f"num_gpus>={num_gpus}",
        "rentable=True",
        "verified=True",
    ]
    
    if gpu_name:
        query_parts.append(f'gpu_name="{gpu_name}"')
    
    query = " ".join(query_parts)
    
    try:
        output = run_vastai_cmd(["search", "offers", "--raw", query])
        instances = json.loads(output) if output.strip() else []
    except Exception as e:
        print(f"Error searching instances: {e}")
        return []
    
    # Sort by price
    instances.sort(key=lambda x: x.get('dph_total', float('inf')))
    
    return instances


def print_instances(instances: List[Dict], max_display: int = 10):
    """Pretty print available instances."""
    if not instances:
        print("\nNo instances found matching criteria.")
        return
    
    print(f"\nFound {len(instances)} instances. Top {min(max_display, len(instances))}:")
    print("-" * 100)
    print(f"{'ID':>8} {'GPU':>20} {'RAM':>6} {'$/hr':>8} {'DL Mbps':>8} {'Reliability':>10} {'Location':>15}")
    print("-" * 100)
    
    for inst in instances[:max_display]:
        print(
            f"{inst.get('id', 'N/A'):>8} "
            f"{inst.get('gpu_name', 'Unknown'):>20} "
            f"{inst.get('gpu_ram', 0)/1024:>5.0f}G "
            f"${inst.get('dph_total', 0):>7.3f} "
            f"{inst.get('inet_down', 0):>7.0f} "
            f"{inst.get('reliability2', 0)*100:>9.1f}% "
            f"{inst.get('geolocation', 'Unknown')[:15]:>15}"
        )
    
    print("-" * 100)


def create_instance(
    instance_id: int,
    image: str = "pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel",
    disk_size: int = 50,
    onstart_cmd: Optional[str] = None,
) -> Dict:
    """
    Rent a Vast.ai instance.
    
    Args:
        instance_id: Offer ID from search
        image: Docker image to use
        disk_size: Disk size in GB
        onstart_cmd: Command to run on instance start
    
    Returns:
        Instance details
    """
    print(f"Creating instance from offer {instance_id}...")
    
    args = [
        "create", "instance", str(instance_id),
        "--image", image,
        "--disk", str(disk_size),
    ]
    
    if onstart_cmd:
        args.extend(["--onstart-cmd", onstart_cmd])
    
    try:
        output = run_vastai_cmd(args)
        print(f"Instance created: {output}")
        return {"status": "created", "output": output}
    except Exception as e:
        print(f"Error creating instance: {e}")
        return {"status": "error", "error": str(e)}


def get_instance_status(instance_id: int) -> Dict:
    """Get status of a running instance."""
    try:
        output = run_vastai_cmd(["show", "instance", str(instance_id), "--raw"])
        return json.loads(output)
    except Exception as e:
        return {"error": str(e)}


def ssh_command(instance_id: int) -> str:
    """Get SSH command for an instance."""
    try:
        status = get_instance_status(instance_id)
        if "ssh_host" in status and "ssh_port" in status:
            return f"ssh -p {status['ssh_port']} root@{status['ssh_host']}"
        return "Instance not ready for SSH yet"
    except Exception:
        return "Could not get SSH info"


def copy_files_to_instance(instance_id: int, local_path: str, remote_path: str = "/workspace/"):
    """
    Copy files to instance using vastai copy command.
    
    Args:
        instance_id: Running instance ID
        local_path: Path to local file or directory
        remote_path: Destination path on instance (default: /workspace/)
    
    Returns:
        bool: Success status
    """
    print(f"Copying {local_path} to instance {instance_id}:{remote_path}...")
    
    # Use vastai copy command
    try:
        output = run_vastai_cmd([
            "copy", 
            f"local:{local_path}", 
            f"{instance_id}:{remote_path}"
        ])
        print(f"Copy successful: {output}")
        return True
    except Exception as e:
        print(f"Vastai copy failed: {e}")
        print("Trying SCP fallback...")
        
        # Fallback to SCP
        status = get_instance_status(instance_id)
        if "ssh_host" not in status:
            print("Instance not ready for file transfer")
            return False
        
        scp_cmd = f'scp -P {status["ssh_port"]} "{local_path}" root@{status["ssh_host"]}:{remote_path}'
        print(f"Running: {scp_cmd}")
        result = os.system(scp_cmd)
        return result == 0


def copy_files_from_instance(instance_id: int, remote_path: str, local_path: str):
    """
    Copy files from instance to local.
    
    Args:
        instance_id: Running instance ID
        remote_path: Path on instance
        local_path: Local destination path
    
    Returns:
        bool: Success status
    """
    print(f"Copying from instance {instance_id}:{remote_path} to {local_path}...")
    
    try:
        output = run_vastai_cmd([
            "copy",
            f"{instance_id}:{remote_path}",
            f"local:{local_path}"
        ])
        print(f"Copy successful: {output}")
        return True
    except Exception as e:
        print(f"Error: {e}")
        return False


def list_instances() -> List[Dict]:
    """List all running instances."""
    try:
        output = run_vastai_cmd(["show", "instances", "--raw"])
        instances = json.loads(output) if output.strip() else []
        return instances
    except Exception as e:
        print(f"Error listing instances: {e}")
        return []


def print_running_instances(instances: List[Dict]):
    """Pretty print running instances."""
    if not instances:
        print("\nNo running instances.")
        return
    
    print(f"\nRunning instances ({len(instances)}):")
    print("-" * 110)
    print(f"{'ID':>10} {'GPU':>20} {'Status':>12} {'$/hr':>8} {'SSH Host':>25} {'SSH Port':>10}")
    print("-" * 110)
    
    for inst in instances:
        print(
            f"{inst.get('id', 'N/A'):>10} "
            f"{inst.get('gpu_name', 'Unknown'):>20} "
            f"{inst.get('actual_status', 'Unknown'):>12} "
            f"${inst.get('dph_total', 0):>7.3f} "
            f"{inst.get('ssh_host', 'N/A'):>25} "
            f"{inst.get('ssh_port', 'N/A'):>10}"
        )
    
    print("-" * 110)


def destroy_instance(instance_id: int) -> bool:
    """Destroy/stop a running instance."""
    print(f"Destroying instance {instance_id}...")
    try:
        output = run_vastai_cmd(["destroy", "instance", str(instance_id)])
        print(f"Instance destroyed: {output}")
        return True
    except Exception as e:
        print(f"Error destroying instance: {e}")
        return False


def execute_on_instance(instance_id: int, command: str) -> str:
    """Execute a command on a running instance via SSH."""
    status = get_instance_status(instance_id)
    if "ssh_host" not in status or "ssh_port" not in status:
        return "Instance not ready for SSH"
    
    ssh_cmd = f'ssh -p {status["ssh_port"]} root@{status["ssh_host"]} "{command}"'
    print(f"Executing: {command}")
    result = subprocess.run(ssh_cmd, shell=True, capture_output=True, text=True)
    return result.stdout + result.stderr


def generate_onstart_script(
    dataset_url: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> str:
    """Generate the onstart script for training."""
    
    script = """#!/bin/bash
cd /root

# Clone training files (if using a git repo)
# git clone <your-repo> training

# Or download training package
"""
    
    if dataset_url:
        script += f"""
wget -O vast_training_package.zip "{dataset_url}"
unzip vast_training_package.zip
"""
    
    if hf_token:
        script += f"""
export HF_TOKEN="{hf_token}"
"""
    
    script += """
# Setup and train
chmod +x setup_vastai.sh
./setup_vastai.sh

# Start training
python train_sft.py --dataset sft_dataset.jsonl --output_dir ./outputs

echo "Training complete!"
"""
    
    return script


# =============================================================================
# Recommended GPU configurations for MedGemma-27B
# =============================================================================

RECOMMENDED_CONFIGS = {
    "budget": {
        "description": "Budget option: RTX 4090 (24GB) with 4-bit quantization",
        "gpu_name": "RTX 4090",
        "min_gpu_ram": 24,
        "max_price": 0.45,
        "batch_size": 1,
        "gradient_accumulation": 8,
    },
    "standard": {
        "description": "Standard option: A100 40GB for faster training",
        "gpu_name": "A100",
        "min_gpu_ram": 40,
        "max_price": 1.0,
        "batch_size": 2,
        "gradient_accumulation": 4,
    },
    "premium": {
        "description": "Premium option: A100 80GB or H100 for large batches",
        "gpu_name": None,  # Any high-end GPU
        "min_gpu_ram": 80,
        "max_price": 2.5,
        "batch_size": 4,
        "gradient_accumulation": 2,
    },
}


def print_recommendations():
    """Print recommended GPU configurations."""
    print("\n" + "=" * 60)
    print("RECOMMENDED GPU CONFIGURATIONS for MedGemma-27B SFT")
    print("=" * 60)
    
    for name, config in RECOMMENDED_CONFIGS.items():
        print(f"\n{name.upper()}: {config['description']}")
        print(f"  GPU RAM: {config['min_gpu_ram']}+ GB")
        print(f"  Max Price: ${config['max_price']}/hr")
        print(f"  Suggested batch_size={config['batch_size']}, gradient_accumulation={config['gradient_accumulation']}")


def print_workflow():
    """Print complete training workflow."""
    print("""
================================================================================
COMPLETE VAST.AI TRAINING WORKFLOW FOR MEDGEMMA-27B SFT
================================================================================

STEP 1: SET API KEY
--------------------
PowerShell:
    $env:VASTAI_API_KEY='your_vastai_api_key'

CMD:
    set VASTAI_API_KEY=your_vastai_api_key

STEP 2: SEARCH FOR GPU
-----------------------
# Search with budget config (RTX 4090, ~$0.35/hr)
python vastai_launcher.py search --config budget

# Or search with custom parameters
python vastai_launcher.py search --min_gpu_ram 24 --max_price 0.5

STEP 3: RENT AN INSTANCE
-------------------------
# Note the OFFER_ID from search results, then:
python vastai_launcher.py launch --offer_id <OFFER_ID> --disk_size 50

STEP 4: WAIT FOR INSTANCE TO START
-----------------------------------
# Check status (note the INSTANCE_ID from launch output)
python vastai_launcher.py status --instance_id <INSTANCE_ID>

# Or list all running instances
python vastai_launcher.py list

STEP 5: UPLOAD TRAINING PACKAGE
--------------------------------
# Upload the training package to the instance
python vastai_launcher.py copy --instance_id <INSTANCE_ID> --local vast_training_package.zip --remote /workspace/

STEP 6: RUN SETUP AND TRAINING
-------------------------------
# SSH into instance and run commands
python vastai_launcher.py exec --instance_id <INSTANCE_ID> --cmd "cd /workspace && unzip vast_training_package.zip"
python vastai_launcher.py exec --instance_id <INSTANCE_ID> --cmd "export HF_TOKEN=your_hf_token && cd /workspace && chmod +x setup_vastai.sh && ./setup_vastai.sh"
python vastai_launcher.py exec --instance_id <INSTANCE_ID> --cmd "cd /workspace && python train_sft.py --dataset sft_dataset.jsonl"

# Or SSH directly and run interactively:
# Use the SSH command from: python vastai_launcher.py status --instance_id <INSTANCE_ID>

STEP 7: DOWNLOAD TRAINED MODEL
-------------------------------
python vastai_launcher.py copy --instance_id <INSTANCE_ID> --remote /workspace/outputs/final --local ./trained_model --download

STEP 8: DESTROY INSTANCE (STOP BILLING)
----------------------------------------
python vastai_launcher.py destroy --instance_id <INSTANCE_ID>

================================================================================
""")
    print_recommendations()


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Vast.ai Instance Launcher for MedGemma Training")
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Search command
    search_parser = subparsers.add_parser("search", help="Search for available GPU offers")
    search_parser.add_argument("--min_gpu_ram", type=int, default=24, help="Minimum GPU RAM in GB")
    search_parser.add_argument("--max_price", type=float, default=0.5, help="Maximum price per hour")
    search_parser.add_argument("--gpu_name", type=str, help="Specific GPU model")
    search_parser.add_argument("--config", type=str, choices=RECOMMENDED_CONFIGS.keys(),
                               help="Use a recommended configuration")
    
    # Launch command
    launch_parser = subparsers.add_parser("launch", help="Rent and configure an instance")
    launch_parser.add_argument("--offer_id", type=int, required=True, help="Offer ID from search")
    launch_parser.add_argument("--dataset_url", type=str, help="URL to download training package")
    launch_parser.add_argument("--hf_token", type=str, help="HuggingFace token")
    launch_parser.add_argument("--disk_size", type=int, default=50, help="Disk size in GB")
    
    # List instances command
    subparsers.add_parser("list", help="List all running instances")
    
    # Status command
    status_parser = subparsers.add_parser("status", help="Check instance status")
    status_parser.add_argument("--instance_id", type=int, required=True, help="Instance ID")
    
    # Copy command
    copy_parser = subparsers.add_parser("copy", help="Copy files to/from instance")
    copy_parser.add_argument("--instance_id", type=int, required=True, help="Instance ID")
    copy_parser.add_argument("--local", type=str, required=True, help="Local file path")
    copy_parser.add_argument("--remote", type=str, default="/workspace/", help="Remote path on instance")
    copy_parser.add_argument("--download", action="store_true", help="Download from instance (default: upload)")
    
    # Execute command
    exec_parser = subparsers.add_parser("exec", help="Execute command on instance via SSH")
    exec_parser.add_argument("--instance_id", type=int, required=True, help="Instance ID")
    exec_parser.add_argument("--cmd", type=str, required=True, help="Command to execute")
    
    # Destroy command
    destroy_parser = subparsers.add_parser("destroy", help="Destroy/stop an instance")
    destroy_parser.add_argument("--instance_id", type=int, required=True, help="Instance ID")
    
    # Recommend command
    subparsers.add_parser("recommend", help="Show recommended GPU configurations")
    
    # Full workflow command
    workflow_parser = subparsers.add_parser("workflow", help="Show complete training workflow")
    
    args = parser.parse_args()
    
    # Check API key
    if not os.environ.get("VASTAI_API_KEY"):
        print("WARNING: VASTAI_API_KEY not set. Some commands may fail.")
        print("Set it with: $env:VASTAI_API_KEY='your_api_key' (PowerShell)")
        print("         or: set VASTAI_API_KEY=your_api_key (CMD)")
    
    if args.command == "search":
        # Use recommended config if specified
        if args.config:
            config = RECOMMENDED_CONFIGS[args.config]
            args.min_gpu_ram = config["min_gpu_ram"]
            args.max_price = config["max_price"]
            args.gpu_name = config.get("gpu_name")
            print(f"Using {args.config} configuration: {config['description']}")
        
        instances = search_instances(
            min_gpu_ram=args.min_gpu_ram,
            max_price=args.max_price,
            gpu_name=args.gpu_name,
        )
        print_instances(instances)
        
    elif args.command == "launch":
        onstart = generate_onstart_script(
            dataset_url=args.dataset_url,
            hf_token=args.hf_token,
        )
        
        result = create_instance(
            instance_id=args.offer_id,
            disk_size=args.disk_size,
            onstart_cmd=onstart,
        )
        print(result)
        
    elif args.command == "list":
        instances = list_instances()
        print_running_instances(instances)
        
    elif args.command == "status":
        status = get_instance_status(args.instance_id)
        print(json.dumps(status, indent=2))
        print(f"\nSSH: {ssh_command(args.instance_id)}")
        
    elif args.command == "copy":
        if args.download:
            copy_files_from_instance(args.instance_id, args.remote, args.local)
        else:
            copy_files_to_instance(args.instance_id, args.local, args.remote)
            
    elif args.command == "exec":
        output = execute_on_instance(args.instance_id, args.cmd)
        print(output)
        
    elif args.command == "destroy":
        destroy_instance(args.instance_id)
        
    elif args.command == "recommend":
        print_recommendations()
        
    elif args.command == "workflow":
        print_workflow()
        
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
