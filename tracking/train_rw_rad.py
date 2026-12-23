import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch.distributed as dist


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.train.rw_rad_train_script import run_rw_rad_training


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the LWTTrack B224 student with RW-RAD and a frozen L224 teacher"
    )
    parser.add_argument("--script", default="lwttrack")
    parser.add_argument("--config", default="lwttrack_student")
    parser.add_argument("--save_dir", default=".")
    parser.add_argument("--mode", choices=("single", "multiple"), default="single")
    parser.add_argument("--nproc_per_node", type=int, default=1)
    parser.add_argument("--use_lmdb", type=int, choices=(0, 1), default=0)
    parser.add_argument("--use_wandb", type=int, choices=(0, 1), default=0)
    parser.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    return parser.parse_args(argv)


def _distributed_command(args):
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(args.nproc_per_node),
        str(Path(__file__).resolve()),
        "--script",
        args.script,
        "--config",
        args.config,
        "--save_dir",
        args.save_dir,
        "--mode",
        "single",
        "--use_lmdb",
        str(args.use_lmdb),
        "--use_wandb",
        str(args.use_wandb),
    ]


def main(argv=None):
    args = parse_args(argv)
    if args.script != "lwttrack":
        raise ValueError("RW-RAD supports only --script lwttrack")
    if args.mode == "multiple":
        subprocess.run(_distributed_command(args), check=True, cwd=REPO_ROOT)
        return

    local_rank = args.local_rank
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    run_rw_rad_training(
        config_name=args.config,
        save_dir=args.save_dir,
        local_rank=local_rank,
        use_lmdb=bool(args.use_lmdb),
    )


if __name__ == "__main__":
    main()
