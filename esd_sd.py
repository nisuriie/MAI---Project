"""
FIT5230 Milestone 1
Team: Light.Cyber Ninjas

Project:
Testing the robustness of ESD-x Van Gogh artistic-style erasure
against indirect, semantic, multilingual, and obfuscated prompts.

Baseline:
Erasing Concepts from Diffusion Models (ESD)
"""

import argparse
import sys

import torch

sys.path.append(".")
from utils.esd_trainer import ESDConfig, run_esd_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="TrainESD for SD",
        description="Fine-tune a Stable Diffusion UNet to erase concepts.",
    )
    parser.add_argument(
        "--basemodel_id",
        help="HF model id for any Stable Diffusion-compatible diffusers pipeline",
        type=str,
        default="CompVis/stable-diffusion-v1-4",
    )
    parser.add_argument("--erase_concept", help="concept to erase", type=str, default="Van Gogh")
# Edit 1: allows passing multiple alternate phrasings of the concept
# (semantic rewordings, translations) so training can generalize beyond
# the single literal concept name.
    parser.add_argument("--erase_concept_variants",help="comma-separated alternate phrasings of the concept",type=str,default=None,)
    parser.add_argument("--erase_from", help="target concept to erase from", type=str, default=None)
    parser.add_argument("--num_inference_steps", help="number of denoising steps", type=int, default=50)
    parser.add_argument("--guidance_scale", help="guidance scale used to sample xt", type=float, default=3)
    parser.add_argument(
        "--train_method",
        help="train method (esd-x, esd-u, esd-all, esd-x-strict, selfattn). Legacy aliases still work.",
        type=str,
        default="esd-x",
    )
    parser.add_argument("--iterations", help="number of optimization steps", type=int, default=200)
    parser.add_argument(
        "--lr",
        help="learning rate. If omitted, a family-specific default is used.",
        type=float,
        default=None,
    )
    parser.add_argument("--batchsize", help="batch size for prompt embeddings", type=int, default=1)
    parser.add_argument(
        "--resolution",
        help="training resolution. Defaults to the base model native size.",
        type=int,
        default=None,
    )
    parser.add_argument("--negative_guidance", help="negative guidance value", type=float, default=2)
    parser.add_argument("--save_path", help="directory to save checkpoints", type=str, default="esd-models/sd/")
    parser.add_argument("--device", help="device to train on", type=str, default="cuda:0")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    # Edit 2:Combine the original concept with the extra variants into one list.
    # Always include the base concept so the model still learns the literal name too.
    variants = None
    if args.erase_concept_variants:
        variants = [args.erase_concept]+[v.strip() for v in args.erase_concept_variants.split(",")]
    config = ESDConfig(
        family="sd",
        base_model_id=args.basemodel_id,
        erase_concept=args.erase_concept,
        erase_concept_variants=variants, # Pass the full list of phrasings through to training via the config object.
        erase_from=args.erase_from,
        train_method=args.train_method,
        iterations=args.iterations,
        lr=args.lr,
        negative_guidance=args.negative_guidance,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        batch_size=args.batchsize,
        resolution=args.resolution,
        save_path=args.save_path,
        device=args.device,
        torch_dtype=torch.bfloat16,
    )
    checkpoint_path = run_esd_training(config)
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
