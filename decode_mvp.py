from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tests.adapters import get_tokenizer, run_softmax, run_transformer_lm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decode text from a trained MVP checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/mvp_checkpoint.pt"))
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max_new_tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def sample_next_id(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits).item())

    scaled = logits / temperature
    if top_k > 0 and top_k < scaled.shape[-1]:
        top_values, _ = torch.topk(scaled, k=top_k)
        threshold = top_values[-1]
        scaled = torch.where(scaled < threshold, torch.full_like(scaled, float("-inf")), scaled)

    probs = run_softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")

    cfg = ckpt["config"]
    vocab = ckpt["tokenizer"]["vocab"]
    merges = ckpt["tokenizer"]["merges"]
    special_token = cfg["special_token"]

    tokenizer = get_tokenizer(vocab=vocab, merges=merges, special_tokens=[special_token])

    device = torch.device(args.device)
    weights = {k: v.to(device) for k, v in ckpt["weights"].items()}

    ids = tokenizer.encode(args.prompt)
    if not ids:
        ids = tokenizer.encode(" ")

    for _ in range(args.max_new_tokens):
        context = ids[-cfg["context_length"] :]
        x = torch.tensor([context], dtype=torch.long, device=device)

        with torch.no_grad():
            logits = run_transformer_lm(
                vocab_size=cfg["vocab_size"],
                context_length=cfg["context_length"],
                d_model=cfg["d_model"],
                num_layers=cfg["num_layers"],
                num_heads=cfg["num_heads"],
                d_ff=cfg["d_ff"],
                rope_theta=cfg["rope_theta"],
                weights=weights,
                in_indices=x,
            )
            next_logits = logits[0, -1]

        next_id = sample_next_id(next_logits, temperature=args.temperature, top_k=args.top_k)
        ids.append(next_id)

    generated = tokenizer.decode(ids)
    print("=" * 30)
    print("PROMPT:")
    print(args.prompt)
    print("-" * 30)
    print("GENERATED:")
    print(generated)
    print("=" * 30)


if __name__ == "__main__":
    main()
