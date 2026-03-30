from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from tests.adapters import (
    get_adamw_cls,
    get_tokenizer,
    run_cross_entropy,
    run_get_batch,
    run_get_lr_cosine_schedule,
    run_gradient_clipping,
    run_train_bpe,
    run_transformer_lm,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small transformer LM (MVP).")
    parser.add_argument("--train_text", type=Path, default=Path("data/TinyStoriesV2-GPT4-train.txt"))
    parser.add_argument("--valid_text", type=Path, default=Path("data/TinyStoriesV2-GPT4-valid.txt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/mvp_checkpoint.pt"))
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--vocab_size", type=int, default=8000)
    parser.add_argument("--special_token", type=str, default="<|endoftext|>")

    parser.add_argument("--context_length", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_iters", type=int, default=2000)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--eval_steps", type=int, default=20)

    parser.add_argument("--max_lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_iters", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.95)
    parser.add_argument("--adam_eps", type=float, default=1e-8)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--max_train_chars", type=int, default=2_000_000)
    parser.add_argument("--max_valid_chars", type=int, default=200_000)
    parser.add_argument("--max_train_tokens", type=int, default=2_000_000)
    parser.add_argument("--max_valid_tokens", type=int, default=200_000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def init_weights(args: argparse.Namespace, device: torch.device) -> dict[str, torch.nn.Parameter]:
    weights: dict[str, torch.nn.Parameter] = {}
    scale = 0.02

    weights["token_embeddings.weight"] = torch.nn.Parameter(
        torch.randn(args.vocab_size, args.d_model, device=device) * scale
    )

    for layer_idx in range(args.num_layers):
        prefix = f"layers.{layer_idx}."
        weights[f"{prefix}attn.q_proj.weight"] = torch.nn.Parameter(
            torch.randn(args.d_model, args.d_model, device=device) * scale
        )
        weights[f"{prefix}attn.k_proj.weight"] = torch.nn.Parameter(
            torch.randn(args.d_model, args.d_model, device=device) * scale
        )
        weights[f"{prefix}attn.v_proj.weight"] = torch.nn.Parameter(
            torch.randn(args.d_model, args.d_model, device=device) * scale
        )
        weights[f"{prefix}attn.output_proj.weight"] = torch.nn.Parameter(
            torch.randn(args.d_model, args.d_model, device=device) * scale
        )

        weights[f"{prefix}ln1.weight"] = torch.nn.Parameter(torch.ones(args.d_model, device=device))
        weights[f"{prefix}ln2.weight"] = torch.nn.Parameter(torch.ones(args.d_model, device=device))

        weights[f"{prefix}ffn.w1.weight"] = torch.nn.Parameter(
            torch.randn(args.d_ff, args.d_model, device=device) * scale
        )
        weights[f"{prefix}ffn.w2.weight"] = torch.nn.Parameter(
            torch.randn(args.d_model, args.d_ff, device=device) * scale
        )
        weights[f"{prefix}ffn.w3.weight"] = torch.nn.Parameter(
            torch.randn(args.d_ff, args.d_model, device=device) * scale
        )

    weights["ln_final.weight"] = torch.nn.Parameter(torch.ones(args.d_model, device=device))
    weights["lm_head.weight"] = torch.nn.Parameter(torch.randn(args.vocab_size, args.d_model, device=device) * scale)
    return weights


def save_checkpoint(
    output_path: Path,
    args: argparse.Namespace,
    weights: dict[str, torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    iteration: int,
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable_weights = {k: v.detach().cpu() for k, v in weights.items()}
    torch.save(
        {
            "iteration": iteration,
            "config": {
                "vocab_size": args.vocab_size,
                "context_length": args.context_length,
                "d_model": args.d_model,
                "num_layers": args.num_layers,
                "num_heads": args.num_heads,
                "d_ff": args.d_ff,
                "rope_theta": args.rope_theta,
                "special_token": args.special_token,
            },
            "weights": serializable_weights,
            "optimizer": optimizer.state_dict(),
            "tokenizer": {"vocab": vocab, "merges": merges},
        },
        output_path,
    )


@torch.no_grad()
def estimate_loss(
    args: argparse.Namespace,
    weights: dict[str, torch.nn.Parameter],
    dataset: np.ndarray,
    device: str,
) -> float:
    losses: list[float] = []
    for _ in range(args.eval_steps):
        x, y = run_get_batch(dataset=dataset, batch_size=args.batch_size, context_length=args.context_length, device=device)
        logits = run_transformer_lm(
            vocab_size=args.vocab_size,
            context_length=args.context_length,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            rope_theta=args.rope_theta,
            weights=weights,
            in_indices=x,
        )
        loss = run_cross_entropy(logits.view(-1, args.vocab_size), y.view(-1))
        losses.append(float(loss.item()))
    return sum(losses) / len(losses)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA requested but current torch build has no CUDA support. Falling back to CPU.")
        print("[hint] Install a CUDA build of torch in this uv environment to use GPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"[info] device={device}")

    print("[step] loading text...")
    train_text = args.train_text.read_text(encoding="utf-8")
    valid_text = args.valid_text.read_text(encoding="utf-8") if args.valid_text.exists() else ""
    if args.max_train_chars > 0:
        train_text = train_text[: args.max_train_chars]
    if valid_text and args.max_valid_chars > 0:
        valid_text = valid_text[: args.max_valid_chars]

    print("[step] training tokenizer...")
    vocab, merges = run_train_bpe(
        input_path=args.train_text,
        vocab_size=args.vocab_size,
        special_tokens=[args.special_token],
    )
    tokenizer = get_tokenizer(vocab=vocab, merges=merges, special_tokens=[args.special_token])

    print("[step] encoding dataset...")
    train_ids = tokenizer.encode(train_text)
    valid_ids = tokenizer.encode(valid_text) if valid_text else []

    if args.max_train_tokens > 0:
        train_ids = train_ids[: args.max_train_tokens]
    if valid_ids and args.max_valid_tokens > 0:
        valid_ids = valid_ids[: args.max_valid_tokens]

    train_data = np.asarray(train_ids, dtype=np.int64)
    valid_data = np.asarray(valid_ids, dtype=np.int64) if valid_ids else np.asarray([], dtype=np.int64)

    if train_data.shape[0] <= args.context_length + 1:
        raise RuntimeError("train tokens are too short; increase --max_train_chars or reduce --context_length")

    print(f"[info] train_tokens={train_data.shape[0]} valid_tokens={valid_data.shape[0]}")

    print("[step] init model weights...")
    weights = init_weights(args, device)
    optimizer = get_adamw_cls()(
        weights.values(),
        lr=args.max_lr,
        weight_decay=args.weight_decay,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
    )

    print("[step] start training...")
    start_time = time.time()
    for it in range(args.max_iters):
        lr = run_get_lr_cosine_schedule(
            it=it,
            max_learning_rate=args.max_lr,
            min_learning_rate=args.min_lr,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.max_iters,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = run_get_batch(
            dataset=train_data,
            batch_size=args.batch_size,
            context_length=args.context_length,
            device=str(device),
        )

        logits = run_transformer_lm(
            vocab_size=args.vocab_size,
            context_length=args.context_length,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            rope_theta=args.rope_theta,
            weights=weights,
            in_indices=x,
        )
        loss = run_cross_entropy(logits.view(-1, args.vocab_size), y.view(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        run_gradient_clipping(weights.values(), args.grad_clip)
        optimizer.step()

        if it % args.log_interval == 0 or it == args.max_iters - 1:
            elapsed = time.time() - start_time
            print(f"iter={it:5d} lr={lr:.6f} loss={loss.item():.4f} elapsed={elapsed:.1f}s")

        if valid_data.shape[0] > args.context_length + 1 and (it % args.eval_interval == 0 or it == args.max_iters - 1):
            val_loss = estimate_loss(args=args, weights=weights, dataset=valid_data, device=str(device))
            print(f"[eval] iter={it:5d} val_loss={val_loss:.4f}")

    print("[step] saving checkpoint...")
    save_checkpoint(
        output_path=args.output,
        args=args,
        weights=weights,
        optimizer=optimizer,
        iteration=args.max_iters,
        vocab=vocab,
        merges=merges,
    )
    print(f"[done] saved to {args.output}")


if __name__ == "__main__":
    main()
