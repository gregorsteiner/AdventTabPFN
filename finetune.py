"""Fine-tunes the pretrained nanoTabPFN with a penalty on the one-step martingale drift.

Loss: cross-entropy + lam * mean((n * drift)^2), where n is the context size and drift is the expected
change of the predictions if one row with an outcome drawn from the model itself joins the context.

Usage: python finetune.py --lam 1    # saves checkpoints/finetuned_lam1.pt
"""

import argparse
import time

import schedulefree
import torch
from torch import nn

from train import CHECKPOINT, PriorDumpDataLoader, load_model

PRETRAINING_TABLES = 80_000  # used by train.py (2500 steps with 32 tables)
VALIDATION_START = 290_000


def loss_terms(model, x, y, n, penalty_tables=None):
    """Cross-entropy and mean squared scaled drift for tables with n context rows.

    The drift needs two more forward passes, so it can be restricted to the first penalty_tables tables."""
    y_context = y[:, :n]
    logits = model((x, y_context), train_test_split_index=n)
    cross_entropy = nn.functional.cross_entropy(logits.flatten(0, 1), y[:, n:].flatten().long())

    if penalty_tables == 0:
        return cross_entropy, torch.zeros(())
    x, y_context, logits = x[:penalty_tables], y_context[:penalty_tables], logits[:penalty_tables]

    # the first held-out row joins the context with either outcome, weighted by its own prediction
    def updated(outcome):
        new = torch.full_like(y_context[:, :1], outcome)
        out = model((x, torch.cat((y_context, new), dim=1)), train_test_split_index=n + 1)
        return out.softmax(-1)[..., 1]

    p = logits.softmax(-1)[..., 1]
    pi = p[:, :1]
    drift = pi * updated(1.0) + (1 - pi) * updated(0.0) - p[:, 1:]
    return cross_entropy, ((n * drift) ** 2).mean()


def batches(path, start, steps, batch_size=32):
    loader = PriorDumpDataLoader(path, num_steps=steps, batch_size=batch_size, device="cpu")
    loader.pointer = start
    for batch in loader:
        yield batch["x"], batch["y"], batch["train_test_split_index"]


@torch.no_grad()
def validate(model, path, steps=30):
    """Average loss terms over tables that are not used for training."""
    terms = [torch.stack(loss_terms(model, *b)) for b in batches(path, VALIDATION_START, steps)]
    return torch.stack(terms).mean(0).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam", type=float, default=1.0, help="weight of the drift penalty")
    parser.add_argument("--penalty-tables", type=int, default=8, help="tables per batch of 32 used for the penalty")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data", default="data/300k_150x5_2.h5")
    parser.add_argument("--init", default=CHECKPOINT, help="weights to start from")
    parser.add_argument("--out", default=None, help="default: checkpoints/finetuned_lam<lam>.pt")
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    out = args.out or f"checkpoints/finetuned_lam{args.lam:g}.pt"
    if args.threads:
        torch.set_num_threads(args.threads)

    model = load_model(args.init)
    print("validation before: cross-entropy %.4f | drift penalty %.5f" % tuple(validate(model, args.data)), flush=True)
    optimizer = schedulefree.AdamWScheduleFree(model.parameters(), lr=args.lr, weight_decay=0.0)
    model.train()
    optimizer.train()
    start = time.time()
    for step, batch in enumerate(batches(args.data, PRETRAINING_TABLES, args.steps), 1):
        cross_entropy, penalty = loss_terms(model, *batch, args.penalty_tables if args.lam > 0 else 0)
        (cross_entropy + args.lam * penalty).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        if step % 25 == 0:
            print(f"step {step} | {time.time() - start:.0f}s | cross-entropy {cross_entropy.item():.4f} | "
                  f"drift penalty {penalty.item():.5f}", flush=True)
    # the schedule-free optimizer uses averaged weights for prediction
    model.eval()
    optimizer.eval()
    print("validation after:  cross-entropy %.4f | drift penalty %.5f" % tuple(validate(model, args.data)), flush=True)
    torch.save(model.state_dict(), out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
