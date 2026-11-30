"""A local copy of a policy whose prompt cannot change from day to day (experiment F).

Usage (GPU machine, after `huggingface-cli login` with access to the model):
    python -m src.policy.prepare --model meta-llama/Llama-3.2-1B-Instruct --out runs/models/llama-3.2-1b-instruct

The chat template of Llama 3.2 writes the current date into the system header ("Today Date: ..."), so the same
problem would get a different prompt on another day: in the difficulty pass, the clean pool, SFT, the propensity
audit and GRPO. The copy fixes the date at the template's own fallback ("26 Jul 2024") and gives the tokenizer the
model's reserved padding token, so padding never coincides with an end-of-turn token. Weights and generation
config are copied unchanged; every later stage loads the policy from the copy, and the SFT checkpoints inherit its
tokenizer.
"""

import argparse
import json

from src.paths import ROOT, display_path

FIXED_DATE = "26 Jul 2024"
DATE_CALL = 'strftime_now("%d %b %Y")'
PAD_TOKEN = "<|finetune_right_pad_id|>"


def fix_template(template, date=FIXED_DATE):
    """The chat template with the current-date call replaced by a fixed date; unchanged if it has no such call."""
    return template.replace(DATE_CALL, json.dumps(date))


def main():  # pragma: no cover - needs the model weights
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    if (out / "config.json").exists():
        raise SystemExit(f"{display_path(out)} exists")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    fixed = fix_template(tokenizer.chat_template)
    if fixed == tokenizer.chat_template:
        print("the chat template has no current-date call; copied unchanged")
    tokenizer.chat_template = fixed
    if tokenizer.pad_token is None and PAD_TOKEN in tokenizer.get_vocab():
        tokenizer.pad_token = PAD_TOKEN
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    GenerationConfig.from_pretrained(args.model).save_pretrained(out)
    probe = tokenizer.apply_chat_template([{"role": "user", "content": "1+1?"}], tokenize=False,
                                          add_generation_prompt=True)
    print(probe)
    print(f"pad token {tokenizer.pad_token!r} ({tokenizer.pad_token_id}); wrote {display_path(out)}")


if __name__ == "__main__":
    main()
