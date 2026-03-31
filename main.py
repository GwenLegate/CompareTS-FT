import os
import torch
from huggingface_hub import login
from transformers import AutoModelForCausalLM, Qwen3ForCausalLM

BASE_MODEL_ID = "Qwen/Qwen3-0.6B"
_HERE = os.path.dirname(os.path.abspath(__file__))
FT_MODEL_ID = os.path.join(_HERE, "models", "Qwen3-0.6B-pretrain-normal_scale-uniform_bin-V512")
PT_MODEL_ID = os.path.join(_HERE, "models", "Qwen3-0.6B-random-normal_scale-uniform_bin-V512")


def get_model_dir():
    for path in [
        '/network/scratch/g/gwendolyne.legate/hf_models/',
        '/scratch/glegate/hf_models/',
        '/workspace/hf_models/',
    ]:
        if os.path.isdir(path):
            return path
    return None  # use default HF cache


def load_model(model_id, cache_dir=None, token=None):
    cls = Qwen3ForCausalLM if os.path.isdir(model_id) else AutoModelForCausalLM
    return cls.from_pretrained(
        model_id,
        cache_dir=cache_dir,
        torch_dtype=torch.float16,
        attn_implementation="eager",
        trust_remote_code=True,
        token=token,
    ).to('cpu')


def compute_weight_delta(model_a, model_b):
    """Returns {param_name: (b - a)} for all parameters."""
    sd_a = dict(model_a.named_parameters())
    sd_b = dict(model_b.named_parameters())

    assert set(sd_a.keys()) == set(sd_b.keys()), \
        "Models have different parameter sets."

    return {name: sd_b[name].data - sd_a[name].data for name in sd_a}


def summarize_deltas(label, deltas):
    print(f"\n=== {label} ===")
    print(f"{'Parameter':<60} {'L2 norm':>12} {'max |delta|':>12}")
    print("-" * 86)
    total_params = 0
    total_nonzero = 0
    for name, delta in deltas.items():
        n_params = delta.numel()
        n_nonzero = (delta != 0).sum().item()
        total_params += n_params
        total_nonzero += n_nonzero
        print(f"{name:<60} {delta.norm().item():>12.6f} {delta.abs().max().item():>12.6f}")
    print("-" * 86)
    print(f"Total parameters:  {total_params:,}")
    print(f"Non-zero deltas:   {total_nonzero:,}  ({100 * total_nonzero / total_params:.2f}%)")


if __name__ == '__main__':
    hf_token = os.environ["HF_TOKEN"]
    login(token=hf_token)

    cache_dir = get_model_dir()
    print(f"Using model cache dir: {cache_dir or '(default HuggingFace cache)'}")

    print(f"\nLoading base model:  {BASE_MODEL_ID}")
    base_model = load_model(BASE_MODEL_ID, cache_dir=cache_dir, token=hf_token)

    print(f"Loading FT model:    {FT_MODEL_ID}")
    ft_model = load_model(FT_MODEL_ID)

    print(f"Loading PT model:    {PT_MODEL_ID}")
    pt_model = load_model(PT_MODEL_ID)

    comparisons = [
        ("ft - base", base_model, ft_model,  "deltas_ft_vs_base.pt"),
        ("pt - base", base_model, pt_model,  "deltas_pt_vs_base.pt"),
        ("ft - pt",   pt_model,   ft_model,  "deltas_ft_vs_pt.pt"),
    ]

    for label, model_a, model_b, save_path in comparisons:
        print(f"\nComputing deltas: {label}...")
        deltas = compute_weight_delta(model_a, model_b)
        summarize_deltas(label, deltas)
        torch.save(deltas, save_path)
        print(f"Saved to: {save_path}")