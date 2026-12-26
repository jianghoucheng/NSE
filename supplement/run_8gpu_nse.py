"""8-GPU sequential knowledge editing experiment runner for NSE (ACL 2025).

Runs official NSE, MEMIT_seq, AlphaEdit, and NSE component ablations on
Llama-3-8B-Instruct (2,000 sequential edits, batch size 100) using the
repository's unmodified editing algorithms and CounterFact / ZsRE evaluators.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

from AlphaEdit import AlphaEditHyperParams, apply_AlphaEdit_to_model
from AlphaEdit.AlphaEdit_main import get_cov as alpha_get_cov
from dsets import (
    AttributeSnippets,
    MENDQADataset,
    MultiCounterFactDataset,
    get_tfidf_vectorizer,
)
from experiments.py.eval_utils_counterfact import compute_rewrite_quality_counterfact
from experiments.py.eval_utils_zsre import compute_rewrite_quality_zsre
from memit import MEMITHyperParams
from memit.memit_seq_main import apply_memit_seq_to_model
from nse import NSEHyperParams, apply_nse_to_model
from nse.compute_z import compute_z
from nse.nse_main import get_context_templates
from util import nethook
from util.globals import DATA_DIR, HPARAMS_DIR, KV_DIR, RESULTS_DIR

DEFAULT_MODEL_PATH = (
    "/root/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/"
    "snapshots/53346005fb0ef11d3b6a83b12c895cca40156b6c"
)


def load_model_and_tokenizer(model_path: str):
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).cuda()
    model.eval()
    # Align _name_or_path with precomputed Llama3-8B Wikipedia covariance stats
    # and official Llama tokenization checks in eval_utils_*.py.
    model.config._name_or_path = "Meta-Llama-3-8B-Instruct"
    return model, tok


def load_dataset(ds_name: str, tok, limit: int):
    if ds_name == "mcf":
        return MultiCounterFactDataset(DATA_DIR, tok=tok, size=limit)
    if ds_name == "zsre":
        return MENDQADataset(DATA_DIR, tok=tok, size=limit)
    raise ValueError(f"Unsupported dataset: {ds_name}")


def get_fixed_context_templates(model, tok) -> List[List[str]]:
    cache_file = KV_DIR / "Meta-Llama-3-8B-Instruct_context_templates.json"
    if cache_file.exists():
        import nse.nse_main as nse_mod
        import memit.memit_seq_main as memit_mod
        import AlphaEdit.AlphaEdit_main as alpha_mod

        templates = json.loads(cache_file.read_text())
        nse_mod.CONTEXT_TEMPLATES_CACHE = templates
        memit_mod.CONTEXT_TEMPLATES_CACHE = templates
        alpha_mod.CONTEXT_TEMPLATES_CACHE = templates
        return templates
    torch.manual_seed(42)
    templates = get_context_templates(model, tok)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(templates, indent=2))
    os.replace(tmp, cache_file)
    return templates


def get_alpha_projector(model, tok, layer: int, hparams: AlphaEditHyperParams):
    cov = alpha_get_cov(
        model,
        tok,
        hparams.rewrite_module_tmp.format(layer),
        hparams.mom2_dataset,
        hparams.mom2_n_samples,
        hparams.mom2_dtype,
        force_recompute=False,
    ).cuda()
    U, S, _ = torch.linalg.svd(cov, full_matrices=False)
    threshold = hparams.nullspace_threshold
    small_singular_indices = (S < threshold).nonzero(as_tuple=True)[0]
    print(f"[AlphaEdit] layer={layer} small_singular_count={len(small_singular_indices)}", flush=True)
    proj = (U[:, small_singular_indices] @ U[:, small_singular_indices].T).cpu()
    del cov, U, S
    torch.cuda.empty_cache()
    return proj


def precompute_kv(args):
    t0 = time.time()
    model, tok = load_model_and_tokenizer(args.model_path)
    ds = load_dataset(args.ds_name, tok, args.limit)
    hparams = NSEHyperParams.from_json(HPARAMS_DIR / "NSE" / "Llama3-8B.json")
    templates = get_fixed_context_templates(model, tok)
    z_layer = hparams.layers[-1]
    cache_template = (
        KV_DIR
        / f"Meta-Llama-3-8B-Instruct_{args.ds_name}_layer_{{}}_{{}}_case_{{}}.npz"
    )

    total = len(ds)
    done = 0
    skipped = 0
    for idx in range(args.gpu_id, total, args.num_gpus):
        record = ds[idx]
        case_id = record["case_id"]
        cache_fname = Path(
            str(cache_template).format(z_layer, hparams.clamp_norm_factor, case_id)
        )
        if cache_fname.exists():
            skipped += 1
            continue
        req = deepcopy({"case_id": case_id, **record["requested_rewrite"]})
        if req["target_new"]["str"][0] != " ":
            req["target_new"]["str"] = " " + req["target_new"]["str"]
        cur_z = compute_z(model, tok, req, hparams, z_layer, templates)
        cache_fname.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_fname, v_star=cur_z.detach().cpu().numpy())
        done += 1
        if done % 25 == 0:
            elapsed = time.time() - t0
            print(
                f"[KV gpu={args.gpu_id} ds={args.ds_name}] computed={done} skipped={skipped} elapsed={elapsed:.1f}s",
                flush=True,
            )
    print(
        f"[KV gpu={args.gpu_id} ds={args.ds_name}] FINISHED computed={done} skipped={skipped} total_s={time.time() - t0:.1f}",
        flush=True,
    )


def summarize_records(ds_name: str, cases: List[Dict]) -> Dict:
    metrics: Dict[str, List[float]] = {}
    for item in cases:
        post = item["post"]
        if ds_name == "mcf":
            metrics.setdefault("efficacy", []).append(
                float(np.mean([x["target_true"] > x["target_new"] for x in post["rewrite_prompts_probs"]]))
            )
            metrics.setdefault("generalization", []).append(
                float(np.mean([x["target_true"] > x["target_new"] for x in post["paraphrase_prompts_probs"]]))
            )
            metrics.setdefault("specificity", []).append(
                float(np.mean([x["target_true"] < x["target_new"] for x in post["neighborhood_prompts_probs"]]))
            )
            if "ngram_entropy" in post:
                metrics.setdefault("fluency", []).append(float(post["ngram_entropy"]))
            if "reference_score" in post:
                metrics.setdefault("consistency", []).append(float(post["reference_score"]))
        else:
            metrics.setdefault("efficacy", []).append(float(np.mean(post["rewrite_prompts_correct"])))
            metrics.setdefault("generalization", []).append(float(np.mean(post["paraphrase_prompts_correct"])))
            metrics.setdefault("specificity", []).append(float(np.mean(post["neighborhood_prompts_correct"])))

    summary = {}
    for key, vals in metrics.items():
        arr = np.asarray(vals, dtype=np.float64) * 100.0
        n = len(arr)
        mean = float(arr.mean())
        sd = float(arr.std(ddof=1)) if n > 1 else 0.0
        se = float(sd / np.sqrt(n)) if n > 0 else 0.0
        summary[key] = {
            "n": n,
            "mean": round(mean, 4),
            "sd": round(sd, 4),
            "se": round(se, 4),
            "formatted": f"{mean:.2f}±{se:.2f}",
        }
    return summary


def preload_cov_cache(hparams):
    import AlphaEdit.AlphaEdit_main as alpha_mod
    import memit.memit_seq_main as memit_mod
    import nse.nse_main as nse_mod

    stats_dir = Path("data/stats/Meta-Llama-3-8B-Instruct/wikipedia_stats")
    for layer in hparams.layers:
        layer_name = hparams.rewrite_module_tmp.format(layer)
        key = ("Meta-Llama-3-8B-Instruct", layer_name)
        npz_path = stats_dir / f"{layer_name}_float32_mom2_100000.npz"
        with np.load(npz_path) as data:
            mom2 = torch.from_numpy(data["mom2.mom2"]).float()
            count = float(data["mom2.count"])
            cov = (mom2 / count).to("cpu")
        nse_mod.COV_CACHE[key] = cov
        memit_mod.COV_CACHE[key] = cov
        alpha_mod.COV_CACHE[key] = cov
    print(f"Preloaded 100K Wikipedia mom2 stats for layers {hparams.layers}", flush=True)


def run_experiment(args):
    t_start = time.time()
    out_dir = RESULTS_DIR / "exp_8gpu" / args.exp_name
    if not args.exp_name or Path(args.exp_name).name != args.exp_name or args.exp_name in (".", ".."):
        raise ValueError("exp_name must be one directory name")
    out_dir.mkdir(parents=True, exist_ok=False)

    model, tok = load_model_and_tokenizer(args.model_path)
    ds = load_dataset(args.ds_name, tok, args.limit)
    get_fixed_context_templates(model, tok)

    if args.alg == "NSE":
        hparams = NSEHyperParams.from_json(HPARAMS_DIR / "NSE" / "Llama3-8B.json")
        if args.alpha is not None:
            hparams.alpha = args.alpha
        if args.upper_bound is not None:
            hparams.upper_bound = args.upper_bound
        if args.max_iterations is not None:
            hparams.max_iterations = args.max_iterations
        if args.neuron_threshold is not None:
            hparams.neuron_threshold = args.neuron_threshold
        apply_algo = apply_nse_to_model
    elif args.alg == "MEMIT_seq":
        hparams = MEMITHyperParams.from_json(HPARAMS_DIR / "MEMIT" / "Llama3-8B.json")
        apply_algo = apply_memit_seq_to_model
    elif args.alg == "AlphaEdit":
        hparams = AlphaEditHyperParams.from_json(HPARAMS_DIR / "AlphaEdit" / "Llama3-8B.json")
        apply_algo = apply_AlphaEdit_to_model
    else:
        raise ValueError(f"Unsupported alg: {args.alg}")

    params_dump = {
        "exp_name": args.exp_name,
        "actual_dataset_size": len(ds),
        "fluency_stride": args.fluency_stride,
        "argv": sys.argv[1:],
        "torch_version": str(torch.__version__),
        "alg": args.alg,
        "ds_name": args.ds_name,
        "limit": args.limit,
        "num_edits": args.num_edits,
        "skip_generation": args.skip_generation,
        "model_path": args.model_path,
        "hparams": hparams.__dict__,
    }
    (out_dir / "params.json").write_text(json.dumps(params_dump, indent=2))
    preload_cov_cache(hparams)
    print(f"[{args.exp_name}] Starting: alg={args.alg} ds={args.ds_name} limit={len(ds)} num_edits={args.num_edits}", flush=True)

    W_out = nethook.get_parameter(
        model, f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight"
    )
    cache_c = torch.zeros(
        (len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cpu"
    )
    P = None
    if args.alg == "AlphaEdit":
        P = torch.zeros(
            (len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cpu"
        )
        for i, layer in enumerate(hparams.layers):
            P[i, :, :] = get_alpha_projector(model, tok, layer, hparams)
    del W_out

    cache_template = str(
        KV_DIR / f"Meta-Llama-3-8B-Instruct_{args.ds_name}_layer_{{}}_{{}}_case_{{}}.npz"
    )

    t_edit_start = time.time()
    batch_times = []
    for start in range(0, len(ds), args.num_edits):
        chunk = [ds[i] for i in range(start, min(start + args.num_edits, len(ds)))]
        t_b = time.time()
        requests = [
            {"case_id": record["case_id"], **record["requested_rewrite"]}
            for record in chunk
        ]
        kwargs = dict(cache_template=cache_template, cache_c=cache_c)
        if args.alg == "AlphaEdit":
            kwargs["P"] = P
        model, cache_c = apply_algo(model, tok, requests, hparams, **kwargs)
        bt = time.time() - t_b
        batch_times.append(bt)
        print(
            f"[{args.exp_name}] Batch {start // args.num_edits + 1}/{(len(ds) + args.num_edits - 1) // args.num_edits} "
            f"({len(chunk)} edits) took {bt:.2f}s",
            flush=True,
        )
    edit_elapsed = time.time() - t_edit_start

    # Post-edit evaluation across all cases
    t_eval_start = time.time()
    snips = None
    vec = None
    has_snips = (
        args.ds_name == "mcf"
        and not args.skip_generation
        and (DATA_DIR / "attribute_snippets.json").is_file()
        and (DATA_DIR / "idf.npy").is_file()
        and (DATA_DIR / "tfidf_vocab.json").is_file()
    )
    if has_snips:
        snips = AttributeSnippets(DATA_DIR)
        vec = get_tfidf_vectorizer(DATA_DIR)

    eval_fn = (
        compute_rewrite_quality_counterfact
        if args.ds_name == "mcf"
        else compute_rewrite_quality_zsre
    )
    from experiments.py.eval_utils_counterfact import n_gram_entropy
    from util.generate import generate_fast

    cases = []
    cases_path = out_dir / "cases.jsonl"
    with cases_path.open("w") as f:
        for idx, record in enumerate(ds):
            post = eval_fn(model, tok, record, snips, vec)
            if (
                args.ds_name == "mcf"
                and not has_snips
                and not args.skip_generation
                and (idx % args.fluency_stride == 0)
            ):
                gen_texts = generate_fast(
                    model,
                    tok,
                    record["generation_prompts"],
                    n_gen_per_prompt=1,
                    max_out_len=100,
                )
                post["ngram_entropy"] = n_gram_entropy(gen_texts)
            # Keep compact numeric fields (drop bulky generated text to keep log tidy)
            compact_post = {k: v for k, v in post.items() if k not in ("text", "essence_text")}
            entry = {"case_id": record["case_id"], "post": compact_post}
            cases.append(entry)
            f.write(json.dumps(entry) + "\n")
            if (idx + 1) % 200 == 0 or idx + 1 == len(ds):
                f.flush()
                print(
                    f"[{args.exp_name}] Evaluated {idx + 1}/{len(ds)} cases in {time.time() - t_eval_start:.1f}s",
                    flush=True,
                )

    summary = {
        "exp_name": args.exp_name,
        "actual_dataset_size": len(ds),
        "fluency_stride": args.fluency_stride,
        "argv": sys.argv[1:],
        "torch_version": str(torch.__version__),
        "alg": args.alg,
        "ds_name": args.ds_name,
        "num_cases": len(cases),
        "num_edits": args.num_edits,
        "edit_seconds": round(edit_elapsed, 2),
        "eval_seconds": round(time.time() - t_eval_start, 2),
        "total_seconds": round(time.time() - t_start, 2),
        "hparams": {
            k: getattr(hparams, k)
            for k in ("alpha", "upper_bound", "max_iterations", "neuron_threshold", "layers", "mom2_update_weight")
            if hasattr(hparams, k)
        },
        "metrics": summarize_records(args.ds_name, cases),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{args.exp_name}] SUMMARY:\n{json.dumps(summary, indent=2)}", flush=True)


def summarize_all():
    exp_dir = RESULTS_DIR / "exp_8gpu"
    rows = []
    for p in sorted(exp_dir.glob("*/summary.json")):
        rows.append(json.loads(p.read_text()))
    (exp_dir / "exp_summary.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        m = r["metrics"]
        parts = " | ".join(f"{k}={v['formatted']}" for k, v in m.items())
        print(f"{r['exp_name']:28s} ({r['alg']:9s} {r['ds_name']:4s} n={r['num_cases']}): {parts}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["precompute_kv", "run", "summarize"], required=True)
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--ds_name", choices=["mcf", "zsre"], default="mcf")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--exp_name", default="nse_mcf")
    parser.add_argument("--alg", choices=["NSE", "MEMIT_seq", "AlphaEdit"], default="NSE")
    parser.add_argument("--num_edits", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--upper_bound", type=float, default=None)
    parser.add_argument("--max_iterations", type=int, default=None)
    parser.add_argument("--neuron_threshold", type=float, default=None)
    parser.add_argument("--skip_generation", action="store_true")
    parser.add_argument("--fluency_stride", type=int, default=1)
    args = parser.parse_args()

    if min(args.limit, args.num_edits, args.fluency_stride, args.num_gpus) < 1:
        parser.error("dataset limit, batch size, fluency stride and GPU count must be positive")
    if not (0 <= args.gpu_id < args.num_gpus):
        parser.error("GPU shard index out of range")
    if args.mode == "run" and args.alg == "NSE":
        if args.neuron_threshold is None or not 0 < args.neuron_threshold <= 1:
            parser.error("set --neuron_threshold in (0, 1] explicitly for NSE")
    if args.mode == "precompute_kv":
        precompute_kv(args)
    elif args.mode == "run":
        run_experiment(args)
    elif args.mode == "summarize":
        summarize_all()


if __name__ == "__main__":
    main()
