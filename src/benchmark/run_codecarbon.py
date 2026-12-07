import gc
import time
from pathlib import Path
import pandas as pd
import torch
from codecarbon import EmissionsTracker
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_CSV = ROOT_DIR / "data" / "raw" / "empirical_benchmarks.csv"

MODELS_TO_BENCHMARK = [
    {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "params_billions": 0.5, "quality_score": 31.5},
    {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "params_billions": 1.5, "quality_score": 36.8},
]

PROMPTS = [
    "Explique en trois points pourquoi le choix de la région cloud impacte l'empreinte carbone d'un LLM.",
    "Rédige une requête SQL calculant le coût moyen par utilisateur actif sur les 30 derniers jours.",
    "Quels sont les principaux compromis entre quantification 4-bit et précision FP16 en inférence ?",
]


def benchmark_cpu(model_info: dict) -> dict:
    model_id = model_info["model_id"]
    print(f"\n--- Benchmark CPU en cours : {model_id} ---")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()

    total_tokens = 0
    total_seconds = 0.0
    ttft_list = []

    tracker = EmissionsTracker(project_name=model_id, log_level="error", save_to_file=False)
    tracker.start()

    for prompt in PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt")

        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=1, do_sample=False)
        t_first = time.perf_counter()
        ttft_list.append((t_first - t0) * 1000)

        t_start = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
        t_end = time.perf_counter()

        gen_tokens = out.shape[1] - inputs["input_ids"].shape[1]
        total_tokens += gen_tokens
        total_seconds += (t_end - t_start)

    tracker.stop()
    energy_kwh = tracker.final_emissions_data.energy_consumed
    energy_wh_per_1k = (energy_kwh * 1000.0) / (total_tokens / 1000.0)

    del model, tokenizer
    gc.collect()

    return {
        "model_id": model_id,
        "architecture": "Qwen2ForCausalLM",
        "params_billions": model_info["params_billions"],
        "precision_dtype": "float32",
        "quality_score": model_info["quality_score"],
        "gpu_id": "CPU_XEON_8VCPU",
        "tokens_per_second": round(total_tokens / total_seconds, 2),
        "ttft_ms": round(sum(ttft_list) / len(ttft_list), 1),
        "energy_wh_per_1k_tokens": round(energy_wh_per_1k, 4),
    }


def main() -> None:
    df_empirical = pd.DataFrame([benchmark_cpu(m) for m in MODELS_TO_BENCHMARK])
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_empirical.to_csv(OUTPUT_CSV, index=False)
    print(f"Benchmark sauvegardé dans {OUTPUT_CSV}")


if __name__ == "__main__":
    main()