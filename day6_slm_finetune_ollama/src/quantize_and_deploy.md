# Day 6 — Quantization (GGUF) & Ollama Edge Deployment

These are shell steps (not Python) since GGUF conversion uses llama.cpp's
conversion tooling. Run on your own machine after `finetune_slm.py`
completes and produces `slm_lora_adapter/`.

## 1. Merge LoRA adapter into base model
```bash
pip install peft transformers
python -c "
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained('TinyLlama/TinyLlama-1.1B-Chat-v1.0')
model = PeftModel.from_pretrained(base, './slm_lora_adapter')
merged = model.merge_and_unload()
merged.save_pretrained('./merged_model')
AutoTokenizer.from_pretrained('TinyLlama/TinyLlama-1.1B-Chat-v1.0').save_pretrained('./merged_model')
"
```

## 2. Convert to GGUF using llama.cpp
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && pip install -r requirements.txt
python convert_hf_to_gguf.py ../merged_model --outfile ../product-slm-f16.gguf
./llama-quantize ../product-slm-f16.gguf ../product-slm-q4_k_m.gguf Q4_K_M
```

## 3. Deploy with Ollama
```bash
cat > Modelfile << 'MODELFILE'
FROM ./product-slm-q4_k_m.gguf
PARAMETER temperature 0.7
SYSTEM "You generate concise, appealing e-commerce product descriptions."
MODELFILE

ollama create product-slm -f Modelfile
ollama run product-slm "Write a description for a wireless bluetooth speaker, Brand_7, $49.99, rated 4.3/5"
```

## 4. Benchmark latency
```bash
time ollama run product-slm "Write a description for a leather wallet, Brand_2, $29.99, rated 4.1/5"
```
Record wall-clock time per generation as the edge-inference latency benchmark
(Day 6 deliverable: "Deployment Validation — Ollama-served model with inference latency benchmarks").
