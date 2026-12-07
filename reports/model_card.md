# Model Card: Qwen2.5-0.5B-Instruct-Agriculture-Stage-A

**Identifier:** `Qwen2.5-0.5B-Instruct-Agriculture-Stage-A` | **Base:** `Qwen/Qwen2.5-0.5B-Instruct` (494M)  
**Adapter:** LoRA PEFT (`models/adapters/qwen2.5-0.5b-stage-a/`) | **Status:** Research Prototype  
**Task:** Task 1 Multilingual Farmer Query Intent Parsing (JSON Extraction)  

---

## 1. Intended Use & Integration Boundary
- **Primary Use:** Extracts structured JSON (`crop`, `query_category`, `specific_entity`) from noisy multilingual farmer queries in Hindi, Gujarati, Marathi, and transliterated Roman Indic (Hinglish, Gujlish, Marlish).
- **Integration Boundary:** Documents the Stage A LoRA adapter for Task 1. The interactive CLI demo (`scripts/run_rag_pipeline.py`) uses deterministic `RuleBasedQueryParser` for sub-5 ms CPU speed; direct neural coupling is an architectural pathway. Directory `app/` is an initial stub (`__init__.py`); no web UI is implemented.
- **Scope:** Offline edge kiosks, mobile devices, and local servers without cloud dependency once weights are stored locally.

---

## 2. Out-of-Scope & Prohibited Applications
- **Direct Chemical Prescriptions:** Extracts entities only; never generates unverified chemical dosage prescriptions.
- **Medical, Veterinary, Financial Advice:** Strictly prohibited from human medical, animal veterinary, loan, or land tenure advice.
- **Regulatory Boundary:** Research prototype only; not a certified advisory authority. Software guardrails do not independently establish statutory CIBRC pesticide registration.

---

## 3. Training Data & Leakage Isolation
- **Corpus:** 25,000 working sample drawn deterministically from 42.1M raw KCC records, cleaned and deduplicated to 7,908 records (`data/interim/kcc_deduplicated.csv`), augmented with synthetic Devanagari and Gujarati queries.
- **Sanitization:** Cleaned via NFKC Unicode normalization, whitespace trimming, and string/Jaccard deduplication.
- **Benchmark Isolation:** 100% strict exclusion of all evaluation records (`query_parser_eval_100.csv` and `rag_eval_benchmark.json`).

---

## 4. Training Hyperparameters & Empirical Metrics
- **Configuration:** BFloat16 (`torch.bfloat16`) on `q_proj, k_proj, v_proj, o_proj`. Rank $r=8$, $\alpha=16$, dropout $0.05$.
- **Trainable Parameters:** **1,081,344** (**0.2184%** of 494M base parameters).
- **Environment:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM, `sm_86`) under `.venv-gpu` (`torch==2.14.1+cu130`).
- **Optimization:** AdamW ($	ext{LR}=2.0 \times 10^{-4}$, Cosine decay, Gradient clipping $1.0$).
- **Logged Metrics (`training_metrics.json`):** 1,909 steps ($4,113.62\text{ s} \approx 68.56\text{ min}$) at $3.71\text{ samples/s}$. Final train loss: **0.1009**; Final eval loss: **0.07197** (Step 1909). Peak VRAM: Allocated **1.43 GB** ($1,431.76\text{ MB}$), Reserved **3.61 GB** ($3,614.0\text{ MB}$).

---

## 5. Evaluation Summary (100-Query Protected Benchmark)
Evaluated on `evaluation/test_sets/query_parser_eval_100.csv` with strict format validation:

| Metric | Rule Baseline | Qwen2.5-0.5B Base | Qwen2.5-0.5B + LoRA | Absolute Gain vs. Baseline |
|:---|:---:|:---:|:---:|:---:|
| **Crop Accuracy ($N=99$)** | 47.47% | 53.54% | **63.64%** ($63/99$) | **+16.17%** |
| **Category Accuracy ($N=92$)** | 36.96% | 28.26% | **60.87%** ($56/92$) | **+23.91%** |
| **Category Macro F1 ($N=92$)** | 0.4136 | 0.2781 | **0.6009** | **+18.73%** |
| **JSON Parse Success Rate** | 100.0% | 100.0% | **100.0%** ($100/100$) | Parity |

*Baseline Disclosure:* 7B–14B open-instruct baselines were not completed due to compute limits. Regression suite: **150 passed, 0 failed in 8.84s** (`.venv` Python 3.12.5, pytest 8.4.2). Stage A smoke test (`scripts/test_inference_smoke.py`, `.venv-gpu`): Valid JSON **3/3**, Required structure **3/3**, Exact prediction matches **1/3** (**`FAIL`** — Marathi and Hindi native-script cases had category/entity mismatches).

---

## 6. Known Limitations & Evaluation Disclosures
1. **Benchmark Script Bias:** 100-item parser benchmark is 100% Roman-script (88 En, 4 Hi, 7 Mixed, 1 Unk); native-script coverage is limited to smoke tests.
2. **Entity Evaluation:** Gold entity spans were not in benchmark CSV; formally marked `NOT EVALUATED - NO GOLD ENTITY LABELS`.
3. **Inference Latency:** GPU neural latency logged as `NOT MEASURED`; neural CPU latency was unmeasured.
4. **Stage B Status:** Stage B generative fine-tuning remains deferred.
5. **Bengali Coverage:** No Bengali LoRA training or Bengali LoRA evaluation has been completed.

---

## 7. Safety, Governance & Escalation
- **Downstream Interception:** Extraction outputs feed safety guards rejecting configured hazardous substances (*Endosulfan*, *Monocrotophos*, *Phorate*) and enforcing precautionary dosage withholding (*Chlorpyriphos*, *Thiamethoxam*).
- **Statutory Boundary:** Software rules do not replace official registration verification under the Insecticides Act, 1968.
- **Human Escalation:** Escalates to local **Krishi Vigyan Kendra (KVK)** and national **Kisan Call Centre (KCC)** toll-free: **`1800-180-1551`**.
