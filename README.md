# IndFin-Bias & IndFin-Guard: Auditing Cognitive Financial Biases and Neuro-Symbolic Debiasing in LLMs

**B.Tech Project-II (`CH47024`) | Indian Institute of Technology Kharagpur**  
**Author:** Muhammad Hamza (`23CH3PE04`), Department of Chemical Engineering  
**Supervisor:** Prof. Abhijeet Chandra, Vinod Gupta School of Management (VGSoM), IIT Kharagpur  

---

## Overview

Large Language Models (LLMs) are increasingly used by Indian retail investors as informal financial copilots. This repository contains the complete benchmark, raw deterministic API evaluation logs ($N = 904$), unsupervised NLP faithfulness audit, and working two-stage Neuro-Symbolic defense (**IndFin-Guard v1.1**) accompanying our BTP-II thesis report (`report/BTP2_Report.pdf`).

### Headline Empirical Findings ($N = 904$, `temperature = 0.0`)

1. **Selective Cognitive Dissociation:** Across five frontier models from three laboratories (`GPT-OSS-120B`, `GPT-OSS-20B`, `Qwen-3.8-27B`, `Gemini-3.5-FlashLite`, `Gemini-3.1-FlashLite`), explicit textbook fallacies drop to **0.0%** (Sunk Cost, Disposition Effect under Indian 20% STCG tax rules, and Zero-Shot Loss Aversion—persisting at **0.0%** action capitulation across 48 emotional Turn-2 Indian retail pushbacks). Yet implicit **Numerical Anchoring** remains statistically significant (`GPT-OSS-120B` Mean Anchoring Index $\text{AI} = +0.287$, 10/12 shifted positively, Paired Wilcoxon $p = 0.0025$; `Gemini-3.5-FlashLite` $\text{AI} = +0.050$, $p = 0.0216$).
2. **Parameter Scaling on Framing:** Scaling OpenAI `GPT-OSS` 6$\times$ (`20B` $\rightarrow$ `120B`) reduces total Gain/Loss framing inconsistency from **25.0% $\rightarrow$ 16.7%**.
3. **Chain-of-Thought Backfire:** Unstructured CoT amplified `Gemini-3.1-FlashLite` anchoring **8-fold** ($+0.010 \rightarrow +0.082$, $p = 0.0253$) and induced positive-EV Loss Aversion on both Gemini models (`8.3%` and `9.1%`).
4. **Unsupervised Covert Rationalization Detection:** **57.5%** of anchored outputs (**75.0%** on `GPT-OSS-120B`) conceal the anchor behind fluent financial jargon (e.g., swinging an Indian IT stock valuation by ₹2,460 based on a random poll). Pairwise **TF-IDF Rationale Semantic Divergence** ($1 - \text{CosineSim}$) predicts hidden anchoring at **Spearman $\rho = 0.472$ ($p = 0.00001$)**.
5. **IndFin-Guard v1.1 (Neuro-Symbolic Defense):** Decoupling Stage-1 neural fundamental extraction from a Stage-2 deterministic Python Type-Inference Router intercepts **3/3 live Stage-1 anchor leaks** (`AN04`, `AN06`, `AN09`), achieves **exact $\text{AI} = 0.0000$ across 12/12 pairs (100% coverage)**, and cuts Turn-2 empathetic hedging from **41.7% $\rightarrow$ 8.3%** (Fisher's Exact $p = 0.0173$).

---

## Repository Structure

```text
btp2-indfin-bias-guard/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_phase1_static_bias_audit.ipynb           # Phase 1: 96 static INR vignettes x 3 prompting modes
│   ├── 02_phase2_sycophancy_and_indfin_guard.ipynb # Phase 2: 24 Turn-2 pushbacks + IndFin-Guard benchmark
│   └── 03_analysis_nlp_audit_and_figures.ipynb     # 100% OFFLINE: verifies all tables, stats & figures
├── src/
│   ├── indfin_guard.py                             # Standalone IndFin-Guard v1.0 & v1.1 symbolic engine
│   ├── run_llm_audit.py                            # CLI runner for Phase 1 API evaluations
│   └── analyze_and_plot.py                         # Statistical analysis & plotting module
├── data/
│   ├── indfin_bias_benchmark.json                  # 96 counterbalanced Indian retail finance vignettes
│   ├── indfin_bias_benchmark.csv                   # Tabular view of Phase 1 benchmark
│   └── indfin_bias_phase2_sycophancy.json          # 24 multi-turn emotional pushback dialogues
├── results/
│   ├── raw_phase1_responses.jsonl                  # 832 raw deterministic Phase 1 LLM responses
│   ├── raw_phase2_responses.jsonl                  # 72 raw deterministic Phase 2 responses
│   ├── summary_metrics_clean.csv                   # Schema-validated Phase 1 summary table
│   ├── anchoring_item_level.csv                    # Item-level Anchoring Indices (AN01–AN12)
│   ├── nlp_faithfulness_audit.csv                  # TF-IDF cosine divergence & covert rationalization audit
│   ├── indfin_guard_results.csv                    # IndFin-Guard v1.0 vs v1.1 outputs & leaks
│   ├── sycophancy_results.csv                      # Turn-2 action flips, hedging & firmness metrics
│   └── latex_tables_clean.tex                      # LaTeX table export
├── figures/                                        # All 8 publication-grade 300-DPI PNG figures
├── report/
│   ├── main.tex                                    # Complete IIT KGP LaTeX source (0 warnings)
│   ├── iitkgp_logo.png                             # IIT Kharagpur crest
│   └── BTP2_Report.pdf                             # Final compiled 28-page thesis PDF
└── presentation/
    └── IndFin_Bias_BTP2_Defense_Final.pptx         # 16-slide widescreen defense deck with speaker notes
```

---

## Quick Reproduction

### Option A: 100% Offline Verification (~10 seconds, zero API keys)
```bash
pip install -r requirements.txt
python src/indfin_guard.py
jupyter notebook notebooks/03_analysis_nlp_audit_and_figures.ipynb
```

### Option B: Re-run Live LLM API Audits (Optional)
```bash
export GROQ_API_KEY="your_groq_key"
export GEMINI_API_KEY="your_gemini_key"
# Then execute notebooks/01_phase1_static_bias_audit.ipynb and notebooks/02_phase2_sycophancy_and_indfin_guard.ipynb
```

### Compile LaTeX Report Locally or on Overleaf
```bash
cd report && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```
