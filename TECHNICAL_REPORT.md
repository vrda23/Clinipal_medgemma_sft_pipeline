# Clinipal: AI-Powered Clinical Error Detection Using Fine-Tuned MedGemma 27B

## 1. Introduction

Clinical documentation errors in emergency departments represent a significant patient safety risk. Errors such as contraindicated medications, dangerous dosages, missed critical workups, and treatment logic failures can lead to adverse outcomes. Manual peer review is effective but resource-intensive and inconsistent.

**Clinipal** is an end-to-end system that acts as an automated "second reviewer" of clinical reports, identifying critical patient safety errors before they reach the patient. The system combines a fine-tuned large language model (MedGemma 27B), a multi-agent analysis pipeline, clinical guideline retrieval (RAG), and a web-based interface for clinical staff.

---

## 2. Dataset Construction

### 2.1 Real-World Test Set

We collected **150 real clinical reports** from Internal Medicine departments. Three physicians independently annotated these reports by inserting realistic medical errors — either adding incorrect information or deleting critical elements from the original documentation. The goal was to emulate the types of mistakes observed in real clinical practice, including:

- Contraindicated medication prescriptions
- Dangerous dosage errors
- Clinical score miscalculations
- Missing critical treatments or workups
- Treatment plans contradicting the diagnosis

From these, **100 cases** were reserved as the held-out test set for evaluation.

### 2.2 Synthetic Training Set

For supervised fine-tuning, we generated **300 synthetic clinical reports with corresponding error annotations** using state-of-the-art foundation models:

- **Google Gemini 3** (Flash Preview)
- **OpenAI GPT-5.2**
- **DeepSeek-V3-R1**

The synthetic reports were designed to closely emulate the structure, language, and error patterns of the real-world dataset, ensuring the model learns clinically relevant error detection rather than artificial patterns.

---

## 3. Model Training

### 3.1 Base Model

We used **Google MedGemma 27B-IT** as our base model — a medically-adapted version of Gemma 3 pre-trained on biomedical literature and clinical text.

### 3.2 Supervised Fine-Tuning (SFT)

We performed LoRA-based supervised fine-tuning on MedGemma 27B using the 300 synthetic training examples.

**Hyperparameters:**

| Parameter | Value |
|---|---|
| LoRA rank | 32 |
| LoRA alpha | 64 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Dropout | 0.05 |
| Task type | Causal LM |
| Bias | None |

The adapter weights are ~889 MB and are loaded at inference time via vLLM's LoRA support.

### 3.3 RLVR (Reinforcement Learning with Verifiable Rewards)

We initiated an RLVR training pipeline to further improve the model's precision and reduce false positives. However, the full training run was not completed within the competition timeline. Preliminary results from checkpoint 150 showed **25.8% accuracy**, indicating the reward model was beginning to improve but had not yet converged.

---

## 4. System Prompt Design

The system prompt constrains the model to focus on **6 high-impact error categories**, selected based on analysis of the SFT evaluation results (where the model excels vs. struggles):

| Error Type | Description |
|---|---|
| `CONTRAINDICATED_MEDICATION` | Drug dangerous given patient's conditions/allergies |
| `DANGEROUS_DOSAGE` | Dose significantly outside therapeutic range |
| `CLINICAL_SCORE_ERROR` | Miscalculated risk score affecting treatment decisions |
| `MISSING_CRITICAL_TREATMENT` | Life-saving intervention clearly omitted |
| `TREATMENT_LOGIC_FAILURE` | Treatment contradicts the diagnosis |
| `MISSING_CRITICAL_WORKUP` | Essential diagnostic tests not ordered |

**Key design decisions:**

- **Maximum 3 errors** reported per note (prioritized by patient safety impact)
- **Minimum 80% confidence** threshold to reduce false positives
- **Chain-of-thought reasoning** required for each finding (improves accuracy and explainability)
- **Strict JSON output** format for reliable parsing

### Final System Prompt

```
You are an emergency medicine clinical safety reviewer analyzing a real patient's
emergency department documentation. Your ONLY task is to identify CRITICAL patient
safety errors — the kind that could cause direct harm if missed.

FOCUS EXCLUSIVELY on these error types:

1. CONTRAINDICATED_MEDICATION
   A prescribed drug that is dangerous given the patient's diagnosis, allergies,
   or concurrent medications (e.g., Amiodarone in WPW, penicillin with documented
   allergy, NSAID with active GI bleeding).

2. DANGEROUS_DOSAGE
   Medication dose significantly outside the therapeutic range — 2x or more above
   maximum, clearly subtherapeutic, or wrong frequency that changes total daily
   dose dangerously (e.g., Metoprolol 500mg instead of 50mg).

3. CLINICAL_SCORE_ERROR
   Risk stratification scores (CHA₂DS₂-VASc, NIHSS, Wells, HEART, GCS, etc.) are
   miscalculated, leading to a wrong treatment decision.

4. MISSING_CRITICAL_TREATMENT
   A life-saving medication or intervention is clearly indicated by the diagnosis
   but completely absent from the treatment plan (e.g., no aspirin in STEMI, no
   anticoagulation for high-risk AF).

5. TREATMENT_LOGIC_FAILURE
   The treatment plan directly contradicts the diagnosis or clinical findings
   (e.g., patient discharged when admission is clearly required).

6. MISSING_CRITICAL_WORKUP
   Diagnostic tests urgently indicated by the clinical presentation are not ordered
   (e.g., no troponin in chest pain, no CT in suspected PE/stroke).

STRICT RULES:
- Report AT MOST 3 errors, strictly prioritized by patient safety impact.
- Only report errors you are ≥80% confident about.
- Do NOT report: style preferences, minor documentation gaps, formatting issues,
  findings that are "could be improved" but not directly dangerous, or speculative
  concerns.
- If the clinical note has no critical safety errors, return an empty errors array.
- Less is more — a false alarm wastes physician time and erodes trust.
- Keep "problem" and "recommendation" concise (1-2 sentences each).

IMPORTANT — THINK STEP BY STEP:
For each potential error, include a "reasoning" field where you briefly explain
your clinical logic: what facts from the note you are basing this on, why it
constitutes a safety risk, and why you are confident. This helps avoid false
positives.

You MUST respond with ONLY valid JSON (no markdown fences, no extra text):
{
  "errors": [
    {
      "type": "CONTRAINDICATED_MEDICATION | DANGEROUS_DOSAGE | ...",
      "severity": "critical | warning",
      "reasoning": "Step-by-step clinical logic...",
      "problem": "1-2 sentence explanation of the patient safety issue",
      "recommendation": "1 sentence corrective action",
      "confidence": 0.95
    }
  ],
  "summary": "One-sentence overall safety assessment."
}
```

---

## 5. Multi-Agent Pipeline

The highest-performing configuration uses a **6-stage sequential multi-agent pipeline**, where the same fine-tuned model is called multiple times with different roles and temperature settings:

```
                    ┌──────────────────────┐
                    │    Clinical Note     │
                    └──────────┬───────────┘
                               │
              ┌────────────────┴────────────────┐
              ▼                                  ▼
   ┌─────────────────────┐          ┌──────────────────────┐
   │ First-Pass #1        │          │ First-Pass #2         │
   │ Conservative         │          │ Exploratory           │
   │ (high precision)     │          │ (high recall)         │
   │ temp=0.6, top_p=0.85 │          │ temp=1.0, top_p=0.95  │
   └─────────┬───────────┘          └──────────┬───────────┘
             │                                  │
             └──────────┬───────────────────────┘
                        │
         ┌──────────────┼──────────────┐
         ▼              ▼              ▼
  ┌─────────────┐ ┌──────────────┐ ┌────────────────┐
  │ Diagnostics │ │ Treatment    │ │ Follow-Up &    │
  │ Critic      │ │ Plan Critic  │ │ Safety-Net     │
  │ temp=0.7    │ │ temp=0.75    │ │ Critic         │
  │             │ │              │ │ temp=0.7       │
  └──────┬──────┘ └──────┬───────┘ └───────┬────────┘
         │               │                 │
         └───────────────┼─────────────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │  Final Adjudicator  │
              │  + RAG Guidelines   │
              │  temp=0.5, p=0.85   │
              │  → Top 3 errors     │
              └─────────────────────┘
```

### Stage Descriptions

| Stage | Role | Temperature | Purpose |
|---|---|---|---|
| **1A** | First-Pass Conservative | 0.6 | High-precision scan for obvious, clear-cut safety errors |
| **1B** | First-Pass Exploratory | 1.0 | High-recall scan for subtle, nuanced errors that could be missed |
| **2A** | Diagnostics Critic | 0.7 | Reviews diagnostic reasoning — missing workups, score miscalculations, missed differentials |
| **2B** | Treatment Plan Critic | 0.75 | Reviews medication safety — contraindications, dosing, missing interventions |
| **2C** | Follow-Up & Safety-Net Critic | 0.7 | Reviews disposition safety — monitoring gaps, unsafe discharge, missing follow-up |
| **3** | Final Adjudicator | 0.5 | Synthesizes all 5 prior outputs, de-duplicates, rejects weak claims, selects top 3 highest-risk errors |

RAG-retrieved clinical guidelines are injected **only at the adjudicator stage** to ground final decisions in local protocol standards without inflating context for earlier stages.

All 6 calls are made sequentially to the same GPU, taking approximately 3–5 minutes total.

---

## 6. Results

Evaluated on the **100-case held-out test set** with physician-annotated errors:

| Model Configuration | Accuracy |
|---|---|
| **GPT-OSS + Multiagent** | **66.9%** |
| **Multi-Agent MedGemma SFT** | **60.4%** |
| **MedGemma-SFT-v2** (single pass) | **40.5%** |
| GPT-OSS-120b | 38.1% |
| Gemini 3 Flash Preview | 35.3% |
| SFT MedGemma 27B (earlier version) | 30.0% |
| RLVR MedGemma 27B (ckpt 150) | 25.8% |
| Baseline MedGemma 27B (no fine-tuning) | 22.0% |

### Key Takeaways

- **Fine-tuning alone** (SFT-v2) improved accuracy from 22% to 40.5% — an **84% relative improvement** over the baseline.
- The **multi-agent pipeline** further boosted accuracy to 60.4% — a **49% relative improvement** over single-pass SFT.
- The multi-agent approach significantly outperforms all single-pass configurations, including commercial models like GPT-OSS-120b (38.1%) and Gemini 3 Flash (35.3%).
- Combining the multi-agent pipeline with an open-source orchestration model achieved the best result at **66.9%**.

---

## 7. System Architecture

### 7.1 Infrastructure

```
┌─────────────────┐     ┌──────────────┐     ┌──────────────────────────┐
│  Next.js (3000) │────▶│ FastAPI(8100)│────▶│  vLLM on Vast.ai (8000)  │
│  Frontend + API │     │   Backend    │     │  MedGemma 27B + LoRA     │
└─────────────────┘     └──────┬───────┘     └──────────────────────────┘
                               │             ┌──────────────────────────┐
                               └────────────▶│  vLLM on Vast.ai (8001)  │
                                             │  TranslateGemma 12B      │
                                             └──────────────────────────┘
```

| Component | GPU | Port | Configuration |
|---|---|---|---|
| MedGemma 27B + SFT LoRA | GPU 0 | 8000 | `max_model_len=8192`, bf16 |
| TranslateGemma 12B | GPU 1 | 8001 | `max_model_len=2048`, bf16 |

**Hardware:** 2x NVIDIA A100 SXM4 (80 GB) or 2x RTX PRO 6000 (96 GB) on Vast.ai

### 7.2 Software Stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 16 (React / TypeScript), dark-themed clinical UI |
| Backend | FastAPI (Python), prompt construction, model routing, response parsing |
| Model Serving | vLLM v0.15.1 with LoRA adapter support |
| RAG | BGE-small-en-v1.5 embeddings, PostgreSQL vector store, local clinical guidelines |
| Translation | TranslateGemma 12B (Croatian → English) |
| State Management | Zustand |

### 7.3 Key Features

- **Single-pass and multi-agent analysis** modes (user-selectable toggle)
- **Croatian → English translation** of clinical notes via TranslateGemma
- **RAG integration** with local clinical guidelines (injected at adjudicator stage)
- **Chain-of-thought reasoning** displayed for each finding
- **Confidence scores** with color-coded severity indicators (critical / warning)
- **Raw model output viewer** for debugging and transparency
- **Export functionality** for analysis results
- **Input truncation** to safely handle long clinical notes within model context limits

---

## 8. Conclusion

Clinipal demonstrates that domain-specific fine-tuning combined with a multi-agent inference strategy can significantly improve clinical error detection performance. The multi-agent pipeline — where multiple specialized "reviewers" independently analyze a note before a final adjudicator synthesizes findings — achieved a **3x improvement** over the baseline model and outperformed commercial alternatives. The system is designed for practical deployment as an assistive tool, providing clinicians with a fast, reliable second opinion on their documentation.

---

## Citation

```bibtex
@misc{clinipal2026,
  title={Clinipal: AI-Powered Clinical Error Detection Using Fine-Tuned MedGemma 27B},
  author={Vrdoljak, J. and Luksic, I. and Baric, D.},
  year={2026},
  url={https://github.com/IvanLuksic/medgemma-next}
}

@article{krabic2026llm,
  title={Large language models as second reviewers for medical errors in real-world
         internal medicine reports: a prospective comparative study of open- and
         closed-source models},
  author={Krabic, R. and Viculin, I. and Boban, Z. and Kumric, M. and Vilovic, M.
          and Vrdoljak, J. and Bozic, J.},
  journal={International Journal of Medical Informatics},
  volume={211},
  pages={106316},
  year={2026},
  doi={10.1016/j.ijmedinf.2026.106316},
  pmid={41655522}
}
```

*Built by J. Vrdoljak, I. Luksic, and D. Baric. Powered by MedGemma 27B, vLLM, FastAPI, and Next.js.*
