# SABAY

Code accompanying the SABAY supplementary material (`Appendix.pdf`). SABAY is
a mobile/desktop application that screens first-grade students for learning
and communication disorders/difficulties by recording them reading short
prompts/stories, then running the resulting speech through an on-device
capture flow (**Student Information → Task Prompt/Story → Speech Recording →
Visual Reward → Summary**) and a server-side analysis pipeline: isolating the
student's speech from the facilitator's, extracting clinically-motivated
audio features, and classifying disorder/difficulty risk with an
interpretable, calibrated ensemble. Because participants are children,
recordings and demographic data are protected end-to-end with a hybrid
AES-256-CBC/RSA-OAEP encryption scheme.

This repository contains the data-processing and modeling code for every
appendix that has an associated implementation. It does **not** include the
SABAY mobile/desktop application itself or the dashboard frontend (Appendix
D) — only the modeling/analysis pipelines behind them.

## Appendix → folder map

| Appendix | Folder | Contents |
|---|---|---|
| A.4 (Instrument Development) | `phil-iri-passage-analysis (Appendix A)/` | Phoneme coverage + vowel/consonant cluster analysis of the Tagalog PHIL-IRI reading passages |
| B.2 (Soft-Gamma Agreement) | `data-annotation-agreement (Appendix B)/` | Inter-annotator reliability (soft-gamma) for the Label Studio speaker/sentiment annotations |
| C.2 (Speaker Diarization and Classification) | `speaker-diarization-classification (Appendix C)/` | 5 diarization/classification pipelines: XGBoost, PyAnnote, MarbleNet, Sortformer+FAISS, Sortformer+Wav2Vec2 |
| C.4, C.6, C.7 (Audio Feature Engineering, Modified Stacked Generalization, SHAP Value Generation and Interpretability) | `disability-risk-classification-interpretability (Appendix C)/` | 4 feature-specialized base learners (vocal, prosody, articulation, MFCC) + meta-learner, plus SHAP explanations and vowel-space convex-hull plots |
| C.5 (Automatic Speech Recognition) | `automatic-speech-recognition (Appendix C)/` | ASR benchmarking sweep: Whisper, MMS, NCSpeech (FastConformer), Wav2Vec2-XLSR |
| D (Dashboard) | *(not included)* | Firebase/BigQuery/GCS-backed stakeholder dashboard (geospatial, descriptive, AI-analysis views) — frontend only, no code here |
| E (User Experience Survey) | `survey-statistical-test (Appendix E)/` | Wilcoxon signed-rank pre/post UAT survey analysis |
| F (Technical Specifications) | `requirements_main.txt` + per-folder `requirements_*.txt` | Software/hardware environment used for all experiments |

## Repository layout

```
SABAY/
├── Appendix.pdf                                    # Full supplementary material this code accompanies
├── requirements_main.txt                           # Environment used for most pipelines below
│
├── phil-iri-passage-analysis (Appendix A)/
│   ├── phil_iri_analysis.py                        # Phoneme coverage + vowel/consonant cluster analysis
│   ├── vowels.txt                                  # Reference vowel inventory (documentation)
│   └── consonants.txt                              # Reference consonant inventory (documentation)
│
├── data-annotation-agreement (Appendix B)/
│   └── soft_gamma_agreement.py                     # Soft-gamma inter-annotator agreement
│
├── speaker-diarization-classification (Appendix C)/
│   ├── common/utils.py                             # Shared reproducibility, folds, metrics, model-registry helpers (used by all 4 pipelines below)
│   ├── xgboost/            {preparations,train,eval,infer}.py    # MFCC + XGBoost baseline
│   ├── pyannote/           {preparations,train,eval,infer}.py    # PyAnnote segmentation, fine-tuned
│   ├── marblenet/          {preparations,train,eval,infer}.py + requirements_marblenet.txt
│   └── sortformer/
│       ├── sortformer_diar_train.py                # NVIDIA NeMo's official Sortformer training entrypoint
│       ├── sortformer_diarizer_hybrid_loss_4spk-v1.yaml
│       ├── sortformer_diar_4spk-v1_dihard3-dev.yaml
│       ├── requirements_sortformer.txt
│       ├── faiss-cls/      {preparations,train,eval,infer}.py    # Sortformer + FAISS k-NN classification head
│       └── wav2vec2-cls/   {preparations,train,eval,infer}.py    # Sortformer + fine-tuned Wav2Vec2 classification head
│
├── disability-risk-classification-interpretability (Appendix C)/
│   ├── common/{utils.py, expert.py}                # Shared folds, grid search, generic base-expert wrapper
│   ├── vocal/         {prepare_data,train,eval,infer}.py         # Jitter/shimmer/HNR features
│   ├── prosody/       {prepare_data,train,eval,infer}.py         # Pauses, pitch, loudness, speaking rate
│   ├── articulation/  {prepare_data,train,eval,infer}.py         # Formants, vowel-space convex hull, Levenshtein
│   ├── MFCC/          {prepare_data,train,eval,infer}.py         # MFCC + deltas
│   ├── meta_learner/  {prepare_data,train,eval,infer}.py         # Stacked-generalization ensemble over the 4 experts
│   └── interpret.py                                # SHAP explanations + convex-hull plot for the risk models
│
├── automatic-speech-recognition (Appendix C)/
│   ├── requirements_asr.txt
│   ├── whisper/     {config,prepare_data,train}_whisper.py       # Whisper tiny→turbo model-size sweep
│   ├── mms/         {config,prepare_data,train}_mms.py           # MMS (mms-1b-fl102/all/l1107)
│   ├── ncspeech/    {config,prepare_data,train}_ncspeech.py + requirements_ncspeech.txt  # NeMo FastConformer hybrid RNNT+CTC
│   └── wav2vec2/    {config_wav2vec2,prepare_data_wav2vec2,train_sweep_wav2vec2}.py      # Filipino-tuned Wav2Vec2-XLSR
│
└── survey-statistical-test (Appendix E)/
    ├── uat.py                                       # Wilcoxon signed-rank pre/post UAT analysis
    └── UAT_Results.csv                              # Example output of uat.py
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements_main.txt
```

A few components pull in large/conflicting extra dependencies and ship their
own `requirements_*.txt` to install **in addition to** (or, where noted,
instead of) `requirements_main.txt`:

- `speaker-diarization-classification (Appendix C)/marblenet/requirements_marblenet.txt`
- `speaker-diarization-classification (Appendix C)/sortformer/requirements_sortformer.txt`
- `automatic-speech-recognition (Appendix C)/requirements_asr.txt`
- `automatic-speech-recognition (Appendix C)/ncspeech/requirements_ncspeech.txt` (NeMo-based; the docstring in `config_ncspeech.py` recommends a **dedicated environment** since it isn't a transformers model)

## Component walkthrough

### A. `phil-iri-passage-analysis` — PHIL-IRI passage analysis
Standalone script over the Tagalog PHIL-IRI reading passages (`.txt` files):
per-passage phoneme coverage (and which corpus-wide phonemes a passage is
missing) and contiguous vowel/consonant cluster frequency (diphthongs,
consonant clusters). `vowels.txt`/`consonants.txt` document the full phoneme
inventory categories used in the linguistic analysis.
```bash
python phil_iri_analysis.py --input-dir ./passages --output-dir ../reports/phil_iri
```

### B. `data-annotation-agreement` — inter-annotator reliability
Computes soft-gamma agreement across every recording independently labeled
by two annotators, building one shared `pyannote.core.Continuum` from the
Label Studio exports.
```bash
python soft_gamma_agreement.py --annotations-dir ../../data/bronze/annotations
```

### C.2 `speaker-diarization-classification` — isolating student speech
Five diarization/classification pipelines are benchmarked so downstream
feature extraction only sees the student's speech, not the facilitator's:

| Pipeline | Diarization model | Classification head |
|---|---|---|
| `xgboost/` | MFCC + XGBoost (frame-level 3-class: silence/student/teacher) | — (same model) |
| `pyannote/` | PyAnnote segmentation (fine-tuned) | — (same model) |
| `marblenet/` | MarbleNet (fine-tuned, 3-class frame-level) | — (same model) |
| `sortformer/faiss-cls/` | Sortformer (fine-tuned per fold) | FAISS k-NN vote over a labeled speaker-embedding bank |
| `sortformer/wav2vec2-cls/` | Sortformer (fine-tuned per fold) | Fine-tuned Wav2Vec2 sequence classifier |

Each pipeline follows the same 4-script shape: `preparations.py` (folds +
manifests/labels) → `train.py` (`--sweep` or `--train-default`, saves the
best model + threshold to a model registry) → `eval.py` (held-out test
metrics) → `infer.py` (single-file inference). `common/utils.py` is shared
by all four non-MarbleNet pipelines: `xgboost/` and `pyannote/` pull in
`prepare_folds`/`get_filepaths_per_fold` (canonical fold splitting),
`preprocess_audio`, `plot_pr_auc`, and `get_best_threshold_and_metrics` via
`sys.path.append(...) + from utils import ...`; the two Sortformer variants
pull in the reproducibility/model-registry helpers via
`from common.utils import ...`. Before either Sortformer variant, fine-tune
Sortformer itself per fold using `sortformer/sortformer_diar_train.py`
(NVIDIA NeMo's official training entrypoint) with
`sortformer_diarizer_hybrid_loss_4spk-v1.yaml`; the Dihard3-tuned
post-processing config (`sortformer_diar_4spk-v1_dihard3-dev.yaml`) is
applied at inference time.

### C.4/C.6/C.7 `disability-risk-classification-interpretability` — risk classification + interpretability
A feature-specialized stacked-generalization ensemble: 4 base experts, each
trained on a different clinically-motivated feature family (vocal, prosody,
articulation, MFCC), feed their per-learner probabilities into a
logistic-regression meta-learner. The meta-learner is trained on
**out-of-fold** probabilities (each base expert predicts only on the outer
fold's held-out learners) so its weights are calibrated against genuinely
unseen-learner predictions; `eval.py`/`infer.py` reuse that same saved
5-fold weighted ensemble per feature (not a separately pooled model) so
what the meta-learner sees at evaluation time matches what it was trained
against.
```bash
for feat in vocal prosody articulation MFCC; do
    python $feat/prepare_data.py
    python $feat/train.py --disorder learning_disability
done
python meta_learner/prepare_data.py
python meta_learner/train.py --disorder learning_disability
```

`interpret.py` (Appendix C.7) sits alongside the base learners above and
explains a base expert's prediction for one learner by auto-selecting the
appropriate SHAP explainer for whichever model family the grid search picked
(`LinearExplainer` for logistic regression, `TreeExplainer` for random
forest/XGBoost, a generic model-agnostic explainer otherwise), aggregated
across the same saved 5-fold ensemble the meta-learner uses. Also plots a
learner's Bark-scale vowel-space convex hull (articulation only).
```bash
python interpret.py shap --feature-set vocal --disorder learning_disability \
    --experts-dir .../meta-learner-folds/experts --fold-dir .../vocal-folds \
    --learner-dir /path/to/learner_session_folder
```

### C.5 `automatic-speech-recognition` — ASR benchmarking
Four ASR model families are swept across the same 5-fold split (`whisper`,
`mms`, `ncspeech`, `wav2vec2`), each split into a CPU-only `prepare_data_*.py`
(dataset caching, safe to run alongside other GPU jobs) and a GPU
`train_*.py` sweep, driven by a shared `config_*.py` per family. Progress is
tracked via MLflow so long-running sweeps (typically launched with
`nohup ... &`) can be resumed/queried mid-run.

### E. `survey-statistical-test` — UAT survey analysis
One-sided Wilcoxon signed-rank test (pre-test < post-test) per survey topic
for a given UAT batch, comparing perceptions before/after using SABAY
against ten dimensions (ease of administration, cost/time-efficiency,
rapport-building, etc.). `UAT_Results.csv` is an example of the CSV report
`uat.py` produces.
```bash
python uat.py 1
```

## Conventions used throughout

- **`prepare(_data)/preparations.py → train.py → eval.py → infer.py`**:
  every pipeline follows this shape. `train.py` always grid-searches (or
  fine-tunes) and writes to a small model registry (JSON params/metrics/
  threshold + the winning model artifact); `eval.py`/`infer.py` load from
  that registry rather than re-deriving anything.
- **Reproducibility**: every pipeline seeds Python/NumPy/PyTorch/Lightning
  the same way (`seed=42`) and monkey-patches `torchaudio.list_audio_backends`
  for compatibility with newer torchaudio releases.
- **Lazy imports**: heavy/optional dependencies (torch, nemo, transformers,
  faiss, librosa, mlflow, shap) are imported inside the functions that need
  them, not at module level — so every script's `--help` works, and the
  modules stay importable, without every dependency installed.
- **Relative paths**: scripts default to the `../../data/...`,
  `../../models/...`, `../../model_registry/...` layout implied by
  `Appendix.pdf`'s described data organization; override via each script's
  CLI flags if your layout differs.

## Notes on the shared `common/utils.py`

`speaker-diarization-classification (Appendix C)/common/utils.py` is shared
by all four non-MarbleNet pipelines, which need different things from it:

- **`xgboost/` and `pyannote/`** import `prepare_folds`,
  `get_filepaths_per_fold` (canonical fold splitting), `preprocess_audio`,
  `plot_pr_auc`, and `get_best_threshold_and_metrics` via
  `sys.path.append(...) + from utils import ...`.
- **`sortformer/faiss-cls/` and `sortformer/wav2vec2-cls/`** import
  reproducibility and model-registry helpers via `from common.utils import
  ...`. Both need different artifacts at inference time, so
  `load_model_registry()` auto-detects which head a given `--registry-dir`
  belongs to — checking for `"faiss_k"` vs `"wav2vec2_learning_rate"` in
  that registry's `model_params.json` — and returns a `ModelRegistry` with
  only the relevant fields populated: `faiss_index`/`bank_labels`/
  `embedding_model`/`k` for the FAISS head, `feature_extractor`/
  `classifier_model` for the Wav2Vec2 head (the other head's fields are
  `None`; check `classifier_type` if you need to branch on it explicitly).
  Each head should still be pointed at its own registry directory via
  `--registry-dir` when running both side by side.

`marblenet/` is fully self-contained and does not use this file.
