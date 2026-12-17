# TamilVoice AI — Translation Evaluation Report

## 1. Evaluation Overview

- **Model**: `facebook/nllb-200-distilled-600M` (License: `cc-by-nc-4.0`, verified on Hugging Face Hub)
- **Direction**: `tam_Taml` (Tamil) → `eng_Latn` (English)
- **Evaluation Set**: `configs/bilingual_eval.json` (`tamilvoice_bilingual_eval_v1`, `N = 15` reviewed Tamil-English sentence pairs, distinct from ASR training splits)
- **Execution Hardware**: CPU (`device=cpu`, `torch_dtype=float32`, `num_beams=4`, `max_new_tokens=256`)
- **Evaluation Script**: `scripts/evaluate_translation.py`
- **Raw JSON Output**: `reports/translation_eval_results.json`
- **Timestamp (UTC)**: `2026-12-17T03:24:37.093879+00:00`

## 2. Corpus Metrics & CPU Latency (`N = 15`)

| Metric / Measurement | Observed Value | Details |
|---|---|---|
| **SacreBLEU** (`sacrebleu.corpus_bleu`) | **`45.1415`** | `BLEU = 45.14 78.8/55.3/42.0/32.9 (BP = 0.911 ratio = 0.915 hyp_len = 118 ref_len = 129)` |
| **chrF** (`sacrebleu.corpus_chrf`) | **`67.687`** | `chrF2 = 67.69` |
| **Model Load Time** | `9.7501 s` | Cold load into CPU memory |
| **Total Inference Time (`N = 15`)** | `45.8403 s` | Single-sentence `translate_text()` calls |
| **Mean Latency / Example** | `3.056 s` | Range: `2.1392 s` (min) – `4.3809 s` (max) |

## 3. Sample Predictions vs. References

| ID | Domain | Tamil Input (`tam_Taml`) | Reference English | Predicted English (`eng_Latn`) | Latency (s) | Sentence chrF |
|---|---|---|---|---|---:|---:|
| `eval_01` | greetings | `வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?` | Hello, how are you? | Hi, how are you? | 2.3754 | 66.3698 |
| `eval_02` | weather | `இன்று வானிலை மிகவும் நன்றாக உள்ளது.` | The weather is very good today. | Today the weather is very good. | 2.6923 | 78.6547 |
| `eval_03` | language | `எனக்கு தமிழ் மொழி மிகவும் பிடிக்கும்.` | I like the Tamil language very much. | I love the Tamil language. | 2.7663 | 59.3608 |
| `eval_04` | travel | `ரயில் நிலையம் எங்கே இருக்கிறது?` | Where is the train station? | Where is the train station? | 2.4641 | 100.0000 |
| `eval_05` | travel | `நான் நாளை சென்னைக்குச் செல்கிறேன்.` | I am going to Chennai tomorrow. | I am going to Chennai tomorrow. | 2.8232 | 100.0000 |
| `eval_06` | geography | `தமிழ்நாடு இந்தியாவின் தென்பகுதியில் உள்ள ஒரு மாநிலம் ஆகும்.` | Tamil Nadu is a state located in the southern part of India. | Tamil Nadu is a state in southern India. | 4.3809 | 54.9914 |
| `eval_07` | daily_life | `காலை உணவு சாப்பிட்டாயா?` | Did you eat breakfast? | Have you had breakfast? | 2.1392 | 52.3325 |
| `eval_08` | education | `மாணவர்கள் நூலகத்தில் அமைதியாகப் படித்துக் கொண்டிருக்கிறார்கள்.` | The students are studying quietly in the library. | Students are quietly studying in the library. | 3.3593 | 71.3452 |
| `eval_09` | technology | `செயற்கை நுண்ணறிவு பல துறைகளில் புதிய மாற்றங்களை உருவாக்குகிறது.` | Artificial intelligence is creating new changes in many fields. | Artificial intelligence is making new changes in many fields. | 3.6244 | 86.5553 |
| `eval_10` | health | `தினமும் போதுமான அளவு தண்ணீர் குடிப்பது உடலுக்கு நல்லது.` | Drinking enough water every day is good for the body. | Drinking enough water every day is good for your body. | 3.5583 | 86.1397 |
| `eval_11` | work | `கூட்டம் காலை பத்து மணிக்கு தொடங்கும்.` | The meeting will start at ten o'clock in the morning. | The meeting begins at ten in the morning. | 3.3286 | 52.2282 |
| `eval_12` | shopping | `இந்தப் புத்தகத்தின் விலை எவ்வளவு?` | How much does this book cost? | What is the price of this book? | 2.6851 | 31.1683 |
| `eval_13` | nature | `மழை பெய்ததால் காற்று குளிர்ச்சியாக இருக்கிறது.` | Because it rained, the air is cool. | The air is cold because it is raining. | 3.3517 | 52.1426 |
| `eval_14` | family | `என் தங்கை மருத்துவக் கல்லூரியில் படிக்கிறாள்.` | My younger sister studies at a medical college. | My sister is in medical school. | 2.8101 | 28.4754 |
| `eval_15` | agriculture | `விவசாயிகள் அதிகாலையில் வயலுக்குச் சென்றார்கள்.` | The farmers went to the field early in the morning. | Farmers went to the fields early in the morning. | 3.4814 | 84.1778 |

## 4. Human-Review Assessment (Meaning Preservation & Fluency)

The structured human-review checklist in `reports/translation_eval_results.json` defines three criteria: **meaning preservation (1–5)**, **fluency (1–5)**, and **terminology & named entities**. Reviewing the 15 observed outputs:

- **Fluency**: All 15 predictions (`eval_01`–`eval_15`) are grammatical, natural English sentences with zero broken tokens, code-switching artifacts, or repetition loops.
- **Meaning Preservation**:
  - **Exact / Near-Exact Paraphrases (12/15)**: `eval_01`, `eval_02`, `eval_04`, `eval_05`, `eval_06`, `eval_07`, `eval_08`, `eval_09`, `eval_10`, `eval_11`, `eval_12`, and `eval_15` preserve the full semantic content of the Tamil source. Note that lower sentence chrF on `eval_12` (`31.1683`) reflects valid lexical variation (*"What is the price of this book?"* vs. *"How much does this book cost?"*), not an error.
  - **Minor Nuance / Tense Shifts (3/15)**:
    - `eval_03`: `மிகவும் பிடிக்கும்` (*"like very much"*) was rendered as *"love"* (valid idiomatic shift, slight intensification).
    - `eval_13`: `மழை பெய்ததால்` (past causal: *"because it rained"*) shifted to present continuous (*"because it is raining"*), and `குளிர்ச்சியாக` (*"cool"*) became *"cold"*.
    - `eval_14`: `தங்கை` (*"younger sister"*) dropped the age distinction (*"My sister"*), and `மருத்துவக் கல்லூரி` (*"medical college"*) was localized to *"medical school"*.
- **Terminology & Named Entities**: Named entities (`Tamil Nadu`, `Chennai`, `India`) and domain terms (`Artificial intelligence`, `library`, `train station`) were translated accurately across all items.
