# Testing Batch Research

Run these steps once in order, on a fresh corpus. Each row says what to click and what you should see.

## Before you start

1. Build and run the project's Docker image (it installs MFA, ffmpeg and the voice-clone environment).
2. Set `HF_TOKEN` and accept the `ai4bharat/IndicF5` terms on Hugging Face with the same account.
   Set `SARVAM_API_KEY` if you test Saaras or Bulbul.
3. Start from an empty corpus: rename or delete `data/naturalness` (on Spaces: `/data/naturalness`).
   Attach a read-write storage volume at `/data` on Spaces, or the corpus is lost on restart.

## Test data (one speaker)

- At least 20 Hindi sentences of 6–12 words each, numbers written as words (30+ for thesis numbers).
  Step 4 needs, after MFA drops bad sentences: 5 train + 2 dev sentences for fine-tuning, and
  5 train sentences with 20+ words for the clone correction. The 70/15/15 split gives 20 sentences
  about 14 train / 3 dev / 3 test, which leaves room for a few dropped ones.
- Avoid English words in Latin script: MFA does not know them, and one unknown word drops the sentence.
- One WAV per sentence (`sent01.wav` …) with a matching UTF-8 transcript (`sent01.txt` …).
  Same microphone and room, 16 kHz or higher, no clipping.
- A separate 2–5 minute read-aloud passage (`passage.wav` + `passage.txt`) that shares
  no sentence with the recordings. This is the only audio used for cloning.

## Main run

| # | Step | Do | Expect |
|---|---|---|---|
| 1 | Upload | Add recordings, transcripts, passage audio, passage text | No errors |
| 2 | Benchmark | ASR: Koyal + Saaras. TTS: Bulbul. Deepfake score on. **Run benchmark** | WER table (95% ranges need 4+ files). Deepfake score: your recordings low, Bulbul high |
| 3a | Split | Speaker ID `S01` → **Create the train/dev/test split** | e.g. `train 14 · dev 3 · test 3`; no red leakage error |
| 3b | Diff | Tick permission, keep **Your cloned voice**, **Run MFA** | Word pairs with human (s), machine (s), diff (s). Mean diff usually tens of ms |
| 3c | Usable data | Read the line under the diff table | e.g. `train 14 · dev 3 · test 3`; the dropped-sentences table names the bad word in each |
| 3d | Alignment | **Check the alignment of one sentence** | Green/orange lines sit on word edges; few red (squeezed) words |
| 4a | Fine-tune | **Fine-tune MMS timing** | Generates MMS first if needed; log shows dev loss and "best epoch N"; new system `mms-tts-hin-ft` |
| 4b | Correct clone | **Correct clone timing** | Log names the correction chosen on dev; new system `clone-indicf5+dur` |
| 5a | Evaluate | Select all systems, **Evaluate** | One row per system. Expected direction: `mms-tts-hin-ft` lower timing error than `mms-tts-hin`; `clone-indicf5+dur` lower than `clone-indicf5`; clones higher speaker similarity |
| 5b | Listening | Listening test tab: keep the clone systems, **Build listening test**, answer the trials as a listener | A/B pairs play; results tab shows % correct (50% = cannot tell human from machine) |

## Safeguard checks

Use a second, fresh corpus folder for 6 and 7.

| # | Do | Expect |
|---|---|---|
| 6 | Copy one stimulus sentence into `passage.txt`, create the corpus | Red leakage error in step 3; clone buttons stay disabled |
| 7 | Upload the same file as a stimulus and as the passage | Red "identical to stimulus recording" error |
| 8 | Leave the permission box unticked | **Run MFA** (clone voice) and **Correct clone timing** are disabled |
| 9 | Upload one WAV without its .txt | Step 3 warns "No transcript for: …" and skips it |
| 10 | Try to create the split again on the same corpus | Refused: the split stays fixed |
| 11 | Choose **Generic MMS voice** in step 3 and run | Diff table for `mms-tts-hin`; step 4 still works |
| 12 | Use a corpus with only 6 sentences | Step 4 buttons are disabled with "Needs 5 train sentences (have 4)…" instead of an error |
| 13 | Step 3 → **Start a new corpus** → confirm | Old folder renamed to `…_old_<time>`; step 3 asks for new uploads |

## What to save for the thesis

- `pairs.csv` (step 3), `eval/report_test.csv` (step 5), `listening/responses.csv` (after each session).
- The alignment inspector screenshot of one good and one bad sentence.
