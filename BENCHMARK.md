# Benchmarking on public test sets

Two scripts run the same scoring as Batch Research on hundreds or thousands of clips, without the
web app:

1. `prepare_datasets.py` downloads test sets and writes them as 16 kHz WAV files plus one
   `manifest.csv` (id, path, reference, language, speaker, source, split, duration).
2. `run_benchmark.py` runs the selected models on the manifest and writes the result tables.

## Datasets

| Source key | Dataset | Variety | Clips | Speaker IDs | Access |
|---|---|---|---|---|---|
| `fleurs-hi` | FLEURS `hi_in`, test split | hi | 418 | no (file-level ranges only) | open |
| `lahaja` | LAHAJA, test split (accents) | hi | 6,152 | yes | gated: accept terms, `HF_TOKEN` |
| `kathbath-hi` | Kathbath Hindi, **valid** split | hi | 3,151 | yes | gated |
| `kathbath-sa` | Kathbath Sanskrit, **valid** split | sa | 1,177 | yes | gated |
| `mucs` | MUCS 2021 Hindi–English test set (OpenSLR 104, 444 MB) | hi-en | 5.18 h | no; each lecture recording is used as the cluster | open |
| `local:<csv>` | your own data: Vāksañcayaḥ, the official Kathbath test sets, your recordings | any | — | if you give them | — |

**Kathbath:** the Hugging Face copy has only `train` and `valid` splits, so `kathbath-*` uses
`valid`. To use the official test sets, download them from AI4Bharat and import them with a
`local:` CSV. Say in the paper which split you used.

A `local:` CSV needs the columns `path`, `reference` and `language` (`hi`, `hi-en` or `sa`).
`speaker`, `id` and `split` are optional. Paths are relative to the CSV.

## Where to run

Use a Linux machine with an NVIDIA GPU, ideally inside the Docker image you already build, which
has every model environment. The Space itself has no shell and would time out on long runs.

```bash
docker build -t hindi-asr-tts .
docker run --gpus all -it --rm -e HF_TOKEN -e SARVAM_API_KEY \
    -v "$PWD/bench:/data/bench" -v "$PWD/results:/data/results" hindi-asr-tts bash
```

The commands below are run inside that container, from `/app`.

### Or on the Space with Dev Mode

Dev Mode gives you a terminal inside the running Space, so you can use the Space's GPU and its
installed models. It needs a PRO, Team or Enterprise plan.

1. **Persistent storage:** in the Space settings, attach persistent storage. Files outside `/data`
   are lost when the Space restarts or sleeps, so put the data and results there. About 3 GB of
   downloads plus the exported clips fits in the smallest tier.
2. **Sleep time:** set it longer than the run, or the Space may sleep in the middle of it.
3. **SSH key:** add your computer's public SSH key at huggingface.co/settings/keys.
4. **Enable Dev Mode** in the Space settings, then connect from your computer:
   ```bash
   hf spaces ssh <username>/<space-name>
   ```
   This uses the `hf` command from the `huggingface_hub` package. Alternatively, use VS Code's
   Remote - SSH extension with the address shown in the Dev Mode panel.
5. **Start tmux** inside the Space, then run the commands below with `/data/bench` and
   `/data/results` as the folders:
   ```bash
   tmux new -s bench
   cd /app
   ```
   Detach with `Ctrl+B` then `D`. Reconnect later and run `tmux attach -t bench`.

`HF_TOKEN` and `SARVAM_API_KEY` are already set inside the Space from its secrets.

**Don't use the web app during a run.** The app and the benchmark share the same GPU, and neither
can free the other's models. If the app has models loaded, press **Refresh** in the Dev Mode panel
to restart it before you start. The app restarts in a separate process, so this doesn't affect a
running benchmark.

To copy results to your computer, use `scp` with the same SSH address, or download them through
VS Code.

## 1. Export the data

```bash
python prepare_datasets.py --out /data/bench --per-source 500 \
    --sources fleurs-hi lahaja kathbath-hi kathbath-sa mucs
```

- `--per-source 500` takes 500 clips per source, spread across speakers with a fixed seed
  (`--seed 13`), so the same sample comes out every time. Use `0` for all clips.
- Rerunning is safe. Clips that are already exported are kept, so you can add sources later.
- The script prints clips and speakers per source. **Before running models**, open about 20
  transcripts per source and note their conventions (digits, punctuation, Latin-script words).

## 2. Run the models

Run one variety at a time. Each model runs on every clip, then it is unloaded before the next one
loads, so only one model (plus the loopback judge during TTS) uses the GPU at a time.

```bash
# Hindi
python run_benchmark.py --manifest /data/bench/manifest.csv --out /data/results/hi --languages hi \
    --asr koyal indic-conformer-ctc indic-conformer-rnnt whisper-large-v3-turbo sravaani tara qwen3-asr \
          omnilingual-asr indicwhisper-hi \
    --tts bulbul-v3 mms-tts-hin indic-parler-tts --judge koyal --tts-per-language 200 --utmos

# Hindi–English
python run_benchmark.py --manifest /data/bench/manifest.csv --out /data/results/hi-en --languages hi-en \
    --asr koyal indic-conformer-rnnt whisper-large-v3-turbo tara qwen3-asr srota sarvam-saaras-v3 \
    --tts bulbul-v3 indic-parler-tts --judge srota --tts-per-language 100 --utmos

# Sanskrit
python run_benchmark.py --manifest /data/bench/manifest.csv --out /data/results/sa --languages sa \
    --asr indic-conformer-ctc indic-conformer-rnnt whisper-large-v3-turbo sravaani omnilingual-asr \
          indicwhisper-sa \
    --tts indic-parler-tts --judge indic-conformer-rnnt --tts-per-language 100 --utmos
```

- **Try it small first:** add `--limit 20` to run 20 clips per variety and check every model works.
- **Resuming:** each finished result is saved at once. If a run stops, run the same command again
  and it carries on. Failed clips are retried, once automatically and again on every rerun.
- **API models** (`sarvam-saaras-v3`, `bulbul-v3`) charge per call. Check the cost for your clip
  count, or use `--sources` and `--limit` to run them on a subset.
- **Listening tests:** `--save-audio` keeps the TTS WAV files.
- **Rebuilding the tables** without running anything: add `--summarize-only`.

## 3. Results (in `--out`)

| File | Content |
|---|---|
| `asr_summary.csv` | Corpus metric per model (normalized WER for hi, script-tolerant WER for hi-en, CER for sa), with 95% ranges from resampling whole **files** and whole **speakers** |
| `asr_pairs.csv` | Model A − model B with both ranges, and a verdict (based on speakers when available) |
| `asr_by_source.csv` | The same metric split by dataset (FLEURS vs LAHAJA vs Kathbath) |
| `asr_rows.csv` | Every clip × model result (raw, normalized and script-tolerant WER, CER, latency, RTF) |
| `tts_summary.csv` | Per engine: loopback error, UTMOS, RTF, and duration/speech-rate/pitch-range ratios against the human recording, with 95% ranges |
| `tts_rows.csv` | Every text × engine result |
| `excluded.csv` | Clips left out of a comparison because not every model scored them |
| `run_config.json` | The exact command settings and clip counts |

Models are compared only on clips where **every** selected model produced a scored transcript, as in
the app. Report the speaker-level range when a source has speaker IDs: clips from the same speaker
are not independent, so file-level ranges are too narrow.

## Points for the paper

- **Training overlap:** some models were probably trained on Kathbath or MUCS training data. Only
  test or valid splits are used here, but overlap cannot be ruled out. Say so.
- **Pinned revisions:** set the `*_REVISION` variables (MODELS.md) before the runs you report.
- **T4 GPUs:** run large models one at a time. Omnilingual 3B in float32 uses about 11 GB of the
  16 GB. The app and the runner free other models first when the GPU is short of memory.
