<!--
DRAFT. ZONOS3-Small is released (Zyphra/ZONOS3-Small, Apache-2.0) and its DFlash2 draft is pinned in SGLang-Omni (sgl-project/sglang-omni#5865).
- Still open: the author line and acknowledged names are marked TODO(authors).
- Part 2's engine numbers come from the engine deep dive (PR 322); confirm they hold on the released checkpoint before merging. TODO(engine)
- Figures copied from PR 315 and PR 322 sit in images/ next to this file.
-->

# Speculative Decoding for ZONOS3-Small on SGLang-Omni

*Zyphra & SGLang-Omni Team* <!-- TODO(authors): confirm author line and contributor names -->

## TL;DR

- **What we serve.** ZONOS3-Small, Zyphra's open 61B-parameter speech and text model, runs in SGLang-Omni on one H200 or two H100s. One OpenAI-compatible server handles transcription, translation, captioning, audio chat, speech and sound generation.
- **What we built.** Speculative decoding for its text output: a DFlash2 draft trained on the released checkpoint, served through SGLang's DFlash worker and pinned in SGLang-Omni's draft registry. It is opt-in: a drafted server serves greedy text only.
- **What it gives.** On one H200, chat is **1.70x** faster and transcription **2.72x** faster at one client. With 12 running requests the gain holds to 16 clients (**1.24x** chat, **1.85x** transcription). GSM8K and LibriSpeech WER are unchanged.
- **What it took.** A draft that reads a model with no residual stream, a verify state that limits how many requests fit, and a retrain after the release checkpoint made the first draft useless.

> **Deep dives.** The engine work is covered in [ZONOS3-Small on SGLang-Omni](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/322). Speculative decoding across 15 speech and omni models, including the under-load analysis and the arithmetic behind it, is in [The Architecture Decides: Speculative Decoding for Speech and Omni Models](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/315). <!-- TODO: swap PR links for the merged post links -->

## 1. ZONOS3-Small in Brief

[ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) is an Apache-2.0 mixture-of-experts model with 61 billion total and 3.9 billion active parameters. Its 48 layers mix Gated DeltaNet (GDN) and full attention 3:1, and every layer after the first routes each position to 8 of 256 experts. Three properties of this architecture shape everything in Part 3:

1. **Each decode step appends one row.** A row is either a text token or an audio row of 10 codes from 10 codebooks.
2. **There is no residual stream.** Each layer's token mixer reads a learned mix of earlier blocks of layers (block attention over residuals, *block AttnRes*). Drafts like EAGLE-3 and DFlash normally read the residual stream at a few layers, so here we had to decide what a "layer feature" is.
3. **GDN layers carry state.** Verifying a block of drafted tokens keeps one GDN state per drafted position, and that state, not the KV cache, decides how many drafted requests fit on a GPU.

## 2. Serving ZONOS3-Small in SGLang-Omni

SGLang-Omni serves the released checkpoint directly from the Hub. Loading expands the NVFP4 experts to BF16, about 114 GiB of weights, so the model needs one H200, or two H100s with tensor parallelism. Audio inputs go through the checkpoint's own wave encoder at 15 frames per second. A transcription packs four frames into each prompt row and a voice reference packs two, so eight seconds of audio is 30 rows for transcription and 60 for voice cloning.

We also optimized the decode loop: row preparation, expert routing and execution, block AttnRes reductions, audio sampling and CUDA Graph capture. On English SeedTTS voice cloning at 16 concurrent requests, the final server is faster than the baseline by: <!-- TODO(engine): confirm on the released checkpoint -->

| Hardware | Non-streaming | Streaming |
|---|---:|---:|
| One H200 | +14.43% | +14.71% |
| Two H100s | +12.66% | +13.62% |

None of these runs uses speculative decoding. The [engine deep dive](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/322) has each change, its kernels and the latencies.

## 3. Speculative Decoding

### 3.0 A short primer

A model writes one token per decode step, and at small batch sizes each step is bound by reading the weights from memory, not by arithmetic. **Speculative decoding** uses the spare arithmetic: a small **draft** model guesses the next few tokens, and the full model, the **target**, checks all of them in one forward pass. The round keeps the guesses up to the first one the target disagrees with and adds the target's own token there. Under greedy decoding the output matches decoding without a draft, up to the same numerical differences that changing the batch size already causes.

<div align="center">
  <img src="images/spec-decode-round.svg" alt="One speculative round: the draft guesses four tokens, the target accepts two, rejects the third and discards the fourth, and adds its own token." width="90%">
</div>

The average number of tokens a round keeps, counting the target's own, is the **accept length**. A rule of thumb sets the speedup:

> **decoding speedup ≈ accept length ÷ round cost**, with the round cost counted in plain decode steps.

The draft speeds up only decoding, so the share of a request spent decoding dilutes the end-to-end gain. The drafts in this post come in three kinds:

- **EAGLE-3-style:** a small head reads the target's hidden states and guesses one token per pass, feeding each guess back for the next.
- **DFlash:** a few-layer model reads hidden states from several target layers and fills a whole block of positions in one pass.
- **DFlash2:** DFlash plus a selector that re-ranks each position's top candidates from the target's head.

### 3.1 Speculative decoding in SGLang-Omni

Before ZONOS3-Small, we trained and served drafts for 15 speech and omni models. Nine of them now serve a draft by default, with the same output, the same API and no regression from 1 to 16 concurrent requests:

| Model | Draft | Faster at one request |
|---|---|:---:|
| Qwen3-ASR-1.7B | DFlash | 1.67x |
| MOSS-Transcribe-Diarize | DFlash | 1.68x short clips, 2.97x long audio |
| ARK-ASR-3B | DFlash | 2.02x |
| Fun-ASR-Nano | DFlash | 1.42x |
| Fun-CosyVoice3 | DSpark | 1.41x English, 1.54x Chinese |
| Ming-3.0-asr-tiny | DSpark (community) | 1.31x English, 1.16x Chinese |
| Ming-3.0-audio-flash | MTP (bundled) | 1.20–1.26x |
| MiniCPM-o 4.5 | DSpark (community) | 1.16x |
| Nemotron-3.5-Transcribe | MTP (bundled) | 1.21x English, 1.24x Chinese |

Every draft SGLang-Omni serves is pinned in one **draft registry**: the target, the stage it drafts for, the algorithm, the draft's Hugging Face repo, an immutable revision and its license. A serve command names only the draft's repo, and the server fills in the pinned revision. A draft without a stated license can never be on by default.

Three lessons from that work set up what follows:

- **The architecture decides first.** Five questions about a model's decode loop predict whether a draft will pay: what one step emits, how predictable the next step is, whether the draft can see what the output depends on, how much of a request is decoding, and what a target step costs next to a draft round. The clearest result: models that emit one text token per step accept 3–7 tokens per round, while multi-codebook TTS models, including ZONOS3-Mini, stay at 1.01–1.09 frames per round, below the 1.5 needed to break even.
- **Load changes the answer.** On short inputs the gain shrinks as requests are added, because the draft's per-round cost does not shrink with the batch. On long inputs such as hour-long meetings it grows, because each plain step gets more expensive while the draft's cost is shared.
- **A draft becomes a default only after it passes gates.** It must be faster at one request by more than run-to-run noise, keep the model's accuracy checks, lose no more than 3% throughput or 5% latency from 1 to 16 requests, fail no request the plain server accepts, and run in the model's CI.

The [speculative decoding deep dive](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/315) has the per-model results, the under-load measurements and the arithmetic from bytes read to speedup.

### 3.2 Training drafts, repeatably

A draft is only as good as its training data and recipe. Across those 15 models we settled on one pipeline, with two recipes for different kinds of target.

<div align="center">
  <img src="images/spec-decode-pipeline.svg" alt="Draft training pipeline: label with the target's own outputs, capture the features the draft reads, train, score offline with exact greedy rounds, then serve and gate." width="90%">
</div>

1. **Label with the target's own outputs, through the served path.** The draft learns to predict what *this* target writes, not what a dataset says. We build each training input exactly as the server feeds the target, then check that the target's top choice on the rebuilt input matches the served token (97.9–99.6% across models) before training. The server and a model's reference processor can disagree: Fun-ASR's server keeps an eighth of the audio frames, and prompts differ too.
2. **Capture the features the draft reads.** For ASR models we cache the audio embeddings once and train on the decoder alone.
3. **Train** the draft against those labels.
4. **Score offline** with an exact simulation of greedy rounds on held-out data, per language and per input length.
5. **Serve and gate** (Section 3.1).

**Recipe A: self-labelled drafts for ASR decoders.** Used for Qwen3-ASR (0.6B and 1.7B), Fun-ASR-Nano, ARK-ASR-3B, MOSS-Transcribe-Diarize and Ming-3.0-audio-flash.

- We label 0.9–1.7k hours of licensed audio with the target's greedy transcripts and train a 5-layer DFlash draft with a 48k-token vocabulary and a block of 8.
- Accept length reaches 3.8–5.4 at block 8 (7.1 for Ming-3 at block 16) across 2 to 19 languages. Against published drafts: Qwen3-ASR 5.4 vs 3.5, ARK-ASR 3.8 vs 1.2.
- Long audio needs its own phase. Drafts trained only on short clips collapsed past 30 seconds, to about 1.4 accepted tokens. A second phase on 30–240 s spans fixed it, and the MOSS-TD draft trained on files up to 90 minutes.

<div align="center">
  <img src="images/spec-decode-accept-by-language.svg" alt="Offline accept length by language for each ASR draft" width="90%">
</div>

**Recipe B: fine-tuned drafts for omni thinkers.** Used for Qwen3-Omni-30B-A3B and MiniCPM-o 4.5.

- We start from a public DFlash draft for the base LLM and fine-tune it on 165–170k of the thinker's own answers to text, image and audio prompts.
- A second stage fixes a weak workload without hurting the rest (Qwen3-Omni on GSM8K: 407 → 449 tokens per second).
- Qwen3-Omni transcription reached 1.86x at one request, against 1.63x for the earlier SpeechSpec draft.

**What held across models:**

- **A warm start beats training from scratch,** even when the starting draft accepts about 1.0 on the new target (MiniCPM-o: 4.08 vs 3.49).
- **More data beats more epochs** once held-out accept length stops rising while training accept length still climbs.
- **More accepted tokens are not always faster.** DFlash2 raised offline accept length on Qwen3-ASR-1.7B by 5%, but its full-vocabulary head makes each round read 11% more memory, and served throughput did not improve. On MOSS-TD, where requests are long and decode-heavy, the same change made it 3–8% faster. A draft change pays only where the extra accepted tokens outgrow the extra cost per round.

ZONOS3-Small tests this pipeline harder than any earlier target. It is a 61B model with no residual stream for the draft to read, and half of what it writes cannot be drafted at all.

### 3.3 Drafting ZONOS3-Small

#### What can be drafted

We draft text rows only: transcription, translation, chat, captioning and text continuation. An audio row is ten sampled codes, and a drafted row is accepted only if all ten match. Codebooks are delayed by one step each, so one audio row holds codes from ten different frames:

<div align="center">
  <img src="images/zonos3-small-delayed-rows.svg" alt="Codebook 0 starts frame 0 on row 0. Codebook 9 finishes it on row 9, just as codebook 0 starts frame 9." width="90%">
</div>

On multi-codebook TTS models, ZONOS3-Mini among them, the best lossless drafts kept 1.01–1.09 frames per round (Section 3.1), so audio rows stay on plain decoding.

A drafted engine decodes greedy text only. SGLang-Omni rejects every other request on it with HTTP 400 and a message that names the cause: speech and sound generation, scripted text, guidance above 1, `top_logprobs` above 0 and text temperature above 0. There is no per-request fallback to plain decoding. That is why the draft stays **off by default**: a server that turned it on would stop serving speech. To use it, run a separate text server with the draft beside a plain server for speech.

#### What the draft reads

SGLang's DFlash worker asks the target for the output of a few layers. Block AttnRes has no such output as a tensor: a layer's result exists only inside the mix the next layer's token mixer reads. So we define a layer feature as that **mixer input**. The draft reads the mixer inputs of layers 3, 24 and 43 and the backbone's final hidden state.

The draft holds no copy of the target's embedding or text head. It proposes through the target's own text-row embedding and its vocabulary-sharded text head, so a text row means the same thing to both models.

#### The draft

| | |
|---|---|
| Kind | DFlash2: DFlash with a candidate selector |
| Size | 569M parameters, 5 Qwen3-style sliding-window layers |
| Block | 8 positions: 7 drafted tokens per round |
| Reads | Mixer inputs of layers 3, 24 and 43, and the final hidden state |
| Released as | [wilsonzheng0327/ZONOS3-Small-dflash2](https://huggingface.co/wilsonzheng0327/ZONOS3-Small-dflash2), Apache-2.0 |

#### The data: self-distillation from a 61B target

Following Recipe A, the draft learns from ZONOS3-Small's own greedy outputs, not from reference transcripts or reference answers. It was trained from scratch on 339,812 requests and 110.3M positions:

- **Transcription:** ZONOS3-Small's transcripts of about 132k LibriSpeech training clips (CC BY 4.0).
- **Chat:** its answers to all 207,565 prompts of UltraChat's training split (MIT).

Training ran on one H200 in three stages: 6 epochs as a DFlash draft on the transcripts and the first 100,000 UltraChat prompts, 3 more epochs on all the data, then 2 epochs as DFlash2 with the selector. The UltraChat test prompts and LibriSpeech test clips used below were left out.

#### How much data

The draft's first release trained on 100,000 UltraChat prompts. Doubling the chat data to all 207,565 raised chat acceptance most, as expected, and lifted served chat at every load:

| Training data | Chat accept length (offline) | Transcription accept length (offline) | Served chat, 1 client | Served chat, 16 clients |
|---|---:|---:|---:|---:|
| 232k requests, 59.3M positions | 2.63 | 6.17 | 240 tok/s | 1004 tok/s |
| 340k requests, 110.3M positions | **2.81** | **6.27** | **254 tok/s** | **1105 tok/s** |

Offline accept length is an exact greedy simulation on 300 held-out prompts or clips. Served numbers use one H200 with 12 running requests.

Transcription accepts more than twice as many tokens per round as chat: a transcript is nearly determined by the audio, while an open answer has many plausible next tokens.

#### The checkpoint

Our first ZONOS3-Small draft was trained on a pre-release checkpoint, where it served chat about 2x faster at one request on one H200. The released checkpoint ships its own trained wave encoder and NVFP4 experts, and on it that draft accepts far fewer tokens. With 12 running requests on one H200, chat ran at 1.01x at one client and 0.74x at 16, slower than no draft at all.

We retrained the draft from scratch on the released checkpoint (revision `39209811e793187767dc8cd633aee2314c5b44ae`) and replaced the registry pin in [sgl-project/sglang-omni#5865](https://github.com/sgl-project/sglang-omni/pull/5865). The new draft has the same architecture and tensor shapes as the old one, so nothing else in serving changed. **A draft is tied to its target's exact weights**, and moving the target means retraining the draft.

#### Fitting the verify state

A verify pass keeps one GDN state per drafted position, about 9 times the state of a plain decode step. That memory, not the KV cache, sets how many drafted requests fit:

| GPUs | Running requests with the draft | Why |
|---|---:|---|
| One H200 | 4 | The BF16 target and draft leave 3.30 GiB; 4 requests need 2.43 GiB of verify state |
| Two H100s | 12 | At 16, the KV cache is left 0.1 GiB |
| Two H200s | 32 | Against 12 slots, 32 raised greedy chat at 32 requests from 1225 to 1752 tok/s |

A drafted engine also overlaps each round's host work with the next round on the GPU, and its prefill replays a captured CUDA Graph.

On a dedicated H200, giving the engine more memory raises the limit to 12:

```bash
--tts_engine.gpu_memory_fraction 0.91 --tts_engine.engine.max_running_requests 12
```

#### End to end: what a user gets today

One H200, `Zyphra/ZONOS3-Small` at revision `39209811`, CUDA graphs, greedy decoding, `max_tokens` 512, closed-loop clients after one warm pass. Chat answers 100 held-out UltraChat prompts and transcription covers 200 held-out LibriSpeech clips. Each cell is output tokens per second with the draft, averaged over one run on each of two H200s, and in parentheses the speedup over a server without a draft at its default settings:

| Workload | Draft setting | 1 client | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Chat | 4 requests (default) | 254 (1.71x) | 605 (1.50x) | 612 (0.99x) | 616 (0.69x) |
| Chat | 12 requests | 254 (1.70x) | 610 (1.51x) | 842 (1.36x) | 1105 (1.24x) |
| Transcription | 4 requests (default) | 353 (2.70x) | 663 (2.11x) | 714 (1.59x) | 713 (1.17x) |
| Transcription | 12 requests | 356 (2.72x) | 673 (2.14x) | 899 (2.00x) | 1134 (1.85x) |

- **The default limit caps the gain.** With 4 running requests, extra clients wait in the queue, and chat at 16 clients is slower than no draft. Use the 12-request setting on a dedicated H200.
- **Accuracy is unchanged.** With the 12-request setting, GSM8K on all 1,319 test questions is 85.7% with the draft and 85.2% without. LibriSpeech WER on the 200 clips is 1.24–1.27% with the draft and 1.22–1.27% without, from 1 to 16 clients.
- **Answers are not identical, and neither are plain ones.** At one client, 84 of 100 greedy chat answers differ from the server without a draft. Without a draft, 85 of 100 also differ between one and four clients.

**An independent rerun.** We repeated the sweep on a separate H200 with our own held-out sets: the first 100 prompts of UltraChat's test split and the first 200 LibriSpeech test-clean clips, two runs per setting. The plain server matched the table above within 2% for chat (147, 392, 613 and 896 tok/s). Drafted chat came out 3–8% lower in most cells, consistent with prompts that accept a little less. The exception is chat at 16 clients with 12 requests: **1.06x** (914 and 984 tok/s in two runs), against 1.24x above. GSM8K again showed no loss (87.8% with the draft, 86.1% without, with a different prompt format). Treat the 16-client chat gain as workload-dependent.

#### What's next for ZONOS3-Small drafts

- **Two GPUs and H100.** The new draft has been measured only on one H200.
- **On by default.** The draft keeps accuracy and is faster at one request, but it fails two gates: a drafted engine rejects speech requests the plain server accepts, and at the default limit chat at 16 clients is slower than no draft. A per-request fallback to plain decoding would let one server do both.
- **More concurrency.** The verify state, not the weights, limits a drafted engine. A smaller state per drafted position would raise the default limit and recover the 16-client gain.

## 4. What's Next

- **Speech output.** We want to measure how soon a listener hears the first audio chunk as more requests arrive. The delayed codebooks also suggest an experiment: a wrong guess in codebook 9 changes a frame's sound but not the next step's input, so a draft might need to guess only the two codebooks that feed back.
- **Drafts in general.** The deep dive's list carries over: soft labels for sampled decoding, adaptive draft length, cheaper DFlash2 rounds, and bigger blocks where verifying is cheap.

## Try It

Follow the [SGLang-Omni installation guide](https://github.com/sgl-project/sglang-omni/blob/main/docs/get_started/installation.md), then serve the released checkpoint on one H200 (for two H100s, expose both with `CUDA_VISIBLE_DEVICES=0,1`):

```bash
sgl-omni serve --model-path Zyphra/ZONOS3-Small --port 8000
```

Transcribe a recording:

```bash
curl -fsS http://localhost:8000/v1/audio/transcriptions \
  -F model=Zyphra/ZONOS3-Small -F file=@recording.wav
```

For text tasks with the draft, start a separate server. It downloads the draft at the revision the registry pins:

```bash
sgl-omni serve --model-path Zyphra/ZONOS3-Small --port 8001 \
    --tts_engine.engine.speculative_algorithm DFLASH \
    --tts_engine.engine.speculative_draft_model_path wilsonzheng0327/ZONOS3-Small-dflash2
```

On a dedicated H200, append `--tts_engine.gpu_memory_fraction 0.91 --tts_engine.engine.max_running_requests 12` to run up to 12 requests at once. The [ZONOS3 cookbook](https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/zonos3.md) has the request formats for every task.

## Acknowledgments

We thank the Zyphra team for the model and the serving integration, Yuekai Zhang for SpeechSpec and his guidance on the training recipes, and the SGLang-Omni contributors who worked on the runtime, the benchmarks and the drafts. <!-- TODO(authors): confirm names -->

## Learn More

- [ZONOS3-Small on Hugging Face](https://huggingface.co/Zyphra/ZONOS3-Small) and its [DFlash2 draft](https://huggingface.co/wilsonzheng0327/ZONOS3-Small-dflash2)
- [SGLang-Omni](https://github.com/sgl-project/sglang-omni) and its [ZONOS3 cookbook](https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/zonos3.md)
- [ZONOS3-Small on SGLang-Omni: the engine deep dive](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/322)
- [The Architecture Decides: Speculative Decoding for Speech and Omni Models](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/pull/315)
