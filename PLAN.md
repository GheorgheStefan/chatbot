# PersonaBot — Plan for a Chatbot That Talks Like You

A step-by-step plan to build a voice-capable chatbot that:
1. **Listens & understands** what you say (speech-to-text + a real language model).
2. **Responds competently** (a capable LLM as the "brain").
3. **Learns your style** so it writes/talks the way *you* do.
4. Can be used to **draft replies to your friends in chat, in your voice** (with you approving before anything is sent).

> The core of the project is **the "brain" (a language model) + a persona layer that makes it sound like you**. Everything else (voice, chat integrations) plugs into that core.

---

## 0. How to read this plan

Each step has:
- **Goal** — what you're building.
- **Why** — how it serves the end product.
- **Deliverables** — concrete files/artifacts.
- **Implementation prompt** — a ready-to-paste prompt you can give to a coding agent (e.g. Copilot CLI) to actually build that step. Paste them one at a time, in order.

The plan is **phased**. You get something usable after Phase 1, and each later phase makes it more "you."

---

## Key decisions (recommended defaults baked in)

| Decision | Recommended default | Why | Alternative |
|---|---|---|---|
| **Where the model runs** | **Local** via **Ollama** (Metal-accelerated on your M-series Mac) | Your friends' chats are private; local = no data leaves your machine, free, no rate limits | Cloud API (OpenAI/Anthropic) for higher quality — swappable behind one interface |
| **How it learns your style** | **Prompt-based** first (style guide + few-shot examples + retrieval over your real messages) | Fast to iterate, no GPU, easy to "teach" by adding examples | **Fine-tuning (LoRA)** later for deeper cloning (Phase 6) |
| **Voice** | STT (Whisper) required; TTS optional | You said you want to *talk* to it; hearing it back is a bonus | Text-only mode always available |
| **Sending to friends** | **Human-in-the-loop "suggest reply"** (you approve/edit before sending) | Safer, avoids impersonation/consent problems, better quality | Full automation is intentionally **not** the default |

You can override any of these — tell the agent and it will adjust the relevant step.

> ⚠️ **Consent note (short, important):** A bot that answers *as you* can mislead people who think they're talking to the real you. Keep a human (you) in the loop, and consider telling close contacts you use an assistant. This plan is designed around *drafting* replies you approve, not silently impersonating you.

---

## Target architecture

```
                +-------------------+
   your voice → |  STT (Whisper)    | → text
                +-------------------+
                          │
                          ▼
       +-----------------------------------------+
       |            Conversation Engine          |
       |  history / memory  +  prompt builder     |
       +-----------------------------------------+
              │                        ▲
              ▼                        │ few-shot + retrieved "you" msgs
       +--------------+        +----------------------+
       |  LLM "brain" |        |  Persona layer        |
       | Ollama / API |        |  style guide + RAG    |
       +--------------+        +----------------------+
              │                        ▲
              ▼                        │
       reply text ──► TTS (optional) ──► you hear it
              │
              ▼
       "Suggest reply" mode ──► you approve/edit ──► send to friend
```

### Proposed repo structure
```
chatbot/
├─ README.md
├─ pyproject.toml            # deps (managed with uv or pip)
├─ .env.example              # config template (no secrets committed)
├─ .gitignore               # ignores data/, models/, .env
├─ Makefile                  # common commands
├─ config/
│  └─ settings.py            # pydantic-settings (reads .env)
├─ src/personabot/
│  ├─ app.py                 # Typer CLI entrypoints
│  ├─ llm/                   # model interface + ollama/openai clients
│  ├─ conversation/          # engine + memory
│  ├─ voice/                 # stt, tts, audio_io
│  ├─ persona/               # style_profile, prompt_builder, examples
│  ├─ ingest/                # chat-export parsers -> unified schema
│  ├─ rag/                   # embed, vector store, retriever
│  ├─ teaching/              # feedback capture + dataset builder
│  ├─ assistant/            # suggest_reply + integrations
│  └─ finetune/             # dataset build + LoRA instructions
├─ data/                     # gitignored: raw exports, vector db, sqlite
├─ models/                   # gitignored: local weights / LoRA adapters
└─ tests/
```

---

# PHASE 0 — Foundations & setup

**Outcome:** a clean, runnable project skeleton with config and a model provider you can call.

### Step 0.1 — Python 3.11 environment & tooling
- **Goal:** modern Python + isolated env (your system Python is 3.9.6; several libs are happier on 3.11).
- **Why:** avoids dependency pain in later phases (RAG, fine-tuning).
- **Deliverables:** `.python-version` (3.11), virtual env, `pyproject.toml`, `Makefile`, `.gitignore`, `.env.example`.
- **Implementation prompt:**
  > Set up a Python 3.11 project on macOS Apple Silicon. Install Python 3.11 via pyenv if not present, create a virtual environment, and initialize dependency management with `uv` (fallback to venv+pip). Create `pyproject.toml` for a package named `personabot` with a `src/` layout, a `Makefile` with targets (`install`, `run`, `test`, `lint`, `format`), a `.gitignore` that ignores `.env`, `data/`, `models/`, `__pycache__/`, and `.venv/`, and a `.env.example`. Add dev tools ruff + black + pytest and configure them in `pyproject.toml`. Verify the env works by printing the Python version.

### Step 0.2 — Config & secrets
- **Goal:** one typed config object read from `.env`.
- **Why:** clean switching between local/API models, storing paths and keys safely.
- **Deliverables:** `config/settings.py` (pydantic-settings), keys for `LLM_PROVIDER`, `OLLAMA_MODEL`, `OPENAI_API_KEY`, `WHISPER_MODEL`, `TTS_ENGINE`, `DATA_DIR`, etc.
- **Implementation prompt:**
  > Create `config/settings.py` using `pydantic-settings`. Define a `Settings` class that loads from `.env` with fields: `llm_provider` (default "ollama"), `ollama_model` (default "llama3.1:8b"), `ollama_host`, `openai_api_key` (optional), `openai_model`, `whisper_model` (default "small"), `tts_engine` (default "say"), `data_dir` (default "./data"), `log_level`. Provide a cached `get_settings()` accessor. Update `.env.example` to list every variable with comments. Add a `personabot config` CLI command that prints the resolved (non-secret) config.

### Step 0.3 — Install the local model runtime (Ollama)
- **Goal:** a working local LLM you can call.
- **Why:** this is the "brain"; local keeps private chats private and is free.
- **Deliverables:** Ollama installed + a model pulled; a smoke-test script.
- **Implementation prompt:**
  > On macOS Apple Silicon, install Ollama via Homebrew, start the Ollama service, and pull `llama3.1:8b` (also mention `qwen2.5:7b-instruct` as an alternative). Write a tiny `scripts/smoke_ollama.py` that sends a chat request and prints the reply, to confirm end-to-end connectivity. Document the commands in the README.

---

# PHASE 1 — Core text chat engine (the competent brain)

**Outcome:** you can have a coherent back-and-forth conversation in the terminal.

### Step 1.1 — Model interface + clients
- **Goal:** one `ChatModel` interface with Ollama and OpenAI implementations.
- **Why:** swap local/cloud without touching the rest of the app.
- **Deliverables:** `llm/base.py` (interface: `chat(messages, **opts) -> str`, plus a streaming variant), `llm/ollama_client.py`, `llm/openai_client.py`, `llm/factory.py` (chooses by config).
- **Implementation prompt:**
  > Create an abstract `ChatModel` in `src/personabot/llm/base.py` with methods `chat(messages: list[dict]) -> str` and `stream_chat(messages) -> Iterator[str]`, where messages use the `{"role","content"}` shape. Implement `OllamaChatModel` (using the `ollama` Python package, honoring host/model from settings) and `OpenAIChatModel` (using the `openai` package). Add `llm/factory.py` `get_chat_model()` that returns the right one based on `settings.llm_provider`. Include ret/timeout handling and unit tests that mock the network layer.

### Step 1.2 — Conversation engine + memory
- **Goal:** manage turn history, system prompt, and context-window trimming.
- **Why:** coherent multi-turn conversation; foundation for persona injection later.
- **Deliverables:** `conversation/engine.py`, `conversation/memory.py` (short-term rolling buffer + summarize-when-long; persist sessions to SQLite).
- **Implementation prompt:**
  > Create `conversation/engine.py` with a `ConversationEngine` that holds a system prompt and a running message list, exposes `send(user_text) -> assistant_text`, and calls the `ChatModel`. Add `conversation/memory.py` with a `Memory` class: keep the last N turns, and when tokens exceed a threshold, summarize older turns via the model into a compact "conversation summary" system note. Persist each session (id, messages, timestamps) to a local SQLite DB under `data/`. Write tests for trimming/summarization using a fake model.

### Step 1.3 — CLI chat interface
- **Goal:** a nice terminal chat you can actually use.
- **Why:** fastest way to test the brain and, later, to teach it.
- **Deliverables:** `personabot chat` command (Typer + Rich), streaming output, `/reset`, `/system`, `/save` commands.
- **Implementation prompt:**
  > Using Typer and Rich, add a `personabot chat` command that starts an interactive REPL against the `ConversationEngine`, streaming tokens as they arrive. Support in-chat commands: `/reset` (clear history), `/system <text>` (set system prompt), `/save` (persist session), `/exit`. Show role-colored output. Add a `--provider` flag to override the model at launch.

**✅ Milestone A:** end-to-end coherent text chat, local, swappable to API.

---

# PHASE 2 — Voice I/O (talk to it, optionally hear it)

**Outcome:** speak into the mic → it understands → replies (text and/or spoken).

### Step 2.1 — Audio capture + system deps
- **Goal:** record mic audio reliably, detect when you stop talking.
- **Why:** hands-free "talk to it" experience.
- **Deliverables:** `voice/audio_io.py` (mic capture via `sounddevice`, voice-activity detection via `webrtcvad` or `silero-vad`), `ffmpeg` installed.
- **Implementation prompt:**
  > Install `ffmpeg` via Homebrew. Create `voice/audio_io.py` that records microphone audio with `sounddevice` at 16kHz mono and uses voice-activity detection (`silero-vad`, fallback `webrtcvad`) to auto-stop when I stop speaking, returning a numpy waveform. Add a `personabot mic-test` command that records ~5s and reports levels, to confirm the mic works.

### Step 2.2 — Speech-to-text (Whisper)
- **Goal:** transcribe your speech accurately.
- **Why:** turns voice into text the brain understands.
- **Deliverables:** `voice/stt.py` using `faster-whisper` (CTranslate2, runs well on Apple Silicon CPU/Metal), model configurable.
- **Implementation prompt:**
  > Create `voice/stt.py` with a `Transcriber` class using `faster-whisper` (model from settings, default "small", `compute_type="int8"`). Method `transcribe(waveform_or_path) -> str`. Support automatic language detection but allow forcing a language via settings (I speak English + possibly another language). Add a `personabot transcribe <file>` command and a unit test using a short bundled sample.

### Step 2.3 — Text-to-speech (optional)
- **Goal:** hear the reply out loud.
- **Why:** natural conversational loop; optional.
- **Deliverables:** `voice/tts.py` with pluggable engines: macOS `say` (zero-setup), `piper` (local, better quality), and optionally ElevenLabs/OpenAI TTS (cloud, best; can even clone *your* voice).
- **Implementation prompt:**
  > Create `voice/tts.py` with a `Speaker` interface and implementations: `SayTTS` (macOS `say` command), `PiperTTS` (local Piper voice), and `CloudTTS` (ElevenLabs or OpenAI, keyed by settings). Choose engine from `settings.tts_engine`. Method `speak(text)` plays audio; `synthesize(text, path)` saves a wav. Add a `personabot say "..."` command to test each engine.

### Step 2.4 — Voice conversation loop
- **Goal:** wire mic → STT → engine → TTS into one command.
- **Deliverables:** `personabot talk` command (push-to-talk or VAD-driven), barge-in optional.
- **Implementation prompt:**
  > Add a `personabot talk` command that loops: capture speech (VAD auto-stop), transcribe, print my text, send to the `ConversationEngine`, print + speak the reply. Support push-to-talk (hold a key) and continuous (VAD) modes via a flag. Handle Ctrl-C cleanly and show latency timings for each stage.

**✅ Milestone B:** hold a spoken conversation with the bot.

---

# PHASE 3 — Persona layer: teach it to talk like *you* (prompt-based)

**Outcome:** the bot writes in your voice, learned from your real messages — no training required yet.

### Step 3.1 — Collect your chat data
- **Goal:** gather examples of how you actually text.
- **Why:** your style can only be learned from your real messages.
- **Deliverables:** exported chat files placed in `data/raw/` (WhatsApp `.txt`, Telegram/Messenger/Instagram/Discord JSON).
- **How-to (do this manually):** WhatsApp → chat → Export chat (without media); Telegram Desktop → Export chat history (JSON); Messenger/Instagram → Download Your Information (JSON); Discord → data package.
- **Implementation prompt:**
  > Create `data/raw/README.md` documenting exactly how to export chats from WhatsApp, Telegram, Messenger, Instagram, and Discord, and where to drop the files. Add a `.gitignore` rule so nothing under `data/raw/` is ever committed.

### Step 3.2 — Parse & normalize into one schema
- **Goal:** turn all exports into a unified list of messages tagged as `me` vs `other`.
- **Why:** downstream style analysis and retrieval need a consistent format.
- **Deliverables:** `ingest/whatsapp.py`, `ingest/telegram.py`, `ingest/messenger.py`, `ingest/normalize.py` → writes `data/normalized/messages.jsonl` with fields `{conversation_id, sender, is_me, timestamp, text, reply_to}`.
- **Implementation prompt:**
  > Create parsers in `src/personabot/ingest/` for WhatsApp `.txt` exports, Telegram JSON, and Messenger/Instagram JSON. Each yields a common `Message` dataclass `{conversation_id, sender, is_me, timestamp, text, reply_to_text}`. Add a `personabot ingest --me "<my display name(s)>"` command that runs all applicable parsers over `data/raw/`, marks my messages via the provided name(s), strips system lines/attachments, and writes `data/normalized/messages.jsonl`. Include unit tests with small fixture exports for each format.

### Step 3.3 — Build your style profile / style guide
- **Goal:** a compact, human-readable description of how you write, plus stats.
- **Why:** this is the heart of "talk like me" — injected into every prompt.
- **Deliverables:** `persona/style_profile.py` → `data/persona/style_guide.md` (LLM-summarized) + `style_stats.json` (metrics: avg length, emoji/punctuation frequency, common greetings/sign-offs, slang, capitalization habits, language mix, formality).
- **Implementation prompt:**
  > Create `persona/style_profile.py` that reads `data/normalized/messages.jsonl`, keeps only `is_me` messages, and computes style metrics: average/median message length, emoji usage rate + top emojis, punctuation/capitalization habits (e.g., lowercase starts, "..." usage), top n-grams/phrases, greeting and sign-off patterns, and language distribution. Then have it call the LLM with a sample of my messages to produce a concise `style_guide.md` describing my tone, vocabulary, formatting quirks, humor, and dos/don'ts. Save both `style_guide.md` and `style_stats.json` under `data/persona/`. Add a `personabot build-persona` command.

### Step 3.4 — Few-shot example bank
- **Goal:** curated `(incoming message → your reply)` pairs.
- **Why:** models imitate style best from concrete examples.
- **Deliverables:** `persona/examples.py` — selects high-quality reply pairs from your history into `data/persona/examples.jsonl`.
- **Implementation prompt:**
  > Create `persona/examples.py` that mines `messages.jsonl` for adjacency pairs where someone messaged me and I replied (using timestamps/reply links), filters to clean, self-contained, non-sensitive examples, and stores them as `{"context": <their message + short prior context>, "reply": <my reply>}` in `data/persona/examples.jsonl`. Provide a scoring heuristic (length, has substance, not just "ok"/"lol") to keep the best examples, and a CLI `personabot build-examples --max 500`.

### Step 3.5 — RAG over your messages (semantic retrieval)
- **Goal:** at reply time, fetch *your* most relevant past replies to similar situations.
- **Why:** grounds the style in real, situation-appropriate phrasing; scales beyond a fixed few-shot set.
- **Deliverables:** `rag/embed.py` (sentence-transformers `bge-small`/`all-MiniLM`, or OpenAI embeddings), `rag/store.py` (Chroma or FAISS), `rag/retriever.py`.
- **Implementation prompt:**
  > Build a retrieval layer: `rag/embed.py` wrapping `sentence-transformers` (default `BAAI/bge-small-en-v1.5`) with an OpenAI-embeddings fallback; `rag/store.py` using Chroma persisted under `data/vectors/`; `rag/retriever.py` with `index(examples.jsonl)` and `retrieve(query, k)` returning my most similar past `(context, reply)` pairs. Add `personabot index-persona` and make retrieval filter out near-duplicates. Unit-test retrieval with a tiny in-memory store.

### Step 3.6 — Persona prompt builder (assembly)
- **Goal:** combine style guide + retrieved examples + conversation into the final prompt.
- **Why:** this is what actually makes each reply sound like you.
- **Deliverables:** `persona/prompt_builder.py`; the engine uses it when persona mode is on.
- **Implementation prompt:**
  > Create `persona/prompt_builder.py` with `build_messages(incoming, history, k=6)` that assembles: (1) a system prompt embedding my `style_guide.md`, (2) k retrieved `(context→reply)` examples formatted as few-shot turns, (3) the current conversation/history, (4) the incoming message. Keep within the model's context budget (trim examples first). Wire a `--persona` flag into `personabot chat`/`talk`/`suggest` so the engine uses this builder. Provide the exact system-prompt template below as the default.

**Default persona system-prompt template** (used by 3.6):
```
You are drafting messages AS the user described below. Match their voice exactly.

# The user's style guide
{style_guide}

# Hard rules
- Write ONLY the message text, as if the user typed it. No preamble, no quotes, no "as an AI".
- Match their typical length, capitalization, punctuation, emoji use, and slang.
- Use the same language / language-mix they use with this contact.
- Stay consistent with the conversation so far. Don't invent facts about the user's life;
  if unsure, keep it vague or ask a natural follow-up the way the user would.

# Examples of how the user replies (context -> their reply)
{few_shot_examples}
```

**✅ Milestone C:** the bot's replies clearly sound like you.

---

# PHASE 4 — Teaching / feedback loop (make it better over time)

**Outcome:** correcting the bot permanently improves it — the "teach him how to talk" part.

### Step 4.1 — Capture corrections as gold examples
- **Goal:** when you edit a draft, save `(context → your edited reply)` as a new example.
- **Why:** turns everyday use into training signal; instantly improves few-shot/RAG.
- **Deliverables:** `teaching/feedback.py` (writes to `data/persona/examples.jsonl` + re-indexes), thumbs-up/down + edit capture in the CLI.
- **Implementation prompt:**
  > Create `teaching/feedback.py` with functions to record feedback on a draft: `accept(context, draft)`, `edit(context, draft, my_final)`, and `reject(context, draft, reason)`. Edited/accepted replies are appended to `examples.jsonl` (marked as gold) and the vector index is incrementally updated so they influence future retrieval immediately. In `personabot chat --persona` and the suggest-reply flow, after each draft prompt me to accept / edit / reject and route to these functions. Store all feedback events in SQLite for later fine-tuning.

### Step 4.2 — Explicit "coaching" commands
- **Goal:** let you *tell* it style rules in plain language ("be more sarcastic with Alex", "never use exclamation marks").
- **Why:** direct control over manner/tone, per contact if desired.
- **Deliverables:** editable `style_guide.md` + optional per-contact overrides in `data/persona/contacts/<name>.md`; a command to append rules.
- **Implementation prompt:**
  > Add a `personabot teach "<instruction>" [--contact NAME]` command that appends a natural-language style rule either to the global `style_guide.md` or to a per-contact override file `data/persona/contacts/<name>.md`. Update `prompt_builder.py` to merge global + per-contact style when a contact is specified. Add `personabot style --edit` to open the guide in $EDITOR.

### Step 4.3 — Preference dataset for later fine-tuning
- **Goal:** accumulate accepted/edited/rejected drafts in a structured store.
- **Why:** feeds Phase 6 (LoRA/DPO) if you later want deeper cloning.
- **Deliverables:** `teaching/dataset.py` exporting SFT and preference (chosen/rejected) datasets from the feedback log.
- **Implementation prompt:**
  > Create `teaching/dataset.py` that reads the SQLite feedback log and exports two datasets under `data/training/`: an SFT file (`{"messages":[...system, user=context, assistant=my_final]}` in JSONL) and a preference file (`{"prompt","chosen","rejected"}`). Add `personabot export-training` with train/val split and basic stats (counts, dedup).

**✅ Milestone D:** using it makes it better; you can steer tone in words.

---

# PHASE 5 — Respond-to-friends mode (the real-life use)

**Outcome:** paste a friend's message (or a thread) → get on-brand reply drafts → you approve/edit → send.

### Step 5.1 — Suggest-reply core
- **Goal:** given incoming message + recent thread + contact, produce 1–3 candidate replies in your style.
- **Why:** this is the product you described — replying to friends as you.
- **Deliverables:** `assistant/suggest_reply.py` + `personabot suggest` command.
- **Implementation prompt:**
  > Create `assistant/suggest_reply.py` with `suggest(incoming, thread=None, contact=None, n=3) -> list[str]` that uses the persona `prompt_builder` (global + per-contact style + RAG) to generate n varied drafts (vary temperature/length). Add a `personabot suggest` command that accepts the incoming message (and optional pasted thread / `--contact`), shows numbered drafts, and lets me pick/edit one — routing the choice into the Phase 4 feedback capture.

### Step 5.2 — Guardrails before anything leaves your hands
- **Goal:** prevent embarrassing/unsafe/secret-leaking drafts.
- **Why:** it speaks as you to real people.
- **Deliverables:** `assistant/guardrails.py` (PII/secret filters, blocklist topics, "are you sure" on sensitive content, never auto-send).
- **Implementation prompt:**
  > Create `assistant/guardrails.py` that screens drafts before display/sending: flag secrets/credentials, financial commitments, addresses, and a configurable sensitive-topic blocklist; require explicit confirmation for flagged drafts. Enforce a global invariant that nothing is ever sent without my explicit approval. Add tests for the filters.

### Step 5.3 — Delivery integration (pick one to start)
- **Goal:** get drafts into your actual chat app with minimal friction.
- **Why:** usability for daily use.
- **Options (recommended order):**
  1. **Clipboard/hotkey helper** — safest, app-agnostic: it copies the approved draft; you paste. (Recommended first.)
  2. **Local web UI** (FastAPI + minimal page) — paste incoming, click to copy reply; nice on desktop/phone-on-LAN.
  3. **Telegram bot** — a *bot account* you DM to get drafts (clean, ToS-friendly). *Not* a userbot on your own account (against ToS / risky).
- **Deliverables:** one integration under `assistant/integrations/`.
- **Implementation prompt (option 1):**
  > Create `assistant/integrations/clipboard.py` and a `personabot reply` command: I paste an incoming message, it shows drafts (Phase 5.1) with guardrails (5.2), and on approval copies the chosen/edited draft to the clipboard (via `pyperclip`) for me to paste into any chat app. Log the interaction for feedback/training.
- **Implementation prompt (option 2, optional):**
  > Add a minimal FastAPI app in `assistant/integrations/webui.py` with one page: a textarea for the incoming message + contact selector, a "Draft replies" button that calls `suggest`, shows drafts with copy buttons, and an edit box that saves my final version as gold feedback. Bind to localhost; document how to reach it from my phone over LAN.

**✅ Milestone E:** daily-usable "draft a reply as me" workflow.

---

# PHASE 6 — Fine-tune a personal model (advanced, optional)

**Outcome:** a model that has *internalized* your style (less reliance on long prompts). Do this once you have enough accepted examples (a few hundred to a few thousand).

### Step 6.1 — Build the training dataset
- **Goal:** convert your history + accepted drafts into instruction format.
- **Deliverables:** `finetune/build_dataset.py` → chat-format JSONL (reuses Phase 4.3 exporter).
- **Implementation prompt:**
  > Create `finetune/build_dataset.py` that combines mined history pairs (3.4) and gold feedback (4.3) into a deduplicated chat-format JSONL suitable for SFT, with the persona system prompt as the system turn, the incoming/context as the user turn, and my reply as the assistant turn. Output train/val splits and print token statistics. Redact obvious PII.

### Step 6.2 — LoRA fine-tune (Apple Silicon local, or cloud)
- **Goal:** train a lightweight adapter cheaply.
- **Why:** LoRA is small/fast; MLX runs natively on your M-series.
- **Deliverables:** `finetune/mlx_lora.md` (local, MLX-LM) + `finetune/cloud_lora.md` (Unsloth/PEFT on Colab/RunPod) instructions and configs.
- **Implementation prompt:**
  > Write `finetune/mlx_lora.md` with exact commands to LoRA-fine-tune a small instruct model (e.g., `mlx-community/Llama-3.1-8B-Instruct-4bit` or `Qwen2.5-7B-Instruct`) on my dataset using `mlx_lm.lora` on Apple Silicon: data format expected, hyperparameters (rank, learning rate, iters), how to run training, and how to test the adapter. Also write `finetune/cloud_lora.md` covering the same with Unsloth on a Colab/RunPod GPU as a faster alternative. Include guidance on avoiding overfitting and how much data is "enough".

### Step 6.3 — Serve the fine-tuned model
- **Goal:** use your adapter through the same `ChatModel` interface.
- **Deliverables:** fuse adapter → GGUF → `ollama create` Modelfile, OR serve via MLX; a new provider option.
- **Implementation prompt:**
  > Document and script serving the fine-tuned model: fuse the LoRA adapter into the base, convert to GGUF, and create an Ollama model via a `Modelfile` (with my persona system prompt baked in) so it works behind the existing `OllamaChatModel`. Provide an MLX-serving alternative. Add `settings.llm_provider = "ollama"` + `ollama_model = personabot-me` wiring and a smoke test comparing base vs fine-tuned on held-out prompts.

**✅ Milestone F:** a "you-tuned" model, still swappable behind the same interface.

---

# PHASE 7 — Evaluation, safety, privacy, deployment

**Outcome:** you can measure "does it sound like me?", it's safe, private, and easy to run.

### Step 7.1 — Style-match evaluation
- **Goal:** quantify how close drafts are to your real replies.
- **Deliverables:** `eval/style_eval.py` — on a held-out set, compare drafts vs your real replies via embedding cosine similarity, length/emoji/punctuation distribution match, and an optional LLM-judge ("is this in the user's voice? 1–5").
- **Implementation prompt:**
  > Create `eval/style_eval.py` that takes held-out `(context → my real reply)` pairs, generates drafts with the current system, and reports: mean embedding cosine similarity to my real reply, distribution match for length/emoji/punctuation vs `style_stats.json`, and an LLM-as-judge voice-match score. Output a small report and a single "style score". Add `personabot eval`.

### Step 7.2 — Safety & consent guardrails (final pass)
- **Goal:** enforce human-in-the-loop, add a disclosure helper, secrets scanning.
- **Implementation prompt:**
  > Harden safety: ensure no code path can auto-send without approval; add a `personabot disclose` snippet I can send to contacts explaining I use an assistant to help draft replies; add a secrets/credentials scanner over any data I import; and add a config kill-switch that disables all integrations. Write tests asserting the no-auto-send invariant.

### Step 7.3 — Privacy hardening
- **Goal:** keep private chats private.
- **Deliverables:** everything local by default; `data/` and `models/` gitignored; optional at-rest encryption for `data/`; a `personabot wipe` command.
- **Implementation prompt:**
  > Add privacy features: confirm `.gitignore` excludes all personal data; provide optional at-rest encryption for `data/` (e.g., an encrypted SQLite/`cryptography`-based file vault) unlocked by a passphrase from the keychain; and a `personabot wipe` command to securely delete all imported data, vectors, and logs. Document the privacy model in the README.

### Step 7.4 — Packaging & DX
- **Goal:** one-command setup and run.
- **Implementation prompt:**
  > Finalize developer experience: a `make setup` that installs everything (Python, Ollama, ffmpeg, models), a comprehensive README (quickstart, each command, the persona workflow, safety notes), pre-commit hooks (ruff/black), and a `personabot doctor` command that checks all dependencies (Ollama running, model pulled, mic available, ffmpeg present) and reports what's missing.

**✅ Milestone G:** measurable, safe, private, one-command project.

---

## Suggested build order (fastest path to value)
1. **Phase 0 → 1** — get a working local chatbot (½–1 day).
2. **Phase 3** — the payoff: make it sound like you (biggest impact).
3. **Phase 5** — start actually drafting replies to friends.
4. **Phase 4** — turn daily use into improvement.
5. **Phase 2** — add voice when you want the "talk to it" experience.
6. **Phase 6** — fine-tune once you've collected enough gold examples.
7. **Phase 7** — evaluation/safety/privacy/packaging (do 7.2–7.3 sooner if you'll import real chats early).

## Recommended stack (all Apple-Silicon friendly)
- **Brain:** Ollama (`llama3.1:8b` / `qwen2.5:7b-instruct`) local; OpenAI/Anthropic optional via the same interface.
- **STT:** faster-whisper. **TTS:** macOS `say` → Piper → (optional) ElevenLabs/OpenAI.
- **RAG:** sentence-transformers (`bge-small`) + Chroma. **Config:** pydantic-settings.
- **CLI:** Typer + Rich. **Data:** SQLite + JSONL. **Fine-tune:** MLX-LM (local) or Unsloth (cloud).

## First command to run next
> "Implement Phase 0, Step 0.1 and 0.2." (Then proceed step by step using the prompts above.)
