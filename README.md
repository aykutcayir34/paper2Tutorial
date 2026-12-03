# paper2Tutorial

Convert AI research papers (**PDF**, **arXiv ID/URL**, **Markdown**, or **TXT**) into **3–10 minute** Manim-animated explainer videos (3Blue1Brown-style) — supporting **Voiceover**, **Text-Only (Silent Animated Captions)**, and **Voice + Text** modes in **Turkish (`tr`)** and **English (`en`)**.

---

## Key Features

- **Multi-Source Paper Ingestion**: Accepts local `.pdf` (via PyMuPDF), arXiv IDs/URLs (e.g., `1706.03762` with local download cache), `.md`, and `.txt` files.
- **3Blue1Brown-Style Manim Animations**: Hybrid renderer combining deterministic visual templates (`title_card`, `flowchart`, `architecture`, `math_derivation`, `bar_chart`, `concept_diagram`, `summary`) with AST-sandboxed LLM-generated custom Manim scenes and automatic fallback recovery.
- **Flexible Narration Modes**:
  - `voice`: Spoken neural voiceover synced to animated diagrams and equations.
  - `text` (`--text-only`): Silent MP4 (with clean silent AAC track for universal browser/YouTube compatibility) featuring animated on-screen text captions paced at comfortable reading WPM.
  - `voice_and_text`: Spoken voiceover paired with animated on-screen captions.
- **Strict 3–10 Minute Duration Guarantee (180–600s)**: WPM-budgeted storyboard planning + measured audio/reading timing + automatic `StoryboardPlanner.rebalance_storyboard` feedback loop (up to 2 passes).
- **Multi-Provider LLM & TTS**:
  - **LLMs**: `gemini`, `openai`, `anthropic`, and zero-key deterministic `mock` mode.
  - **TTS**: `edge` (free Microsoft neural voices), `gemini`, `openai`, `elevenlabs`, and `silent`.
- **Resumable Checkpoints & Editable Storyboards**: Saves `paper.json`, `analysis.json`, `storyboard.json`, `subtitles.srt`, and `manifest.json` inside `work_dir`. Run `plan-only`, tweak `storyboard.json` by hand, and render with `render-storyboard`.
- **Broadcast-Ready FFmpeg Composition**: Exact scene duration alignment (`tpad` / `trim`), EBU R128 loudness normalization (`-16 LUFS`), optional background music ducking, optional burned SRT subtitles, and `ffprobe` verification.

---

## Architecture

```mermaid
flowchart LR
    A["Paper Source<br/>(PDF / arXiv / MD / TXT)"] --> B["Ingestion<br/>paper.json"]
    B --> C["LLM Pedagogical Analysis<br/>analysis.json"]
    C --> D["Storyboard Planner<br/>(180-600s WPM Budget)<br/>storyboard.json"]
    D --> E["TTS / Silent Text Timing<br/>AudioArtifact + SRT"]
    E --> F{"Duration in<br/>180-600s?"}
    F -- "No (up to 2 passes)" --> D
    F -- "Yes" --> G["Manim SceneRenderer<br/>(Hybrid + AST Safety + Fallback)"]
    G --> H["FFmpeg VideoComposer<br/>(Mux + Loudnorm + Concat + BGM/SRT)"]
    H --> I["ffprobe Verification<br/>Final MP4 + SRT + manifest.json"]
```

---

## Installation

### 1. System Dependencies

`paper2Tutorial` requires **FFmpeg** (`ffmpeg` + `ffprobe`) and **Manim** system libraries. **LaTeX** (`pdflatex` + `dvisvgm`) is optional but recommended for crisp mathematical equations via `MathTex` (a clean `Text` fallback is used automatically if LaTeX is absent).

**Ubuntu / Debian:**

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libcairo2-dev libpango1.0-dev pkg-config python3-dev
# Optional (recommended for LaTeX MathTex rendering):
sudo apt-get install -y texlive texlive-latex-extra dvisvgm
```

**macOS (Homebrew):**

```bash
brew install ffmpeg cairo pango pkg-config
# Optional (for LaTeX MathTex):
brew install --cask mactex-no-gui
```

### 2. Install Python Package

```bash
# Core install (includes Pydantic, PyYAML, Typer, Rich, PyMuPDF, edge-tts, Manim)
pip install -e .

# With LLM provider SDKs:
pip install -e ".[gemini]"      # Google Gemini
pip install -e ".[openai]"      # OpenAI
pip install -e ".[anthropic]"   # Anthropic Claude
pip install -e ".[all,dev]"     # All providers + pytest & ruff
```

### 3. Verify Environment

```bash
paper2tutorial doctor
```

---

## Narration Modes (`voice` vs `text` vs `voice_and_text`)

| Mode | CLI Flag | Audio Track | On-Screen Animated Captions | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **`voice`** (default) | `--narration-mode voice` | Spoken TTS (normalized to `-16 LUFS`) | Off (sidecar `.srt` still generated) | YouTube / lecture-style narrated explainers |
| **`text`** | `--text-only` or `--narration-mode text` | Clean silent 48 kHz stereo AAC track | **On** (animated captions timed at reading WPM) | Silent autoplay feeds, reading-first learners, zero-TTS workflows |
| **`voice_and_text`** | `--narration-mode voice_and_text` | Spoken TTS (normalized to `-16 LUFS`) | **On** (captions synced with voiceover) | Maximum accessibility & bilingual study |

---

## 3–10 Minute Duration Guarantee

Every production video is strictly constrained to **`[180s, 600s]`** (3 to 10 minutes):

1. **Configuration Guardrails**: `DurationConfig` validates `180 <= min_sec <= target_sec <= max_sec <= 600` (unless `allow_short_test: true` is explicitly set in tests).
2. **WPM-Aware Storyboard Budgeting**: Word counts per scene are planned using language- and mode-specific rates (`speaking_wpm_tr=130`, `speaking_wpm_en=150`, `reading_wpm_tr=145`, `reading_wpm_en=165`).
3. **Closed-Loop Rebalancing**: After TTS synthesis (or silent reading-duration estimation), `Paper2TutorialPipeline` measures actual scene durations. If the total falls outside `[min_sec, max_sec]`, it invokes `StoryboardPlanner.rebalance_storyboard(...)` and re-synthesizes only the adjusted scenes (up to 2 passes) before rendering Manim animations.

---

## CLI Usage

### Zero-Key Instant Demo (Sample Transformer Paper)

Try the full planning or rendering workflow immediately with zero API keys using the bundled `examples/attention_mini_paper.md`:

```bash
# 1. Inspect your system environment
paper2tutorial doctor

# 2. Generate an editable storyboard in Turkish (zero API keys)
paper2tutorial plan-only examples/attention_mini_paper.md \
  --llm mock --lang tr --duration 240 --work-dir work_demo

# 3. Full silent text-only explainer video (no API keys, no TTS required)
paper2tutorial run examples/attention_mini_paper.md \
  --llm mock --text-only --mode template --quality low \
  --lang en --duration 210 --output output/attention_text_only.mp4
```

### Production Examples (Real LLM + Neural Voiceover)

```bash
export GEMINI_API_KEY="your-gemini-key"

# From an arXiv paper ID in Turkish with free Edge neural TTS (5 min target)
paper2tutorial run 1706.03762 \
  --lang tr --narration-mode voice --duration 300 \
  --llm gemini --tts edge --theme 3b1b_dark --quality medium

# From a local PDF in English, silent text-only mode with academic light theme
paper2tutorial run path/to/paper.pdf \
  --lang en --text-only --duration 240 \
  --llm gemini --theme academic_light --quality high

# Two-step human-in-the-loop workflow: plan -> hand-edit storyboard.json -> render
paper2tutorial plan-only 1706.03762 --lang en --llm gemini -o my_storyboard.json
# ... edit my_storyboard.json narration, equations, or key points ...
paper2tutorial render-storyboard my_storyboard.json --tts edge --quality high -o final.mp4

# Generate a starter YAML configuration file
paper2tutorial init-config -o paper2tutorial.yaml
paper2tutorial run 1706.03762 -c paper2tutorial.yaml
```

### CLI Commands Summary

| Command | Description |
| :--- | :--- |
| `paper2tutorial run <source>` | Full end-to-end pipeline from paper source to verified MP4 + SRT + manifest |
| `paper2tutorial plan-only <source>` | Run ingestion, analysis, and storyboard planning to emit editable `storyboard.json` |
| `paper2tutorial render-storyboard <json>` | Render TTS/timings, Manim scenes, and FFmpeg MP4 from an existing `storyboard.json` |
| `paper2tutorial init-config` | Create a starter `paper2tutorial.yaml` configuration file |
| `paper2tutorial doctor` | Check `ffmpeg`, `ffprobe`, `manim`, `pdflatex`, `dvisvgm`, Python deps, and API key env vars |

---

## YAML Configuration Reference

See [`paper2tutorial.example.yaml`](paper2tutorial.example.yaml) for a fully documented configuration template. Key sections:

- `language`: `"tr"` | `"en"`
- `narration_mode`: `"voice"` | `"text"` | `"voice_and_text"`
- `llm`: `provider` (`gemini`, `openai`, `anthropic`, `mock`), `model`, `api_key_env`, `base_url`, `temperature`, `max_tokens`
- `tts`: `provider` (`edge`, `gemini`, `openai`, `elevenlabs`, `silent`), `voice_tr`, `voice_en`, `rate`
- `duration`: `target_sec` (`300`), `min_sec` (`180`), `max_sec` (`600`), `scene_padding_sec`, WPM parameters
- `animation`: `mode` (`hybrid` | `template`), `theme` (`3b1b_dark` | `academic_light` | `midnight_neon`), `quality` (`low` | `medium` | `high`), `fps`, `max_retries`, `max_workers`
- `composition`: `burn_subtitles`, `bgm_path`, `bgm_volume_db`, `audio_lufs`, `crossfade_sec`
- `work_dir`, `output_dir`, `cache_dir`, `resume`

---

## Türkçe Hızlı Başlangıç (Turkish Quickstart)

`paper2Tutorial`, yapay zeka makalelerini (PDF, arXiv linki/ID'si veya Markdown/TXT) **3–10 dakika** uzunluğunda, 3Blue1Brown tarzında Manim animasyonlu Türkçe veya İngilizce eğitim videolarına dönüştürür.

### 1. Kurulum ve Ortam Kontrolü

```bash
pip install -e ".[all,dev]"
paper2tutorial doctor
```

### 2. API Anahtarı Olmadan Hızlı Deneme (Örnek Makale ile)

```bash
# Türkçe storyboard oluşturma (ücretsiz, sıfır API anahtarı)
paper2tutorial plan-only examples/attention_mini_paper.md \
  --llm mock --lang tr --duration 240

# Sessiz, animasyonlu metin anlatımlı (--text-only) video üretimi
paper2tutorial run examples/attention_mini_paper.md \
  --llm mock --text-only --lang tr --mode template --quality low --duration 210
```

### 3. Gerçek LLM + Türkçe Sesli Anlatım (Edge TTS)

```bash
export GEMINI_API_KEY="anahtariniz"

# arXiv ID ile 5 dakikalık Türkçe sesli eğitim videosu
paper2tutorial run 1706.03762 \
  --lang tr --narration-mode voice --duration 300 \
  --llm gemini --tts edge --theme 3b1b_dark --quality medium

# Hem Türkçe sesli anlatım hem ekranda animasyonlu metin (voice_and_text)
paper2tutorial run 1706.03762 \
  --lang tr --narration-mode voice_and_text --duration 300 \
  --llm gemini --tts edge
```

> **İpucu:** Önce `paper2tutorial plan-only` komutuyla `work/storyboard.json` dosyasını üretip anlatım metinlerini veya formülleri düzenleyebilir, ardından `paper2tutorial render-storyboard work/storyboard.json` ile videoyu yeniden oluşturabilirsiniz.

---

## Testing

```bash
# Run fast unit & integration tests (excludes slow full Manim render)
pytest -m "not slow"

# Run composition tests only
pytest tests/test_composition.py

# Run all tests including full Manim + FFmpeg end-to-end test
pytest
```

---

## License

MIT License.
