# local-speak

Push-to-talk dictation that runs entirely on your Mac. **Hold Option+Command,
speak, let go**, and the text is pasted wherever your cursor is. Nothing leaves
your laptop.

It also quietly builds a personal dataset as you use it. You can then measure
how accurate the model is *on your voice*, compare models, and later fine-tune
one to your accent if it's worth it.

- Default model: NVIDIA **Parakeet TDT 0.6B v3** via
  [parakeet-mlx](https://pypi.org/project/parakeet-mlx/). Small (~1.5 GB of memory),
  fast on Apple Silicon, handles English and Spanish.
- Requires an Apple Silicon Mac (M1 or newer) on macOS 14 Sonoma or later.

## 1. One-time setup

Install [Homebrew](https://brew.sh) if you don't have it, then:

```bash
brew install uv ffmpeg
```

```bash
git clone https://github.com/zenyi1/local-speak.git
cd local-speak
git checkout claude/zen-newton-hr2pxo
uv sync
```

`uv sync` creates a private Python environment in `.venv` and installs
everything. It doesn't touch the rest of your system.

## 2. Permissions (once)

macOS has to allow your **terminal app** (Terminal, iTerm, Warp…) three things:

| Permission | Why |
|---|---|
| **Microphone** | to hear you |
| **Input Monitoring** | to notice when you hold Option+Command |
| **Accessibility** | to paste the text into the app you're using |

Run the check. macOS shows its permission prompts the first time:

```bash
uv run local-speak check
```

Then open **System Settings > Privacy & Security**, switch your terminal app on
under each of the three sections, **quit the terminal completely (Cmd+Q)**,
reopen it and run `check` again until everything shows ✓.

## 3. Dictate

```bash
uv run local-speak
```

Leave that terminal window open (minimized is fine). Then in any app:

1. **Hold Option+Command.** You hear a *tink*: start talking.
2. **Let go.** You hear a *pop*, and a moment later the text is pasted.

Details:
- The very first start downloads the model (~1.2 GB), once.
- Taps shorter than 0.4 s are ignored. So is Option+Command used as part of
  another shortcut (e.g. Option+Command+Esc).
- Your clipboard is put back the way it was after pasting.
- To save memory while you're not dictating, the model unloads after 5 idle
  minutes. The next use then takes a second or two longer. Change it with
  `--idle-unload 900`, or `--idle-unload 0` to keep it loaded.
- Stop with Ctrl+C in the terminal.

## 4. Build your test set (as you go)

Every dictation is saved to `~/local-speak-data` (outside this repo, never
uploaded anywhere). Use `--no-save` to turn that off. Every so often, review
the clips:

```bash
uv run local-speak review
```

It plays each clip and shows what the model wrote:
- **Enter** if it's exactly right
- **e** to fix it (the text is pre-filled, so you only fix the wrong words)
- **l** to mark a clip as Spanish
- **x** to throw away junk (noise, half-sentences)

Be strict: the corrected text must be *exactly* what you said, or every
measurement after this is off. About 1 in 5 reviewed clips automatically goes
to the **test set**, and the rest to the **training set**.

Check progress with `uv run local-speak stats`. Aim for **15–30 minutes of
reviewed test audio** (roughly 1.5–2.5 hours of reviewed clips in total)
before trusting the numbers. A few days of normal use gets you there.

## 5. Measure

```bash
uv run local-speak eval parakeet
```

This prints the **word error rate (WER)**, the share of words it gets wrong
(lower is better), split by English and Spanish. It also shows speed and
memory, and writes every mistake to `reports/` so you can see *what kind* of
errors it makes.

To compare against Whisper, install the optional extra first (it pulls in
PyTorch, a large download):

```bash
uv sync --extra whisper
```

```bash
uv run local-speak eval parakeet whisper-turbo whisper-large
```

How to read the result:
- **Low WER, and the mistakes you care about are rare**: you're done. Keep
  using it as is.
- **Mistakes are mostly names and jargon**: try Whisper with
  `--prompt "Zenyi, FastAPI, ..."` and compare again.
- **Ordinary words misheard throughout**: that's your accent, and it's what
  fine-tuning on your training clips fixes. That's the next stage of this
  project.

## Day-to-day tips

- **Start it automatically:** for now, open a terminal tab and run
  `uv run local-speak`. A login item or menu-bar app can come later.
- **Different microphone:** it uses the macOS default input (System Settings >
  Sound > Input).
- **Not QWERTY?** The paste is sent as the physical "V" key position, so on
  layouts like Dvorak you may need to adjust `KEYCODE_V` in
  `local_speak/paste.py`.

## Commands

| Command | What it does |
|---|---|
| `uv run local-speak` | dictation (same as `local-speak dictate`) |
| `uv run local-speak check` | test the microphone and permissions |
| `uv run local-speak review` | correct saved clips |
| `uv run local-speak stats` | how much reviewed data you have |
| `uv run local-speak eval <models…>` | compare models on your test set |

Run any of them with `-h` for options.

## Development

The hotkey logic, scoring and dataset code run on any OS:

```bash
uv run pytest
```
