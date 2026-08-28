"""
Live audio capture → Whisper transcription → Claude summarization.

Usage:
    python live_audio.py --title "Team Standup"
    python live_audio.py --list-devices
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from rich.columns import Columns
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from cli import load_env, safe_slug
from summarize import update_live_summary_claude

SAMPLE_RATE = 16_000
# Whisper often hallucinates these on silence/noise.
_SILENCE_HALLUCINATIONS = frozenset(
    {
        "you",
        "you you",
        "thank you",
        "thanks for watching",
        "subscribe",
        "bye",
        "okay",
        "um",
        "hmm",
    }
)
_console = Console()


def _rms(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def _normalize_audio(audio: np.ndarray, *, target_rms: float = 0.08) -> np.ndarray:
    """Boost quiet mic input so Whisper gets usable levels."""
    level = _rms(audio)
    if level < 1e-6:
        return audio
    gain = min(target_rms / level, 25.0)
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


def _is_hallucination(text: str) -> bool:
    cleaned = " ".join(text.lower().strip().strip(".,!?").split())
    if not cleaned:
        return True
    if cleaned in _SILENCE_HALLUCINATIONS:
        return True
    # Repeated one-word loops on noise
    words = cleaned.split()
    if len(words) <= 4 and len(set(words)) == 1:
        return True
    return False


def _device_default_sample_rate(device: int | None) -> int:
    import sounddevice as sd

    idx = device if device is not None else sd.default.device[0]
    rate = sd.query_devices(idx)["default_samplerate"]
    return int(rate)


def _print_devices() -> None:
    import sounddevice as sd

    devices = sd.query_devices()
    default_in, default_out = sd.default.device
    _console.print("[bold]Input devices[/bold] (use index with --device):")
    found_input = False
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            found_input = True
            mark = ">" if i == default_in else " "
            _console.print(
                f"{mark} [cyan]{i}[/cyan] {dev['name']} "
                f"({dev['max_input_channels']} in, {dev['max_output_channels']} out, "
                f"{int(dev['default_samplerate'])} Hz)"
            )
    if not found_input:
        _console.print("[yellow]No input devices found.[/yellow]")

    _console.print("\n[bold]Output-only[/bold] (cannot capture — not valid for --device):")
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] == 0 and dev["max_output_channels"] > 0:
            bh = " [dim](BlackHole — reboot if you just installed)[/dim]" if "blackhole" in dev["name"].lower() else ""
            _console.print(f"  {i} {dev['name']}{bh}")


def _resolve_input_device(device: str | int | None) -> int | None:
    """Resolve --device to a Core Audio input index."""
    import sounddevice as sd

    if device is None:
        return None

    if isinstance(device, int):
        return device

    try:
        idx = int(device)
        dev = sd.query_devices(idx)
        if dev["max_input_channels"] < 1:
            raise SystemExit(
                f"Device {idx} ({dev['name']}) has no inputs. Run --list-devices."
            )
        return idx
    except ValueError:
        query = str(device).lower()

    devices = sd.query_devices()
    input_matches: list[int] = []
    any_matches: list[int] = []
    for i, dev in enumerate(devices):
        if query in dev["name"].lower():
            any_matches.append(i)
            if dev["max_input_channels"] > 0:
                input_matches.append(i)

    if len(input_matches) == 1:
        return input_matches[0]
    if len(input_matches) > 1:
        names = ", ".join(f"{i}={devices[i]['name']!r}" for i in input_matches)
        raise SystemExit(f"Multiple input devices match {device!r}: {names}")

    if any_matches:
        names = ", ".join(f"{i}={devices[i]['name']!r}" for i in any_matches)
        raise SystemExit(
            f"Found {device!r} but none have inputs: {names}\n"
            "Output-only devices cannot be used for capture."
        )

    if "blackhole" in query:
        hal = Path("/Library/Audio/Plug-Ins/HAL/BlackHole2ch.driver")
        if hal.exists():
            raise SystemExit(
                "BlackHole is installed but not available as an input device.\n\n"
                "Fix:\n"
                "  1. Reboot your Mac (required after `brew install blackhole-2ch`)\n"
                "     Optional first: restart Core Audio in Terminal:\n"
                "       sudo launchctl kickstart -kp system/com.apple.audio.coreaudiod\n"
                "  2. Run `python src/live_audio.py --list-devices`\n"
                "     You should see: BlackHole 2ch (2 in, 2 out)\n"
                "  3. Audio MIDI Setup → Multi-Output Device → BlackHole + Speakers\n"
                "  4. Zoom → Speaker → Multi-Output Device\n"
                "  5. Re-run with `--device BlackHole --sample-rate 48000`\n\n"
                "Until reboot, use `--device 4` (Microsoft Teams Audio) for Zoom/Teams."
            )

    raise SystemExit(
        f"No input device matching {device!r}. Run:\n"
        "  python src/live_audio.py --list-devices"
    )


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio
    n_dst = int(len(audio) * dst_rate / src_rate)
    return np.interp(
        np.linspace(0, len(audio) - 1, n_dst),
        np.arange(len(audio)),
        audio,
    ).astype(np.float32)


class LiveSession:
    def __init__(
        self,
        *,
        title: str,
        device: str | int | None,
        capture_rate: int,
        chunk_secs: float,
        overlap_secs: float,
        summary_interval: float,
        summary_min_words: int,
        language: str,
        summary_model: str,
        prior_context: str = "",
        min_rms: float = 0.004,
    ) -> None:
        self.title = title
        self.device = device
        self.capture_rate = capture_rate
        self.chunk_secs = chunk_secs
        self.overlap_secs = overlap_secs
        self.summary_interval = summary_interval
        self.summary_min_words = summary_min_words
        self.language = language
        self.summary_model = summary_model
        self.min_rms = min_rms
        self._prior_context: str = prior_context.strip()
        self._skip_final_summary = False

        self._lock = threading.Lock()
        self._transcript_parts: list[str] = []
        self._summary: str = ""
        self._words_since_summary: int = 0
        self._last_summary_time: float = 0.0
        self._status: str = "Starting…"
        self._stop_event = threading.Event()
        self._audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=60)
        self._input_rms: float = 0.0

    # ------------------------------------------------------------------ public

    def start(self, whisper_model) -> None:
        self._whisper_model = whisper_model
        self._t_trans = threading.Thread(
            target=self._transcription_worker, daemon=True
        )
        self._t_summ = threading.Thread(
            target=self._summarization_worker, daemon=True
        )
        self._t_trans.start()
        self._t_summ.start()

    def stop(self, *, skip_final_summary: bool = False) -> None:
        self._skip_final_summary = skip_final_summary
        self._stop_event.set()
        self._t_trans.join(timeout=5)
        self._t_summ.join(timeout=3)

    def audio_callback(
        self, indata: np.ndarray, frames: int, time_info, status
    ) -> None:
        mono = indata[:, 0] if indata.ndim > 1 else indata
        level = _rms(mono)
        with self._lock:
            self._input_rms = level
        resampled = _resample(mono.copy(), self.capture_rate, SAMPLE_RATE)
        try:
            self._audio_q.put_nowait(resampled)
        except queue.Full:
            pass  # drop silently — queue consumer is behind

    def get_transcript(self) -> str:
        """Full transcript for saving: prior context + live."""
        with self._lock:
            live = " ".join(self._transcript_parts)
        if self._prior_context and live:
            return self._prior_context + "\n\n" + live
        return self._prior_context or live

    def get_live_transcript(self) -> str:
        """Only the portion captured this session (for display)."""
        with self._lock:
            return " ".join(self._transcript_parts)

    def get_summary(self) -> str:
        with self._lock:
            return self._summary

    def get_status(self) -> str:
        with self._lock:
            return self._status

    def get_input_rms(self) -> float:
        with self._lock:
            return self._input_rms

    # ----------------------------------------------------------------- workers

    def _transcription_worker(self, whisper_model=None) -> None:
        model = whisper_model or self._whisper_model
        chunk_samples = int(self.chunk_secs * SAMPLE_RATE)
        overlap_samples = int(self.overlap_secs * SAMPLE_RATE)
        keep_samples = int(60 * SAMPLE_RATE)  # keep last 60 s in buffer

        buffer: np.ndarray = np.empty(0, dtype=np.float32)

        with self._lock:
            self._status = "Listening…"

        while not self._stop_event.is_set():
            # Drain queue into buffer
            try:
                chunk = self._audio_q.get(timeout=0.5)
                buffer = np.concatenate([buffer, chunk])
            except queue.Empty:
                continue

            if len(buffer) < chunk_samples:
                continue

            audio_chunk = buffer[:chunk_samples]
            level = _rms(audio_chunk)

            if level < self.min_rms:
                with self._lock:
                    self._status = f"Listening… (quiet — speak up or check mic, level {level:.4f})"
                buffer = buffer[chunk_samples - overlap_samples:]
                continue

            audio_chunk = _normalize_audio(audio_chunk)

            with self._lock:
                self._status = "Transcribing…"

            try:
                kwargs: dict = {
                    "fp16": False,
                    "condition_on_previous_text": False,
                    "no_speech_threshold": 0.65,
                    "compression_ratio_threshold": 2.2,
                    "logprob_threshold": -1.0,
                }
                if self.language:
                    kwargs["language"] = self.language
                result = model.transcribe(audio_chunk, **kwargs)
                text = (result.get("text", "") or "").strip()
            except Exception as exc:
                with self._lock:
                    self._status = f"Whisper error: {exc}"
                text = ""

            if text and not _is_hallucination(text):
                with self._lock:
                    self._transcript_parts.append(text)
                    word_count = len(text.split())
                    self._words_since_summary += word_count
                    total = sum(len(p.split()) for p in self._transcript_parts)
                    self._status = f"Listening… ({total} words, level {level:.3f})"
            else:
                with self._lock:
                    self._status = f"Listening… (no speech detected, level {level:.3f})"

            # Advance buffer with overlap
            buffer = buffer[chunk_samples - overlap_samples:]
            # Trim to last 60 s to bound memory
            if len(buffer) > keep_samples:
                buffer = buffer[-keep_samples:]

    def _summarization_worker(self) -> None:
        self._last_summary_time = time.monotonic()

        while not self._stop_event.is_set():
            time.sleep(5)
            if self._should_summarize():
                self._run_summarization()

        # Final summarization on clean exit (skip if user hit Ctrl+C)
        if not self._skip_final_summary:
            with self._lock:
                has_transcript = bool(self._transcript_parts)
            if has_transcript:
                self._run_summarization()

    def _should_summarize(self) -> bool:
        with self._lock:
            elapsed = time.monotonic() - self._last_summary_time
            words = self._words_since_summary
            has_content = bool(self._transcript_parts)
        return has_content and (
            elapsed >= self.summary_interval or words >= self.summary_min_words
        )

    def _run_summarization(self) -> None:
        with self._lock:
            live = " ".join(self._transcript_parts)
            prev_summary = self._summary
        # Include prior context so Claude has the full picture
        if self._prior_context and live:
            transcript = self._prior_context + "\n\n" + live
        else:
            transcript = self._prior_context or live
        with self._lock:
            self._status = "Summarizing…"
            self._words_since_summary = 0
            self._last_summary_time = time.monotonic()

        try:
            new_summary = update_live_summary_claude(
                previous_summary=prev_summary,
                new_transcript=transcript,
                meeting_title=self.title,
                model=self.summary_model,
            )
        except Exception as exc:
            with self._lock:
                self._status = f"Summary error: {exc}"
            return

        with self._lock:
            self._summary = new_summary
            self._status = f"Listening… (last summary: {datetime.now().strftime('%H:%M:%S')})"


# ------------------------------------------------------------------ rendering


def _render(session: LiveSession) -> Layout:
    layout = Layout()
    layout.split_row(
        Layout(name="transcript", ratio=1),
        Layout(name="summary", ratio=1),
    )

    live = session.get_live_transcript()
    summary = session.get_summary()
    status = session.get_status()
    rms = session.get_input_rms()
    level_pct = min(100, int(rms * 500))
    level_bar = "█" * (level_pct // 5) + "░" * (20 - level_pct // 5)
    mic_hint = "OK" if rms >= session.min_rms else "TOO QUIET — check mic / Zoom speaker"

    # Build transcript panel content
    body = Text(overflow="fold")
    if session._prior_context:
        word_count = len(session._prior_context.split())
        body.append(f"[{word_count} words of prior context]\n", style="dim italic")
        body.append("─" * 40 + "\n", style="dim")
    if live:
        # Show last ~2000 chars of live portion
        display_live = ("…" + live[-2000:]) if len(live) > 2000 else live
        body.append(display_live)
    elif not session._prior_context:
        body.append("(waiting for audio…)", style="dim")

    layout["transcript"].update(
        Panel(
            body,
            title=f"[bold cyan]Transcript[/bold cyan]  [{status}]",
            subtitle=f"Input [{level_bar}] {mic_hint}",
            border_style="cyan",
        )
    )
    layout["summary"].update(
        Panel(
            Text(summary or "(first summary pending…)", overflow="fold"),
            title="[bold green]Summary[/bold green]",
            border_style="green",
        )
    )
    return layout


# ------------------------------------------------------------------ main


def main() -> None:
    load_env()

    parser = argparse.ArgumentParser(
        description="Live audio → Whisper → Claude notes (BlackHole or any input device)"
    )
    parser.add_argument("--title", default="Meeting", help="Meeting title")
    parser.add_argument(
        "--device",
        default=None,
        help="Input device name or index (default: system default). "
        "Use --list-devices to see options.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Print available audio input devices and exit.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Capture sample rate in Hz (default: device's native rate, often 48000).",
    )
    parser.add_argument(
        "--chunk-secs",
        type=float,
        default=8.0,
        help="Audio window fed to Whisper in seconds (default: 8)",
    )
    parser.add_argument(
        "--overlap-secs",
        type=float,
        default=1.5,
        help="Overlap between consecutive windows in seconds (default: 1.5)",
    )
    parser.add_argument(
        "--summary-interval",
        type=float,
        default=90.0,
        help="Seconds between summarization calls (default: 90)",
    )
    parser.add_argument(
        "--summary-min-words",
        type=int,
        default=80,
        help="Trigger summarization after this many new words even if interval hasn't elapsed (default: 80)",
    )
    parser.add_argument(
        "--whisper-model",
        default="small",
        help="Local Whisper model name: tiny/base/small/medium/large (default: small)",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language hint for Whisper (default: en). Use '' to auto-detect.",
    )
    parser.add_argument(
        "--summary-model",
        default="claude-sonnet-4-6",
        help="Claude model for summarization (default: claude-sonnet-4-6)",
    )
    parser.add_argument(
        "--outdir",
        default="outputs",
        help="Output directory relative to repo root (default: outputs)",
    )
    parser.add_argument(
        "--context",
        type=str,
        default=None,
        metavar="FILE",
        help="Path to a prior transcript file to include as background context "
        "for summarization (e.g. the .txt from an earlier session).",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=0.004,
        help="Skip chunks quieter than this RMS (default: 0.004). Lower if mic is very quiet.",
    )
    args = parser.parse_args()

    import sounddevice as sd

    if args.list_devices:
        _print_devices()
        sys.exit(0)

    device = _resolve_input_device(args.device)
    capture_rate = args.sample_rate or _device_default_sample_rate(device)

    repo_root = Path(__file__).resolve().parent.parent
    outdir = (repo_root / args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    slug = safe_slug(args.title)
    transcript_path = outdir / f"{stamp}_{slug}.live_transcript.txt"
    summary_path = outdir / f"{stamp}_{slug}.live_summary.md"

    # Load prior context if provided
    prior_context = ""
    if args.context:
        ctx_path = Path(args.context).expanduser().resolve()
        if not ctx_path.exists():
            raise SystemExit(f"Context file not found: {ctx_path}")
        prior_context = ctx_path.read_text(encoding="utf-8").strip()
        _console.print(f"[bold]Context:[/bold] {ctx_path} ({len(prior_context.split())} words)")

    _console.print(f"[bold]Title:[/bold] {args.title}")
    _console.print(f"[bold]Device:[/bold] {device if device is not None else 'system default'}", end="")
    if device is not None:
        dev_info = sd.query_devices(device)
        _console.print(f" — {dev_info['name']}")
    else:
        _console.print()
    _console.print(f"[bold]Whisper:[/bold] {args.whisper_model}  |  [bold]Model:[/bold] {args.summary_model}")
    _console.print(f"[bold]Sample rate:[/bold] {capture_rate} Hz")
    _console.print(f"[bold]Transcript:[/bold] {transcript_path}")
    _console.print(f"[bold]Summary:[/bold] {summary_path}")
    _console.print("\nLoading Whisper model…")

    import whisper

    whisper_model = whisper.load_model(args.whisper_model)
    _console.print("[green]Whisper ready.[/green] Press Ctrl+C to stop.")
    _console.print(
        "[dim]Watch the input meter in the UI — bar should move when you speak. "
        "If it says TOO QUIET, fix mic routing first.[/dim]\n"
    )

    session = LiveSession(
        title=args.title,
        device=device,
        capture_rate=capture_rate,
        chunk_secs=args.chunk_secs,
        overlap_secs=args.overlap_secs,
        summary_interval=args.summary_interval,
        summary_min_words=args.summary_min_words,
        language=(args.language or "").strip(),
        summary_model=args.summary_model,
        prior_context=prior_context,
        min_rms=args.min_rms,
    )
    session.start(whisper_model)

    stream = sd.InputStream(
        samplerate=capture_rate,
        channels=1,
        dtype="float32",
        device=device,
        callback=session.audio_callback,
    )

    try:
        with stream:
            with Live(
                _render(session),
                console=_console,
                refresh_per_second=4,
                screen=True,
            ) as live:
                while True:
                    live.update(_render(session))
                    time.sleep(0.25)
    except KeyboardInterrupt:
        interrupted = True
    else:
        interrupted = False

    _console.print("\n[bold]Stopping…[/bold]")
    session.stop(skip_final_summary=interrupted)

    transcript = session.get_transcript()
    summary = session.get_summary()

    transcript_path.write_text(transcript, encoding="utf-8")
    _console.print(f"[green]✓ Transcript saved:[/green] {transcript_path}")

    if summary:
        summary_path.write_text(summary, encoding="utf-8")
        _console.print(f"[green]✓ Summary saved:[/green] {summary_path}")
    else:
        _console.print("[yellow]No summary generated (not enough transcript).[/yellow]")

    _console.print("[bold green]Done.[/bold green]")


if __name__ == "__main__":
    main()
