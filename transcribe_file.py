#!/usr/bin/env python3
"""
Transcribe an audio/video file locally with faster-whisper.

Usage:
  python transcribe_file.py "/path/to/file.m4a" --model medium --timestamps --language zh

Model sizes: tiny, base, small, medium, large-v3
"""

import argparse
from pathlib import Path
from rich.console import Console
from rich.table import Table
from faster_whisper import WhisperModel

console = Console()

def main():
    parser = argparse.ArgumentParser(description="Local speech-to-text with faster-whisper.")
    parser.add_argument("input", help="Path to audio/video file (wav/mp3/m4a/mp4/mov/...).")
    parser.add_argument("--model", default="small", help="Whisper model: tiny, base, small, medium, large-v3.")
    parser.add_argument("--language", default=None, help="Optional language hint, e.g., 'en', 'zh'.")
    parser.add_argument("--diarize", action="store_true", help="Fake speaker labels (alternating per segment).")
    parser.add_argument("--timestamps", action="store_true", help="Show start/end times for each segment.")
    args = parser.parse_args()

    audio_path = Path(args.input).expanduser().resolve()
    if not audio_path.exists():
        console.print(f"[red]File not found:[/red] {audio_path}")
        raise SystemExit(1)

    console.rule(f"Transcribing: [bold]{audio_path.name}[/bold]")

    # device="auto" will use Apple Silicon acceleration if available
    model = WhisperModel(args.model, device="auto", compute_type="auto")

    segments, info = model.transcribe(
        str(audio_path),
        language=args.language,
        vad_filter=True,       # trims silences
        beam_size=5,
        best_of=5
    )

    # Robust printing across faster-whisper versions
    lang = getattr(info, "language", None) or "unknown"
    p_lang = getattr(info, "language_probability", None)
    dur = getattr(info, "duration", None)
    msg = f"[bold]Detected language:[/bold] {lang}"
    if isinstance(p_lang, (int, float)):
        msg += f"  [bold]P(lang):[/bold] {p_lang:.2f}"
    if isinstance(dur, (int, float)):
        msg += f"  [bold]Duration:[/bold] {dur:.1f}s"
    console.print(msg)

    # Build a nice table for terminal output
    table = Table(show_header=True, header_style="bold")
    cols = ["#"]
    if args.timestamps:
        cols += ["Start", "End"]
    if args.diarize:
        cols += ["Spk?"]
    cols += ["Text"]
    for c in cols:
        table.add_column(c)

    text_lines = []
    for i, seg in enumerate(segments, start=1):
        row = [str(i)]
        if args.timestamps:
            row += [f"{seg.start:.2f}s", f"{seg.end:.2f}s"]
        if args.diarize:
            row += [f"S{i%2+1}"]
        line = seg.text.strip()
        row += [line]
        table.add_row(*row)
        text_lines.append(line)

    console.print(table)

    # Save plain-text transcript next to the input file
    out_txt = audio_path.with_suffix(".transcript.txt")
    out_txt.write_text("\n".join(text_lines) + "\n", encoding="utf-8")
    console.print(f"\n[green]Saved transcript:[/green] {out_txt}")

if __name__ == "__main__":
    main()
