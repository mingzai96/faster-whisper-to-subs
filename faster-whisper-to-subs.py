import argparse
import os
from faster_whisper import WhisperModel
from tqdm import tqdm

def format_timestamp(seconds: float) -> str:
    hours, rem = divmod(seconds, 3600)
    minutes, rem = divmod(rem, 60)
    secs = int(rem)
    millis = int((rem - secs) * 1000)
    return f"{int(hours):02}:{int(minutes):02}:{secs:02},{millis:03}"

def write_srt(segments, info, output_file):
    pbar = tqdm(total=info.duration, unit="s", desc="Transcribing", ncols=80)
    with open(output_file, "w", encoding="utf-8") as f:
        for i, segment in enumerate(segments, start=1):
            start_ts = format_timestamp(segment.start)
            end_ts = format_timestamp(segment.end)
            f.write(f"{i}\n{start_ts} --> {end_ts}\n{segment.text.strip()}\n\n")
            pbar.update(segment.end - pbar.n)
    pbar.close()
    print(f"✅ Saved subtitles to {output_file}")

def write_txt(segments, info, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        for segment in segments:
            f.write(segment.text.strip() + "\n")
    print(f"✅ Saved transcript to {output_file}")

def print_transcript(segments, info):
    print(f"\n--- Transcript ({info.language}, {info.duration:.1f}s) ---\n")
    for segment in segments:
        start_ts = format_timestamp(segment.start)
        end_ts = format_timestamp(segment.end)
        print(f"[{start_ts} --> {end_ts}] {segment.text.strip()}")
    print("\n✅ Done")

def main():
    parser = argparse.ArgumentParser(description="Faster-Whisper CLI with progress bar")
    parser.add_argument("audio_file", help="Path to input audio file")
    parser.add_argument("--model", required=True, help="Model size (e.g. small, medium, large-v2)")
    parser.add_argument("--output_format", choices=["srt"], help="Output format (if not given, prints to console)")
    parser.add_argument("--device", default="auto", help="Device to use (default: auto)")
    parser.add_argument("--compute_type", default="default", help="Compute type (default: auto-select)")
    parser.add_argument("--task", choices=["transcribe", "translate"], default="transcribe", help="Task type (default: transcribe)")
    args = parser.parse_args()

    print(f"Loading model {args.model} on {args.device} (compute_type={args.compute_type})...")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    segments, info = model.transcribe(args.audio_file, task=args.task)

    if args.output_format:
        output_file = os.path.splitext(args.audio_file)[0] + f".{args.output_format}"
        if args.output_format == "srt":
            write_srt(segments, info, output_file)
        # elif args.output_format == "txt":
            # write_txt(segments, info, output_file)
    else:
        print_transcript(segments, info)

if __name__ == "__main__":
    main()
