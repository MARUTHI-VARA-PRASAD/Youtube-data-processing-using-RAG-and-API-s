from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from config import settings
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import settings

try:
    from .video_ingest import VideoIngestError, ingest_youtube_video
except ImportError:
    from video_ingest import VideoIngestError, ingest_youtube_video


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract title/description/chapters/transcript from a YouTube URL and append to transcript DB file."
    )
    parser.add_argument("--url", required=True, help="YouTube video URL")
    parser.add_argument(
        "--output",
        default=settings.TRANSCRIPT_DATA_FILE,
        help="Output text DB file path (default: TRANSCRIPT_DATA_FILE from config.py)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Store even if video_id already exists in the DB file.",
    )
    args = parser.parse_args()

    try:
        result = ingest_youtube_video(
            url=args.url,
            output_file=Path(args.output),
            force=args.force,
        )
    except VideoIngestError as exc:
        print(f"ERROR: {exc}")
        return 1
    except Exception as exc:
        print(f"ERROR: Unexpected failure: {exc}")
        return 1

    print(f"status={result.status}")
    print(f"message={result.message}")
    print(f"video_id={result.video_id}")
    print(f"output_file={result.output_file}")
    print(f"used_fallback_transcription={result.used_fallback_transcription}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
