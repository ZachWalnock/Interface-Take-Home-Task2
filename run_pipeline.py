from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run compliance analysis pipeline.")
    parser.add_argument(
        "--sop-docx",
        default=None,
        help="Path to SOP .docx file (default: data/SoP/original.docx)",
    )
    parser.add_argument(
        "--regulations-dir",
        default=None,
        help="Directory containing regulatory PDFs (default: data/Regulations)",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Output directory for generated JSON artifacts (default: artifacts)",
    )
    args = parser.parse_args()

    from regulation_task.config import AppConfig
    from regulation_task.pipeline import CompliancePipeline, resolve_paths

    config = AppConfig.from_env()
    paths = resolve_paths(args.sop_docx, args.regulations_dir, args.artifacts_dir)
    pipeline = CompliancePipeline(config=config, paths=paths)
    pipeline.run()


if __name__ == "__main__":
    main()
