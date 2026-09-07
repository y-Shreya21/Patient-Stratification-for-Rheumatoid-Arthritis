"""Official downloader utility for RAM-H1200 full-hand radiographs from Hugging Face Hub."""
import os
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download


def download_ram_h1200(splits=("val", "test", "train"), target_dir="data/raw/ram_h1200/images"):
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)
    
    patterns = [f"Segmentation/{s}/*.bmp" for s in splits]
    print(f"Initiating download for splits: {splits} with patterns: {patterns}...")
    start_time = time.time()
    
    snapshot_path = snapshot_download(  # nosec B615
        repo_id="TokyoTechMagicYang/RAM-H1200-v1",
        repo_type="dataset",
        revision="main",
        allow_patterns=patterns,
        max_workers=12,
    )
    print(f"Download complete in {time.time() - start_time:.2f}s! Stored at: {snapshot_path}")
    
    # Symlink or organize into local data directory
    snap_p = Path(snapshot_path)
    for s in splits:
        src_split_dir = snap_p / "Segmentation" / s
        dst_split_dir = target_path / s
        dst_split_dir.mkdir(parents=True, exist_ok=True)
        if src_split_dir.exists():
            for bmp in src_split_dir.glob("*.bmp"):
                dst_bmp = dst_split_dir / bmp.name
                if not dst_bmp.exists():
                    try:
                        os.symlink(bmp, dst_bmp)
                    except OSError:
                        # Fallback to hardlink or copy if symlink not supported
                        import shutil
                        shutil.copy2(bmp, dst_bmp)
        print(f"Linked {len(list(dst_split_dir.glob('*.bmp')))} images in {dst_split_dir}")

if __name__ == "__main__":
    splits_to_fetch = sys.argv[1:] if len(sys.argv) > 1 else ["val", "test", "train"]
    download_ram_h1200(splits=splits_to_fetch)
