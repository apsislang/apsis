"""Check the RV64 UART stream against greedy float reference predictions."""
import hashlib
from pathlib import Path
import subprocess
import sys


def boot(image, expected):
    proc = subprocess.run(
        ["qemu-system-riscv64", "-machine", "virt", "-m", "128M",
         "-nographic", "-smp", "2", "-bios", str(image)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=120, check=True,
    )
    if hashlib.sha256(proc.stdout).hexdigest() != expected:
        raise SystemExit(f"{image}: unexpected UART bytes {proc.stdout!r}")
    print(f"{image}: matched {len(proc.stdout)} UART bytes")


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "target")
    boot(root / "story.bin", "b93e7b1e7295324b6021c345435d7457fbba82928eccff142dd6fd9ce676b5a3")
    boot(root / "prompt.bin", "0c3b368272ae6043a2f73d9bf456a500fd2c641726b2b280bf2a7a23e0f49260")
