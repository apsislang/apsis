"""Run generated B_TEXT under Linux user-mode QEMU. Does not emulate z/OS."""
from pathlib import Path
import re
import struct
import subprocess
import argparse
import tempfile


def extract(path):
    data = path.read_bytes()
    assert len(data) % 80 == 0
    cards = [data[i:i+80] for i in range(0, len(data), 80)]
    assert all(c[0] == 3 and c[2] == 0 for c in cards)
    assert [c[1] for c in cards[:4]] == [240, 0, 0, 0] and cards[-1][1] == 64
    code = bytearray()
    for c in cards[4:-1]:
        assert c[1] == 16 and int.from_bytes(c[4:8], "big") == 2
        assert int.from_bytes(c[12:16], "big") == len(code)
        size = int.from_bytes(c[22:24], "big")
        assert 0 < size <= 56
        code.extend(c[24:24+size])
    assert len(code) == int.from_bytes(cards[2][24:28], "big")
    independent = path.with_suffix(".text")
    if independent.exists():
        assert independent.read_bytes() == code
    return code


def check(member, args, expected, rc=0, version=1, delta=0, null=False):
    obj = root / (member + ".obj")
    size = 56
    if args is not None:
        cpy = obj.with_suffix(".obj.cpy").read_text()
        size = int(re.search(r"-LEN PIC S9\(9\) COMP-5 VALUE (\d+)", cpy)[1])
        assert cpy.count("-ARG-") == len(args)
    area = struct.pack(">IIq40x" + "q"*len(args or []), size+delta, version, 0,
                       *(args or [])).ljust(size, b"\0")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "area.bin").write_bytes(area)
        (Path(tmp) / "member.bin").write_bytes(extract(obj))
        section = '.section .batch,"awx"' if args is None else ".text"
        (Path(tmp) / "test.s").write_text(f"""
.text
.global _start
_start:
  larl %r13,save
  larl %r1,plist
  larl %r15,member
  lghi %r2,-2
  lghi %r3,-3
  lghi %r4,-4
  lghi %r5,-5
  lghi %r6,-6
  basr %r14,%r15
  larl %r1,area
  stmg %r2,%r6,16(%r1)
  st %r15,0(%r1)
  lgr %r3,%r1
  lghi %r2,1
  lghi %r4,56
  svc 4
  lghi %r2,0
  svc 1
{section}
.balign 8
member: .incbin "member.bin"
.data
.balign 8
save: .space 72
plist: .long {"0x80000000" if null else "area+0x80000000"}
.balign 8
area: .incbin "area.bin"
""")
        subprocess.run(["s390x-linux-gnu-as", "-march=z10", "-o", "test.o", "test.s"],
                       cwd=tmp, check=True)
        # Batch decks use inline writable storage. Callables must run read-only.
        subprocess.run(["s390x-linux-gnu-ld", "-Ttext=0x10000", "-o", "test", "test.o"],
                       cwd=tmp, check=True)
        out = subprocess.check_output(["qemu-s390x", "./test"], cwd=tmp, timeout=5)
        actual = struct.unpack(">II6q", out)
        assert actual == (rc, version, expected, -2, -3, -4, -5, -6), (member, args, actual)
        print(member, args, "RC", rc, "result", expected)


def build_suite(compiler, dest):
    """Build the full instruction suite from source for a separate test host."""
    examples = Path(__file__).resolve().parents[1]
    dest.mkdir(parents=True, exist_ok=True)
    math = dest / "math.apsis"
    math.write_text("""fn divide(a:i64,b:i64) -> i64 { return a / b }
fn bits(a:i64,b:i64) -> i64 { return ((a ^ b) << 3) | ((a & 255) >> 1) }
fn main() -> i64 { return 42 }
""")
    for member, source, entry in [
        ("APSBATCH", examples / "88_zos_reconcile.apsis", None),
        ("APSRECON", examples / "88_zos_reconcile.apsis", "reconcile"),
        ("APSSETTL", examples / "86_cobol_settlement.apsis", "settle_chf"),
        ("APSMONTH", examples / "87_monthly_payments.apsis", "main"),
        ("APSTOOBG", examples / "87_monthly_payments.apsis", None),
        ("APSDIV", math, "divide"),
        ("APSBITS", math, "bits"),
        ("APSRC", math, None),
    ]:
        flags = ["--entry", entry, "--emit-header"] if entry else []
        if source != math:
            flags.append("--require-proof")
        subprocess.run([compiler, "build", source, "--target", "zos-s390x",
                        "--member", member, *flags, "-o", dest / (member+".obj")], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--build-only", metavar="APSIS", help="generate fixtures in an empty directory")
    args = cli.parse_args()
    root = args.directory
    if args.build_only:
        if root.exists() and any(root.iterdir()):
            cli.error("choose an empty directory to build the fixtures")
        build_suite(args.build_only, root)
        raise SystemExit(0)
    check("APSBATCH", None, 0)
    check("APSSETTL", [50000, 12500, 50], 37450)
    check("APSSETTL", [50000, 0, 50], 50000)
    check("APSSETTL", [0, 1, 50], -51)
    check("APSSETTL", [-99999999999, 1, 50], -50)
    check("APSSETTL", [0]*3, 0, 12, delta=-8)
    check("APSSETTL", [0]*3, 0, 12, version=2)
    check("APSSETTL", [0]*3, 0, 12, null=True)
    if (root / "APSRECON.obj").exists():
        for count, total, status in [(3,12350,0), (3,0,4), (4,0,8), (-1,0,12)]:
            check("APSRECON", [50000,12550,count,total], status)

    if (root / "APSDIV.obj").exists():
        check("APSMONTH", [], 12350)
        check("APSTOOBG", None, 0, 16)
        check("APSDIV", [-17, 3], -5)
        check("APSDIV", [-(1 << 63), -1], 0, 16)
        check("APSDIV", [1, 0], 0, 16)
        check("APSBITS", [123, 5], ((123 ^ 5) << 3) | (123 >> 1))
        check("APSRC", None, 0, 42)
