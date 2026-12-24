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
    assert cards[0][1] == 240 and cards[-1][1] == 64
    xp = any(c[1] == 0 and c[3] == 2 and c[66] == 32 for c in cards)
    if xp:
        assert sum(c[1] == 32 for c in cards) == 2
        assert any(c[1] == 0 and c[3] == 1 and c[7] == 2 and c[72:].decode("cp037") == "C_CODE64" for c in cards)
    code = bytearray()
    for c in cards:
        if c[1] != 16 or c[7] != 2:
            continue
        assert c[1] == 16 and int.from_bytes(c[4:8], "big") == 2
        assert int.from_bytes(c[12:16], "big") == len(code)
        size = int.from_bytes(c[22:24], "big")
        assert 0 < size <= 56
        code.extend(c[24:24+size])
    assert len(code) == int.from_bytes(cards[2][24:28], "big")
    independent = path.with_suffix(".text")
    if independent.exists():
        assert independent.read_bytes()[:len(code)] == code
    return code


def native64(obj, args, expected, rc=0, version=1, null=False, hercules=False):
    """Call the routine using full-width pointers. No Linux ABI at its boundary."""
    code = extract(obj)
    xp = code.startswith(bytes.fromhex("00c300c500c500f1"))
    size = int(obj.with_suffix(".size").read_text())
    area = struct.pack(">IIq40x" + "q"*len(args), size, version, 0, *args).ljust(size, b"\0")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "area.bin").write_bytes(area)
        (path / "member.bin").write_bytes(code)
        # R4's high bits act as a canary. Test the exact XPLINK return displacement.
        call = """larl %r6,member+16
  basr %r7,%r6
  .short 0
  lgr %r15,%r3""" if xp else """larl %r15,member
  basr %r14,%r15"""
        address = "area" if xp else "plist"
        arg = "lghi %r1,0" if null else "larl %r1," + address
        finish = """llilf %r2,196608
  mvc 0(24,%r2),0(%r1)
  j .""" if hercules else """lgr %r3,%r1
  lghi %r2,1
  lghi %r4,24
  svc 4
  lghi %r2,0
  svc 1"""
        (path / "test.s").write_text(f"""
.text
.global _start
_start:
  larl %r13,save
  lghi %r4,-4
  {arg}
  {call}
  larl %r1,area
  stg %r15,0(%r1)
  stg %r4,16(%r1)
  {finish}
.balign 8
member: .incbin "member.bin"
.data
.balign 8
save: .space 144
plist: .quad area
area: .incbin "area.bin"
""")
        base = "0x10000" if hercules else "0x100010000"
        subprocess.run(["s390x-linux-gnu-as","-march=z10","-o","test.o","test.s"],cwd=tmp,check=True)
        subprocess.run(["s390x-linux-gnu-ld","-Ttext="+base,"-o","test","test.o"],cwd=tmp,check=True)
        want = struct.pack(">qqq",rc,expected,-4)
        if hercules:
            subprocess.run(["s390x-linux-gnu-objcopy","-O","binary","test","image"],cwd=tmp,check=True)
            (path / "hercules.cnf").write_text("ARCHMODE z/Arch\nMAINSIZE 16\nNUMCPU 1\n000C 3505 /dev/null\n")
            (path / "hercules.rc").write_text(
                "loadcore image 10000\npsw am=64 ia=10000\nstart\npause 1\nstop\npause 1\n"
                "savecore result 30000 30017\nquit\nquit\n")
            log = subprocess.run(["hercules","-f","hercules.cnf"], cwd=tmp,timeout=18,
                                 stdin=subprocess.DEVNULL,stderr=subprocess.STDOUT,stdout=subprocess.PIPE)
            if not (path/"result").exists() or (path/"result").read_bytes()[:24] != want:
                raise RuntimeError(log.stdout.decode(errors="replace")[-2600:])
        else:
            out = subprocess.check_output(["qemu-s390x","./test"],cwd=tmp,timeout=5)
            assert out == want, (obj, args, out.hex(),want.hex())
        print("Hercules" if hercules else "QEMU >4GiB", obj.stem, args, rc, expected)


def c_driver(obj, driver):
    """Call the standalone LP64 C example with a one-entry descriptor table.
    Accept the single continued C_CODE64 record emitted by clang 22 -O2.
    This checks the machine-level ABI, not general GOFF relocation or LE.
    """
    raw = driver.read_bytes()
    cards = [raw[i:i+80] for i in range(0,len(raw),80)]
    assert any(c[1] == 0 and c[3] == 1 and c[7] == 2 and c[72:].decode("cp037") == "C_CODE64" for c in cards)
    i = next(i for i,c in enumerate(cards) if c[1] == 17 and c[7] == 2)
    length = int.from_bytes(cards[i][22:24],"big")
    code = cards[i][24:]
    while cards[i][1] & 1:
        i += 1
        assert cards[i][1] in (18,19)
        code += cards[i][3:]
    assert length <= len(code) and code.startswith(bytes.fromhex("00c300c500c500f1"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/"driver.bin").write_bytes(code[:length])
        (path/"member.bin").write_bytes(extract(obj))
        (path/"driver.s").write_text("""
.text
.global _start
_start:
  larl %r4,stack
  larl %r5,descriptor
  larl %r6,driver+16
  basr %r7,%r6
  .short 0
  lgr %r2,%r3
  svc 1
.balign 8
driver: .incbin "driver.bin"
.balign 8
member: .incbin "member.bin"
.data
.balign 8
descriptor: .quad 0,member+16
stack: .space 4096
""")
        subprocess.run(["s390x-linux-gnu-as","-o","driver.o","driver.s"],cwd=tmp,check=True)
        subprocess.run(["s390x-linux-gnu-ld","-Ttext=0x100010000","-o","driver","driver.o"],
                       cwd=tmp,check=True)
        subprocess.run(["qemu-s390x","./driver"],cwd=tmp,check=True,timeout=5)
        print("QEMU >4GiB LP64 C caller -> Apsis XPLINK64 passed")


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
    def build64(member, source, entry, xp):
        flags = ["--xplink", "--emit-header"] if xp else []
        report = subprocess.check_output([compiler, "build", source, "--target", "zos-s390x",
                     "--amode", "64", "--entry", entry, "--member", member, *flags,
                     "-o", dest / (member+".obj")], text=True)
        size = re.search(r"(\d+) byte parameter area", report)[1]
        (dest / (member+".size")).write_text(size)

    for xp in (False, True):
        build64("APSXP64" if xp else "APSOS64", examples/"86_cobol_settlement.apsis", "settle_chf", xp)
        build64("XPDIV" if xp else "OSDIV", math, "divide", xp)
    build64("XPBITS", math, "bits", True)
    build64("XPMONTH", examples/"87_monthly_payments.apsis", "main", True)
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
    cli.add_argument("--hercules", action="store_true", help="also run bare-metal AMODE 64 checks")
    cli.add_argument("--c-driver", type=Path, help="clang 22 -O2 LP64 APSDRV64.obj for the XPLINK test")
    args = cli.parse_args()
    root = args.directory
    if args.build_only:
        if root.exists() and any(root.iterdir()):
            cli.error("choose an empty directory to build the fixtures")
        build_suite(args.build_only, root)
        raise SystemExit(0)
    if args.c_driver:
        c_driver(root / "APSXP64.obj", args.c_driver)
    if args.hercules and not (root/"APSXP64.obj").exists():
        cli.error("--hercules requires the full fixtures from --build-only")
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

    if (root / "APSXP64.obj").exists():
        for name in ("APSOS64", "APSXP64"):
            pay = root / (name+".obj")
            native64(pay,[50000,12500,50],37450)
            native64(pay,[0,1,50],-51)
            native64(pay,[0,0,0],0,12,version=2)
            native64(pay,[0,0,0],0,12,null=True)
            if args.hercules:
                native64(pay,[50000,12500,50],37450,hercules=True)
        for name in ("OSDIV", "XPDIV"):
            div = root / (name+".obj")
            native64(div,[-17,3],-5)
            native64(div,[1,0],0,16)
            native64(div,[-(1<<63),-1],0,16)
        native64(root/"XPBITS.obj",[123,5],1021)
        native64(root/"XPMONTH.obj",[],12350)
