"""Build the offline z/OS validation kit. No remote access or submission."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
BATCH = HERE.parent / "88_zos_reconcile.apsis"
PAYMENT = HERE.parent / "86_cobol_settlement.apsis"


def batch_job(deck):
    if not deck or len(deck) % 80 or not deck.startswith(b"\x03\xf0\x00"):
        raise ValueError("expected FB 80 GOFF input")
    lines = []
    signature = 0
    for byte in deck:
        signature = (signature * 257 + byte) % 1000000007
    for pos in range(0, len(deck), 80):
        record = deck[pos:pos+80].hex().upper()
        lines.extend([record[:64], record[64:128], record[128:]])
    source = (HERE / "batch.jcl.in").read_text(encoding="ascii")
    source = source.replace("@COUNT@", str(len(deck)//80)).replace("@CHECK@", str(signature))
    return source.replace("@CARDS@", "\n".join(lines)).encode("ascii")


def build(compiler):
    files = {
        "README.md": (HERE / "HOST.md").read_bytes(),
        "LICENSE": (HERE.parents[1] / "LICENSE").read_bytes(),
    }
    with tempfile.TemporaryDirectory() as work:
        for member, mode, header in [
            ("APSBATCH", [], None),
            ("APSSETTL", [], "cpy"),
            ("APSOS64", ["--amode", "64"], "dsect"),
            ("APSXP64", ["--amode", "64", "--xplink"], "h"),
        ]:
            obj = Path(work) / (member+".obj")
            entry = ["--entry", "settle_chf", "--emit-header"] if header else []
            subprocess.run([compiler, "build", PAYMENT if header else BATCH,
                            "--target", "zos-s390x", "--member", member, *mode, *entry,
                            "--require-proof", "--zos-hlq", "USER.APSIS", "-o", obj],
                           cwd=work, check=True)
            data = obj.read_bytes()
            files["binary/"+obj.name] = data
            files["bind/"+member+".jcl"] = Path(str(obj)+".jcl").read_bytes()
            if header:
                files["source/"+member+"."+header] = Path(str(obj)+"."+header).read_bytes()
            else:
                files["APSTEST.jcl"] = batch_job(data)
    for name in ["apsdrv64.c", "apscheck.cbl", "apsquote.cbl", "apsquote.cpy",
                 "apsseed.cbl", "driver.cbl", "accounts.sql", "seed.jcl"]:
        files["source/"+("APSDRIVE.cbl" if name == "driver.cbl" else name)] = (HERE/name).read_bytes()
    for path in [PAYMENT, BATCH]:
        files["input/"+path.name] = path.read_bytes()
    for name, data in files.items():
        if name.startswith("binary/"):
            if len(data) % 80:
                raise ValueError(name+": partial record")
        elif name.endswith((".jcl", ".cpy", ".cbl", ".h", ".dsect", ".c", ".sql")):
            limit = 71 if name.endswith(".jcl") else 72
            for number, line in enumerate(data.decode("ascii").splitlines(), 1):
                if len(line) > limit or "\t" in line:
                    raise ValueError(f"{name}:{number} exceeds the source record format")
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())).encode("ascii")
    return files


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--apsis", required=True, type=Path, help="path to the Apsis CLI")
    cli.add_argument("--out", required=True, type=Path, help="directory for the two outputs")
    args = cli.parse_args()
    files = build(args.apsis.resolve(strict=True))
    args.out.mkdir(exist_ok=True, parents=True)
    # Fixed timestamps and no compression make the same inputs byte-reproducible.
    with zipfile.ZipFile(args.out / "apsis-zos-lab.zip", "w") as archive:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    (args.out / "APSTEST.jcl").write_bytes(files["APSTEST.jcl"])


if __name__ == "__main__":
    main()
