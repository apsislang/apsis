"""Cross-check freshly compiled objects with the standalone apsis-zlab CLI."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import host_kit
import smoke


def check(compiler, zlab, work):
    def run(*args, rc=0, expected=""):
        proc = subprocess.run([zlab, *map(str, args)], text=True, capture_output=True)
        if proc.returncode != rc or expected not in proc.stdout + proc.stderr:
            raise RuntimeError(f"{args} returned {proc.returncode}\n{proc.stdout}{proc.stderr}")

    smoke.build_suite(compiler, work)
    for name in ("APSSETTL", "APSOS64", "APSXP64"):
        obj = work / (name + ".obj")
        member = obj.with_suffix(".zlm")
        run("bind", obj, member, expected=name)
        run("run", member, 50000, 12500, 50, expected="RC=0000 RESULT=37450")
        run("run", obj, 0, 1, 50, expected="RESULT=-51 ")
        run("payment", obj, 12500, expected="VSAM=37450 DB2=37450 POSTINGS=1")
        run("payment", obj, 12500, "syncpoint", rc=32,
            expected="VSAM=50000 DB2=50000 POSTINGS=0")
    for name in ("APSDIV", "OSDIV", "XPDIV"):
        obj = work / (name + ".obj")
        run("run", obj, -17, 3, expected="RESULT=-5 ")
        run("run", obj, 1, 0, rc=16, expected="RC=0016 RESULT=-")
    for name in ("APSBITS", "XPBITS"):
        run("run", work / (name + ".obj"), 123, 5, expected="RESULT=1021 ")
    for name in ("APSMONTH", "XPMONTH"):
        run("run", work / (name + ".obj"), expected="RESULT=12350 ")
    run("run", work / "APSRC.obj", rc=42)
    run("run", work / "APSTOOBG.obj", rc=16)
    run("run", work / "APSRECON.obj", 50000, 12550, 3, 0, expected="RESULT=4 ")

    kit = host_kit.build(compiler)
    for name in ("APSBATCH", "APSSETTL", "APSOS64"):
        job = work / (name + ".jcl")
        job.write_bytes(kit["bind/" + job.name])
        run("job", job, work / (name + ".obj"), expected="BIND IEWL RC=0000")
    deck = work / "APSTEST.jcl"
    deck.write_bytes(kit[deck.name])
    run("job", deck, expected="RUN APSBATCH RC=0000")
    deck.write_bytes(kit[deck.name].replace(b"if sig <> ", b"if sig <> 1", 1))
    run("job", deck, rc=1, expected="checksum mismatch")
    run("job", host_kit.HERE.parent / "cobol/accounts.jcl", work / "APSSETTL.obj",
        expected="AUDIT CHECKBAL RC=0000")
    print("ZLab passed GOFF execution, linkage, payment rollback and JCL checks")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--apsis", required=True, type=Path)
    cli.add_argument("--zlab", required=True, type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args.apsis.resolve(strict=True), args.zlab.resolve(strict=True), Path(tmp))
