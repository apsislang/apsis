"""Check the lab distribution locally. No JES, LE or CICS is emulated here."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile


def check_rexx(source, lines, deck, tmp):
    # Supply local records and capture the bytes in place of MVS EXECIO.
    source = source.replace('address MVS "EXECIO * DISKR CARDS (STEM IN. FINIS"', """
in.0 = 0
do while lines('cards')
  j = in.0 + 1
  in.j = linein('cards')
  in.0 = j
end
rc = 0""").replace('address MVS "EXECIO" n "DISKW OBJ (STEM CARD. FINIS"', """
do i = 1 to n
  call charout 'out', card.i
end
call charout 'out'
rc = 0""")
    assert "EXECIO" not in source
    (tmp / "decode.rexx").write_text(source)
    for problem in ("none", "missing", "corrupt", "short", "not hex"):
        rows = lines.copy()
        if problem == "missing":
            rows.pop()
        elif problem == "corrupt":
            rows[0] = "F" + rows[0][1:]
        elif problem == "short":
            rows[0] = rows[0][1:]
        elif problem == "not hex":
            rows[0] = "Z" + rows[0][1:]
        (tmp / "cards").write_text("".join(row.ljust(80)+"\n" for row in rows))
        run = subprocess.run(["regina", "./decode.rexx"], cwd=tmp, timeout=10)
        out = tmp/"out"
        if problem == "none":
            assert run.returncode == 0 and out.read_bytes() == deck
            out.unlink()
        else:
            assert run.returncode == 12 and not out.exists(), problem
    print("REXX conversion and four rejected inputs passed with local I/O")


def check_terminal(files, tmp):
    # Compile the actual client, substituting only the CICS commands.
    src = files["source/apscheck.cbl"].decode("ascii")
    src = re.sub(r"EXEC CICS LINK .*?END-EXEC", """DISPLAY LINK-SIZE ' ' AQ-ACCOUNT ' ' AQ-DEBIT
               ' ' AQ-FEE
           ACCEPT LINK-RESP
           IF LINK-RESP = 0
               ACCEPT AQ-STATUS
               ACCEPT AQ-CLOSING
           END-IF""", src, flags=re.S)
    src = re.sub(r"EXEC CICS SEND .*?END-EXEC", "DISPLAY REPLY-TEXT", src, flags=re.S)
    src = src.replace("EXEC CICS RETURN END-EXEC", "GOBACK").replace("DFHRESP(NORMAL)", "0")
    (tmp/"check.cbl").write_text(src)
    (tmp/"APSQUOTE.cpy").write_bytes(files["source/apsquote.cpy"])
    subprocess.run(["cobc", "-fixed", "-x", "-o", "check", "check.cbl"], cwd=tmp, check=True)
    for link, status, result, want in [
        (0, 0, 37450, "PASS APSQUOTE 00042 37450 RAPPEN"),
        (0, 0, 0, "FAIL EXPECTED 37450 RAPPEN"),
        (27, 0, 37450, "FAIL LINK RESP +0000000027"),
        (0, 4, 37450, "FAIL APSQUOTE STATUS +0000000004"),
        (0, 16, 0, "FAIL APSQUOTE STATUS +0000000016"),
    ]:
        out = subprocess.check_output(["./check"], input=f"{link}\n{status}\n{result}\n",
                                      cwd=tmp, text=True, timeout=5)
        request, message = out.splitlines()
        assert list(map(int,request.split())) == [35,42,12500,50], request
        assert message.strip() == want, out
    print("Five GnuCOBOL terminal cases passed with simulated LINK responses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--native-tools", action="store_true", help="also use Regina and GnuCOBOL")
    args = parser.parse_args()
    with zipfile.ZipFile(args.directory/"apsis-zos-lab.zip") as archive:
        assert archive.testzip() is None
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = files.pop("SHA256SUMS").decode().splitlines()
    assert manifest == [hashlib.sha256(data).hexdigest()+"  "+name for name,data in sorted(files.items())]
    assert files["APSTEST.jcl"] == (args.directory/"APSTEST.jcl").read_bytes()
    job = files["APSTEST.jcl"].decode("ascii")
    assert re.findall(r"^//(\w+) EXEC ",job,re.M) == ["MAKE","DECODE","BIND","RUN"]
    assert job.count("COND=(0,NE)") == 3
    assert all(name.startswith("&&") for name in re.findall(r"DSN=([^,]+)",job))
    assert all(len(line) <= 71 for line in job.splitlines())
    lines = job.split("//CARDS DD *\n")[1].split("\n/*")[0].splitlines()
    assert all(len(row) == (32 if i%3==2 else 64) for i,row in enumerate(lines))
    deck = files["binary/APSBATCH.obj"]
    assert bytes.fromhex("".join(lines)) == deck
    assert f"n = {len(deck)//80}\n" in job
    assert deck[:3] == b"\x03\xf0\x00" and deck[-80:-77] == b"\x03\x40\x00"
    print("Kit manifest and embedded GOFF deck verified")
    if args.native_tools:
        rexx = job.split("//SYSUT1 DD *\n")[1].split("\n/*")[0]
        with tempfile.TemporaryDirectory() as work:
            check_rexx(rexx, lines, deck, Path(work))
            check_terminal(files, Path(work))


if __name__ == "__main__":
    main()
