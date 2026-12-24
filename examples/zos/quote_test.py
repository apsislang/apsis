"""Exercise the COBOL adapter's decisions using GnuCOBOL and synthetic responses.
No CICS translator, database, external payment routine or z/OS is involved.
"""
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def mock_source():
    source = Path(__file__).with_name("apsquote.cbl").read_text()
    source = source.replace("       LINKAGE SECTION.", "       01 EIBCALEN PIC 99 VALUE 35.")
    source = source.replace("EXEC SQL INCLUDE SQLCA END-EXEC.",
                            "01 SQLCODE PIC S9(9) COMP-5 VALUE 0.")
    source = re.sub(r"EXEC SQL (BEGIN|END) DECLARE SECTION END-EXEC\.", "", source)
    source = source.replace("EXEC CICS RETURN END-EXEC",
                            "DISPLAY AQ-STATUS ' ' AQ-CLOSING\n               MOVE 0 TO RETURN-CODE GOBACK")
    source = source.replace("DFHRESP(NORMAL)", "0")
    source = source.replace("PROCEDURE DIVISION.", """PROCEDURE DIVISION.
           ACCEPT AQ-ACCOUNT
           ACCEPT AQ-DEBIT
           ACCEPT AQ-FEE""")
    source = re.sub(r"EXEC CICS READ .*?END-EXEC", """MOVE AQ-ACCOUNT TO FILE-ACCOUNT
           ACCEPT FILE-RESPONSE
           ACCEPT FILE-BALANCE""", source, flags=re.S)
    source = re.sub(r"EXEC SQL SELECT .*?END-EXEC", """ACCEPT SQLCODE
           ACCEPT DB-BALANCE""", source, flags=re.S)
    return source.replace("CALL 'APSSETTL' USING BY REFERENCE APSSETTL-AREA",
                          """ACCEPT RETURN-CODE
           MOVE APSSETTL-ARG-1 TO APSSETTL-RESULT
           IF APSSETTL-ARG-2 > 0
               SUBTRACT APSSETTL-ARG-2 APSSETTL-ARG-3
                   FROM APSSETTL-RESULT
           END-IF""")


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path / "APSQUOTE.cpy").write_bytes(Path(__file__).with_name("apsquote.cpy").read_bytes())
    (path / "APSSETTL.cpy").write_bytes(Path(sys.argv[1]).read_bytes())
    (path / "quote.cbl").write_text(mock_source())
    subprocess.run(["cobc", "-fixed", "-x", "-o", "quote", "quote.cbl"], cwd=tmp, check=True)

    def verify(expected, account="00042", debit=12500, fee=50, resp=0,
               balance=50000, sql=0, db=50000, rc=0):
        inputs = [account, debit, fee, resp, balance, sql, db, rc]
        output = subprocess.check_output(["./quote"], cwd=tmp, text=True,
                                         input="".join(f"{i}\n" for i in inputs))
        assert tuple(map(int, output.split())) == expected, (inputs, output)

    verify((0, 37450))
    verify((0, 50000), debit=0)
    verify((4, 0), db=49999)
    verify((8, 0), resp=13)
    verify((12, 0), account="abcde")
    verify((12, 0), db=-99999999999, balance=-99999999999)
    verify((16, 0), sql=100)
    verify((20, 0), rc=16)
    print("8 COBOL adapter decisions passed with simulated host responses")
