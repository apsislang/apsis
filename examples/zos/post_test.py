"""Run APSPOST's COBOL control flow with simulated CICS and local SQL.
GnuCOBOL executes the adapter. SQLite exercises its two SQL statements.
No host data sets, IBM middleware or external connections are used.
"""
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
source = (here / "apspost.cbl").read_text()
statements = {op: re.sub(r":DB-([A-Z]+)", r":\1", op + text)
              for op, text in re.findall(r"EXEC SQL (INSERT|UPDATE)(.*?)END-EXEC", source, re.S)}
db = sqlite3.connect(":memory:")
db.execute("ATTACH ':memory:' AS APSIS")
ddl = (here / "accounts.sql").read_text()
# In SQLite the schema on the index determines the schema of the table.
db.executescript(ddl.replace(" ON APSIS.", " ON "))


def mock_source():
    s = source.replace("       LINKAGE SECTION.", "       01 EIBCALEN PIC 99 VALUE 51.")
    s = s.replace("EXEC SQL INCLUDE SQLCA END-EXEC.", """01 SQLCODE PIC S9(9) COMP-5.
       01 SQLCA-COUNTS.
           05 SQLERRD PIC S9(9) COMP-5 OCCURS 6.""")
    s = re.sub(r"EXEC SQL (BEGIN|END) DECLARE SECTION END-EXEC\.", "", s)
    s = s.replace("PROCEDURE DIVISION.", """PROCEDURE DIVISION.
           ACCEPT AP-REQUEST
           ACCEPT AP-ACCOUNT
           ACCEPT AP-DEBIT
           ACCEPT AP-FEE""")
    s = s.replace("DFHRESP(NORMAL)", "0").replace("DFHRESP(ROLLEDBACK)", "82")
    s = s.replace("CALL 'APSSETTL' USING BY REFERENCE APSSETTL-AREA",
                  """DISPLAY 'CALL ' APSSETTL-ARG-1 ' ' APSSETTL-ARG-2
               ' ' APSSETTL-ARG-3
           ACCEPT APSSETTL-RESULT
           ACCEPT RETURN-CODE""")
    commands = {
        "CICS RETURN": """DISPLAY 'END ' AP-STATUS ' ' AP-CLOSING
           MOVE 0 TO RETURN-CODE GOBACK""",
        "CICS READ": """DISPLAY 'READ ' AP-ACCOUNT
           ACCEPT ROW-ID
           ACCEPT ROW-BALANCE
           ACCEPT RESP-CODE""",
        "SQL INSERT": """DISPLAY 'INSERT ' DB-REQ ' ' DB-ID ' ' DB-DEBIT
               ' ' DB-FEE ' ' DB-CLOSE
           ACCEPT SQLCODE""",
        "SQL UPDATE": """DISPLAY 'UPDATE ' DB-CLOSE ' ' DB-ID ' ' DB-OPEN
           ACCEPT SQLCODE
           ACCEPT SQLERRD(3)""",
        "CICS REWRITE": """DISPLAY 'REWRITE ' ROW-ID ' ' ROW-BALANCE
           ACCEPT RESP-CODE""",
        "CICS SYNCPOINT ROLLBACK": "DISPLAY 'BACKOUT' ACCEPT RESP-CODE",
        "CICS SYNCPOINT": "DISPLAY 'COMMIT' ACCEPT RESP-CODE",
        "CICS ABEND": "DISPLAY 'ABEND' GOBACK",
    }

    def replace(m):
        return next(body for cmd, body in commands.items() if m[1].startswith(cmd))

    return re.sub(r"EXEC (.*?)END-EXEC", replace, s, flags=re.S)


def verify(expect, *, key="0000000000000001", account="00042", debit=12500,
           fee=50, balance=50000, failure="", end="BACKOUT"):
    before = db.execute("SELECT * FROM APSIS.ACCOUNTS").fetchall()
    posts = db.execute("SELECT * FROM APSIS.POSTINGS").fetchall()
    db.execute("BEGIN")
    proc = subprocess.Popen(["./post"], cwd=tmp, text=True, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE)

    def send(*values):
        proc.stdin.write("".join(str(v)+"\n" for v in values))
        proc.stdin.flush()

    send(key, account, debit, fee)
    trace = []
    pending = None
    for line in proc.stdout:
        op, *fields = line.split()
        trace.append(op)
        if op == "READ":
            send(fields[0], balance, 13 if failure == op else 0)
        elif op == "CALL":
            opening, amount, charge = map(int, fields)
            send(opening-amount-charge, 16 if failure == op else 0)
        elif op == "INSERT":
            req, acct, amount, charge, closing = fields
            try:
                db.execute(statements[op], dict(REQ=req, ID=acct, DEBIT=int(amount),
                                               FEE=int(charge), CLOSE=int(closing)))
                send(-904 if failure == op else 0)
            except sqlite3.IntegrityError:
                send(-803)
        elif op == "UPDATE":
            closing, acct, opening = fields
            n = db.execute(statements[op], dict(ID=acct, OPEN=int(opening), CLOSE=int(closing))).rowcount
            send(-904 if failure == op else (0 if n else 100), n)
        elif op == "REWRITE":
            pending = int(fields[1])
            send(13 if failure == op else 0)
        elif op == "COMMIT":
            if failure == op:
                db.rollback()
                send(82)
            else:
                db.commit()
                send(0)
        elif op == "BACKOUT":
            db.rollback()
            send(1 if failure == op else 0)
        elif op == "ABEND":
            assert failure == "BACKOUT"
        elif op == "END":
            status, result = map(int, fields)
            assert (status, result) == expect, (trace, status, result)
        else:
            raise ValueError(line)
    proc.wait(timeout=5)
    assert trace[-1] == ("ABEND" if failure == "BACKOUT" else "END"), trace
    assert (trace[-2] if len(trace)>1 else "") == end, trace
    if db.in_transaction:
        assert trace == ["END"]
        db.rollback()
    after = db.execute("SELECT * FROM APSIS.ACCOUNTS").fetchall()
    new_posts = db.execute("SELECT * FROM APSIS.POSTINGS").fetchall()
    if expect and expect[0] == 0:
        assert pending == expect[1] and after == [(account, pending)]
        assert new_posts == posts + [(key, account, debit, fee, pending)]
    else:
        assert before == after and posts == new_posts, trace
    print(expect, " ".join(trace))


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path/"APSPOST.cpy").write_bytes((here/"apspost.cpy").read_bytes())
    (path/"APSSETTL.cpy").write_bytes(Path(sys.argv[1]).read_bytes())
    (path/"post.cbl").write_text(mock_source())
    subprocess.run(["cobc", "-fixed", "-x", "-o", "post", "post.cbl"],cwd=tmp,check=True)
    verify((12,0), debit=0, end="")
    verify((12,0), account="abcde", end="")
    verify((12,0), key="0"*16, end="")
    verify((28,0), debit=50000)
    verify((4,0), balance=50001)
    for reason, status in [("READ",8), ("CALL",20), ("INSERT",16), ("UPDATE",16), ("REWRITE",8)]:
        verify((status,0), failure=reason)
    verify((32,0), failure="COMMIT", end="COMMIT")
    verify(None, debit=50000, failure="BACKOUT")
    verify((0,37450), end="COMMIT")
    verify((24,0), balance=37450)
    verify((0,0), balance=37450, debit=37400, key="0000000000000002", end="COMMIT")
