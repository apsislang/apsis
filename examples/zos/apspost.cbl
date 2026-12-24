       IDENTIFICATION DIVISION.
       PROGRAM-ID. APSPOST.
      * Test region only. Owns the entire CICS unit of work.
      * Invoke by local LINK with a new request ID per payment.
       DATA DIVISION.
       WORKING-STORAGE SECTION.
       COPY APSSETTL.
       01  RESP-CODE             PIC S9(9) COMP-5.
       01  ROW-LENGTH            PIC S9(4) COMP-5.
       01  ACCOUNT-ROW.
           05  ROW-ID            PIC X(5).
           05  ROW-BALANCE       PIC S9(11) COMP-3.
       EXEC SQL INCLUDE SQLCA END-EXEC.
       EXEC SQL BEGIN DECLARE SECTION END-EXEC.
       01  DB-ID                 PIC X(5).
       01  DB-REQ                PIC X(16).
       01  DB-DEBIT              PIC S9(11) COMP-3.
       01  DB-FEE                PIC S9(7) COMP-3.
       01  DB-OPEN               PIC S9(11) COMP-3.
       01  DB-CLOSE              PIC S9(11) COMP-3.
       EXEC SQL END DECLARE SECTION END-EXEC.
       LINKAGE SECTION.
       COPY APSPOST.
       PROCEDURE DIVISION.
           IF EIBCALEN NOT = LENGTH OF DFHCOMMAREA
               EXEC CICS RETURN END-EXEC
           END-IF
           MOVE 12 TO AP-STATUS
           MOVE 0 TO AP-CLOSING
           IF AP-REQUEST IS NUMERIC AND AP-ACCOUNT IS NUMERIC
               AND AP-DEBIT IS NUMERIC AND AP-FEE IS NUMERIC
               IF AP-DEBIT > 0 AND AP-REQUEST NOT = ALL '0'
                   PERFORM APPLY-PAYMENT
                   PERFORM FINISH-WORK
               END-IF
           END-IF
           EXEC CICS RETURN END-EXEC.
       APPLY-PAYMENT.
           MOVE LENGTH OF ACCOUNT-ROW TO ROW-LENGTH
           EXEC CICS READ FILE('APSACCT') UPDATE
               RIDFLD(AP-ACCOUNT) INTO(ACCOUNT-ROW)
               LENGTH(ROW-LENGTH) RESP(RESP-CODE)
           END-EXEC
           IF RESP-CODE NOT = DFHRESP(NORMAL)
               MOVE 8 TO AP-STATUS
               EXIT PARAGRAPH
           END-IF
           IF ROW-LENGTH NOT = LENGTH OF ACCOUNT-ROW OR
               ROW-ID NOT = AP-ACCOUNT OR ROW-BALANCE NOT NUMERIC
               EXIT PARAGRAPH
           END-IF
           IF ROW-BALANCE < AP-DEBIT + AP-FEE
               MOVE 28 TO AP-STATUS
               EXIT PARAGRAPH
           END-IF
           MOVE ROW-BALANCE TO APSSETTL-ARG-1 DB-OPEN
           MOVE AP-DEBIT TO APSSETTL-ARG-2 DB-DEBIT
           MOVE AP-FEE TO APSSETTL-ARG-3 DB-FEE
           CALL 'APSSETTL' USING BY REFERENCE APSSETTL-AREA
           IF RETURN-CODE NOT = 0 OR
               APSSETTL-RESULT NOT = DB-OPEN - DB-DEBIT - DB-FEE
               MOVE 20 TO AP-STATUS
               EXIT PARAGRAPH
           END-IF
           MOVE APSSETTL-RESULT TO DB-CLOSE
           MOVE AP-ACCOUNT TO DB-ID
           MOVE AP-REQUEST TO DB-REQ
      * A unique request ID guards against replay across tasks.
           EXEC SQL INSERT INTO APSIS.POSTINGS
               (REQ_ID, ACCT_ID, DEBIT_RP, FEE_RP, CLOSING_RP)
               VALUES (:DB-REQ, :DB-ID, :DB-DEBIT, :DB-FEE,
                       :DB-CLOSE)
           END-EXEC
           IF SQLCODE NOT = 0
               IF SQLCODE = -803
                   MOVE 24 TO AP-STATUS
               ELSE
                   MOVE 16 TO AP-STATUS
               END-IF
               EXIT PARAGRAPH
           END-IF
      * A stale or missing mirror must not overwrite newer data.
           EXEC SQL UPDATE APSIS.ACCOUNTS
               SET BALANCE_RP = :DB-CLOSE
               WHERE ACCT_ID = :DB-ID AND BALANCE_RP = :DB-OPEN
           END-EXEC
           IF SQLCODE = 100
               MOVE 4 TO AP-STATUS
               EXIT PARAGRAPH
           END-IF
           IF SQLCODE NOT = 0 OR SQLERRD(3) NOT = 1
               MOVE 16 TO AP-STATUS
               EXIT PARAGRAPH
           END-IF
           MOVE DB-CLOSE TO ROW-BALANCE
           EXEC CICS REWRITE FILE('APSACCT') FROM(ACCOUNT-ROW)
               LENGTH(ROW-LENGTH) RESP(RESP-CODE)
           END-EXEC
           IF RESP-CODE NOT = DFHRESP(NORMAL)
               MOVE 8 TO AP-STATUS
               EXIT PARAGRAPH
           END-IF
           MOVE ZERO TO AP-STATUS.
       FINISH-WORK.
           IF AP-STATUS = 0
               EXEC CICS SYNCPOINT RESP(RESP-CODE) END-EXEC
               IF RESP-CODE = DFHRESP(NORMAL)
                   MOVE DB-CLOSE TO AP-CLOSING
               ELSE
                   IF RESP-CODE = DFHRESP(ROLLEDBACK)
                       MOVE 32 TO AP-STATUS
                   ELSE
                       EXEC CICS ABEND ABCODE('APCM') NODUMP
                       END-EXEC
                   END-IF
               END-IF
           ELSE
               EXEC CICS SYNCPOINT ROLLBACK
                   RESP(RESP-CODE)
               END-EXEC
               IF RESP-CODE NOT = DFHRESP(NORMAL)
                   EXEC CICS ABEND ABCODE('APRB') NODUMP END-EXEC
               END-IF
           END-IF.
       END PROGRAM APSPOST.
