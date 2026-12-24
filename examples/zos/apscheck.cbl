       IDENTIFICATION DIVISION.
       PROGRAM-ID. APSCHECK.
      * Read-only terminal probe for a freshly seeded test region.
       DATA DIVISION.
       WORKING-STORAGE SECTION.
       COPY APSQUOTE REPLACING ==DFHCOMMAREA== BY ==QUOTE-AREA==.
       01  LINK-RESP             PIC S9(9) COMP-5.
       01  LINK-SIZE             PIC S9(4) COMP-5.
       01  MESSAGE-SIZE          PIC S9(4) COMP-5.
       01  REPLY-TEXT            PIC X(64).
       01  STATUS-TEXT           PIC +9(10).
       PROCEDURE DIVISION.
           MOVE LENGTH OF QUOTE-AREA TO LINK-SIZE
           MOVE '00042' TO AQ-ACCOUNT
           MOVE 12500 TO AQ-DEBIT
           MOVE 50 TO AQ-FEE
           MOVE -1 TO AQ-STATUS
           MOVE ZERO TO AQ-CLOSING
           EXEC CICS LINK PROGRAM('APSQUOTE')
               COMMAREA(QUOTE-AREA) LENGTH(LINK-SIZE)
               RESP(LINK-RESP)
           END-EXEC
           EVALUATE TRUE
               WHEN LINK-RESP NOT = DFHRESP(NORMAL)
                   MOVE LINK-RESP TO STATUS-TEXT
                   STRING 'FAIL LINK RESP ' STATUS-TEXT
                       DELIMITED BY SIZE INTO REPLY-TEXT
                   END-STRING
               WHEN AQ-STATUS NOT = 0
                   MOVE AQ-STATUS TO STATUS-TEXT
                   STRING 'FAIL APSQUOTE STATUS ' STATUS-TEXT
                       DELIMITED BY SIZE INTO REPLY-TEXT
                   END-STRING
               WHEN AQ-CLOSING NOT = 37450
                   MOVE 'FAIL EXPECTED 37450 RAPPEN' TO REPLY-TEXT
               WHEN OTHER
                   MOVE 'PASS APSQUOTE 00042 37450 RAPPEN'
                       TO REPLY-TEXT
           END-EVALUATE
           MOVE LENGTH OF REPLY-TEXT TO MESSAGE-SIZE
           EXEC CICS SEND TEXT FROM(REPLY-TEXT)
               LENGTH(MESSAGE-SIZE) ERASE FREEKB
           END-EXEC
           EXEC CICS RETURN END-EXEC.
       END PROGRAM APSCHECK.
