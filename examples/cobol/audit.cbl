       >>SOURCE FORMAT FREE
identification division.
program-id. checkbal.
data division.
working-storage section.
exec sql include sqlca end-exec.
01 account-row.
    05 account-id pic 9(5).
    05 balance-chf pic s9(9)v99 comp-3.
01 lookup-id pic 9(5) value 42.
01 observed pic s9(9)v99 comp-3.
01 response-code pic 9(4).
procedure division.
    move 16 to return-code
    exec cics read file('LEDGER') ridfld(lookup-id)
        into(account-row) resp(response-code) end-exec
    exec sql select balance into :observed from postings
        where acct = :lookup-id end-exec
    if response-code = 0
        if sqlcode = 0
            if observed = balance-chf
                if observed = 374.50 move 0 to return-code end-if
            end-if
        end-if
    end-if
    goback.
end program checkbal.
