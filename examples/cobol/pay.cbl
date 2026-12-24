       >>SOURCE FORMAT FREE
identification division.
program-id. payment.
data division.
working-storage section.
exec sql include sqlca end-exec.
01 account-row.
    05 account-id pic 9(5).
    05 balance-chf pic s9(9)v99 comp-3.
01 lookup-id pic 9(5) value 42.
01 debit-chf pic 9(9)v99 comp-3 value 125.
01 fee-chf pic 9(5)v99 comp-3 value 0.50.
01 closing-chf pic s9(9)v99 comp-3.
01 routine pic x(12) value 'SETTLE-CHF'.
01 response-code pic 9(4).
procedure division.
    exec cics read file('LEDGER') ridfld(lookup-id)
        into(account-row) update resp(response-code) end-exec
    if response-code = 0
        call routine using balance-chf debit-chf fee-chf closing-chf
            on exception move 8 to response-code
        end-call
    end-if
    if response-code = 0
        move closing-chf to balance-chf
        exec cics rewrite file('LEDGER') from(account-row)
            resp(response-code) end-exec
    end-if
    if response-code = 0
        exec sql insert into postings (acct, balance)
            values (:account-id, :balance-chf) end-exec
        if sqlcode <> 0 move 12 to response-code end-if
    end-if
    if response-code = 0
        exec cics syncpoint end-exec
    else
        exec cics syncpoint rollback end-exec
    end-if
    move response-code to return-code
    goback.
end program payment.
