       >>SOURCE FORMAT FREE
identification division.
program-id. probe.
data division.
working-storage section.
01 bal pic s9(9)v99 comp-3.
01 debit-amt pic 9(9)v99 comp-3.
01 fee pic 9(5)v99 comp-3.
01 closing pic s9(9)v99 comp-3.
procedure division.
    move 500 to bal
    move 125 to debit-amt
    move 0.50 to fee
    perform run-case
    move 0 to debit-amt
    perform run-case
    move 0 to bal
    move 0.01 to debit-amt
    perform run-case
    move -999999999.99 to bal
    perform run-case
    goback.
run-case.
    call "settle-chf" using bal debit-amt fee closing
    display closing.
