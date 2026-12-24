       >>SOURCE FORMAT FREE
identification division.
program-id. settle-chf.
data division.
linkage section.
01 balance-chf pic s9(9)v99 comp-3.
01 debit-chf   pic 9(9)v99 comp-3.
01 fee-chf     pic 9(5)v99 comp-3.
01 closing-chf pic s9(9)v99 comp-3.
procedure division using balance-chf debit-chf fee-chf closing-chf.
    move balance-chf to closing-chf
    if debit-chf > zero
        subtract debit-chf from closing-chf
        subtract fee-chf from closing-chf
    end-if
    goback.
end program settle-chf.
