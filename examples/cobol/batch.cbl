       >>SOURCE FORMAT FREE
identification division.
program-id. batch-settle.
environment division.
input-output section.
file-control.
    select payments assign to "payments.dat" organization is sequential.
    select balances assign to "balances.dat" organization is sequential.
data division.
file section.
fd payments.
01 payment-row.
    05 account-no pic 9(5).
    05 opening-chf pic s9(9)v99 comp-3.
    05 debit-chf pic 9(9)v99 comp-3.
    05 fee-chf pic 9(5)v99 comp-3.
fd balances.
01 balance-row.
    05 output-no pic 9(5).
    05 closing-chf pic s9(9)v99 comp-3.
working-storage section.
01 finished pic 9 value 0.
01 processed pic 9(6) value 0.
procedure division.
    open input payments output balances
    perform until finished = 1
        read payments
            at end move 1 to finished
            not at end perform settle-one
        end-read
    end-perform
    close payments balances
    goback.
settle-one.
    move account-no to output-no
    call "settle-chf" using opening-chf debit-chf fee-chf closing-chf
    end-call
    write balance-row
    add 1 to processed.
end program batch-settle.
