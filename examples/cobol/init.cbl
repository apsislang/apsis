       >>SOURCE FORMAT FREE
identification division.
program-id. init.
environment division.
input-output section.
file-control.
    select accounts assign to LEDGER organization is indexed
        access mode is random record key is account-id
        file status is file-rc.
data division.
file section.
fd accounts.
01 account-row.
    05 account-id pic 9(5).
    05 balance-chf pic s9(9)v99 comp-3.
working-storage section.
01 file-rc pic 99.
procedure division.
    open output accounts
    move 42 to account-id
    move 500 to balance-chf
    write account-row
    move file-rc to return-code
    close accounts
    goback.
end program init.
