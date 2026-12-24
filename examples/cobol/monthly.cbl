       >>SOURCE FORMAT FREE
identification division.
program-id. monthly.
data division.
working-storage section.
copy "accounts.cpy".
procedure division.
    perform pay-instalment 3 times
    goback.
pay-instalment.
    call "settle-chf" using opening-chf debit-chf fee-chf closing-chf
    end-call
    move closing-chf to opening-chf.
end program monthly.
