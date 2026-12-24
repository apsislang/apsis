id division.
program-id. rec-copy.
environment division.
input-output section.
file-control.
select f-in assign to "read.dat" organization sequential.
select f-out assign to "write.dat" organization sequential.
data division.
file section.
fd f-in.
copy "payment.cpy".
fd f-out.
copy "payment.cpy" replacing ==payment-record== by ==receipt==
    account-id by acct currency-id by curr amount-chf by amt fee-chf by charges.
working-storage section.
01 is-done pic 9.
procedure division.
open input f-in output f-out
perform until is-done = 1
read f-in at end move 1 to is-done not at end
move account-id to acct
move currency-id to curr
move amount-chf to amt
move fee-chf to charges
write receipt
end-read
end-perform
close f-in f-out
goback.
