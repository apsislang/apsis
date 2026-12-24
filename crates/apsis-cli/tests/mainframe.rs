use std::{fs, path::PathBuf, process::Command};

struct Fixture(PathBuf);
impl Fixture {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("apsis-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn put(&self, name: &str, data: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), data).unwrap();
    }
    fn get(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }
    fn cmd(&self, argv: &[&str], ok: bool) -> String {
        let r = Command::new(env!("CARGO_BIN_EXE_apsis"))
            .args(argv)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert_eq!(r.status.success(), ok, "{argv:?} {r:?}");
        String::from_utf8(if ok { r.stdout } else { r.stderr }).unwrap()
    }
    fn batch(&self) {
        self.put(
            "settle.cbl",
            include_str!("../../../examples/cobol/settle.cbl"),
        );
        self.put(
            "batch.cbl",
            include_str!("../../../examples/cobol/batch.cbl"),
        );
        self.cmd(
            &[
                "lift",
                "batch.cbl",
                "--link",
                "settle.cbl:closing-chf",
                "--result",
                "processed",
                "--data-encoding",
                "1148",
                "-o",
                "batch.apsis",
            ],
            true,
        );
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn ebcdic_source_records_and_unrepresentable_text() {
    let ws = Fixture::new("source-ccsid");
    let lines = [
        "000100 ID DIVISION.",
        "000200 PROGRAM-ID. RECORDS.",
        "000300 PROCEDURE DIVISION.",
        "000400 MOVE 42 TO RETURN-CODE.",
        "000500 GOBACK.",
    ];
    let input = lines.iter().map(|l| format!("{l:80}")).collect::<String>();
    ws.put("utf8.txt", &input);
    for code in ["037", "IBM-500", "cp1047", "1140", "1148"] {
        ws.cmd(
            &[
                "transcode",
                "utf8.txt",
                "--from",
                "utf8",
                "--to",
                code,
                "-o",
                "main.cbl",
            ],
            true,
        );
        ws.cmd(
            &[
                "lift",
                "main.cbl",
                "--encoding",
                code,
                "--lrecl",
                "80",
                "--verify",
                "-o",
                "main.apsis",
            ],
            true,
        );
        assert!(ws.cmd(&["run", "main.apsis"], true).contains("Int(42)"));
    }
    ws.put("utf8.txt", "Zürich €");
    ws.put("keep", "existing");
    ws.cmd(
        &[
            "transcode",
            "utf8.txt",
            "--from",
            "utf8",
            "--to",
            "037",
            "-o",
            "keep",
        ],
        false,
    );
    assert_eq!(ws.get("keep"), b"existing");
    ws.cmd(
        &["lift", "main.cbl", "--encoding", "1148", "--lrecl", "81"],
        false,
    );
}

#[test]
fn static_calls_copy_and_paragraphs() {
    let ws = Fixture::new("monthly");
    ws.put(
        "monthly.cbl",
        include_str!("../../../examples/cobol/monthly.cbl"),
    );
    ws.put(
        "accounts.cpy",
        include_str!("../../../examples/cobol/accounts.cpy"),
    );
    ws.put(
        "settle.cbl",
        include_str!("../../../examples/cobol/settle.cbl"),
    );
    let cmd = [
        "lift",
        "monthly.cbl",
        "--link",
        "settle.cbl:closing-chf",
        "--result",
        "closing-chf",
        "--verify",
        "-o",
        "monthly.apsis",
    ];
    ws.cmd(&cmd, true);
    assert!(
        include_bytes!("../../../examples/87_monthly_payments.apsis")
            .starts_with(&ws.get("monthly.apsis"))
    );
    assert!(ws
        .cmd(&["run", "monthly.apsis", "--target", "all"], true)
        .contains("12350"));
    assert!(ws
        .cmd(&["lift", "monthly.cbl"], false)
        .contains("unresolved CALL"));
    let data = include_str!("../../../examples/cobol/accounts.cpy").replace("9(5)", "9(4)");
    ws.put("accounts.cpy", data);
    assert!(ws.cmd(&cmd, false).contains("incompatible PIC"));
    ws.put("accounts.cpy", "COPY inner.");
    ws.put("inner.cpy", "COPY ACCOUNTS.");
    assert!(ws.cmd(&cmd, false).contains("recursive"));
    ws.put("accounts.cpy", "COPY \"../other.cpy\".");
    assert!(ws.cmd(&cmd, false).contains("invalid COPY"));
}

#[test]
fn nested_perform_and_varying() {
    let ws = Fixture::new("varying");
    ws.put(
        "sum.cob",
        "id division. program-id. summation. data division. working-storage section.
01 counter-x pic 9. 01 total-x pic 9(3).
procedure division.
perform varying counter-x from 1 by 1 until counter-x > 4
  perform 2 times add counter-x to total-x end-perform
end-perform
perform 0 times move 0 to total-x end-perform
goback.",
    );
    ws.cmd(
        &[
            "lift",
            "sum.cob",
            "--result",
            "total-x",
            "--verify",
            "-o",
            "sum.apsis",
        ],
        true,
    );
    assert!(ws.cmd(&["run", "sum.apsis"], true).contains("Int(20)"));
}

#[test]
fn ebcdic_and_comp3_batch_processing() {
    let ws = Fixture::new("ccsid-file");
    ws.batch();
    let mut row = vec![0xf0, 0xf0, 0xf0, 0xf0, 0xf1];
    // Balance 500.00, debit 125.00, fee 0.50.
    row.extend([
        0, 0, 0, 0x50, 0, 0x0c, 0, 0, 0, 0x12, 0x50, 0x0f, 0, 0, 5, 0x0f,
    ]);
    let mut second = row.clone();
    second[4] = 0xf2;
    second[8] = 0;
    let input = [row.clone(), second].concat();
    ws.put("payments.dat", &input);
    assert!(ws.cmd(&["run", "batch.apsis"], true).contains("Int(2)"));
    let mut expected = row[..5].to_vec();
    expected.extend([0, 0, 0, 0x37, 0x45, 0x0c]);
    expected.extend([0xf0, 0xf0, 0xf0, 0xf0, 0xf2, 0, 0, 0, 0x12, 0x55, 0x0d]);
    assert_eq!(ws.get("balances.dat"), expected);
    // Non-preferred packed signs A and B have the same values as C and D.
    let mut alternate = input.clone();
    alternate[10] = 0x0a;
    alternate[31] = 0x0b;
    ws.put("payments.dat", alternate);
    assert!(ws.cmd(&["run", "batch.apsis"], true).contains("Int(2)"));
    assert_eq!(ws.get("balances.dat"), expected);
    for (i, b) in [(0, 0x30), (10, 0x09), (12, 0xff)] {
        let mut bad = row.clone();
        bad[i] = b;
        ws.put("payments.dat", bad);
        assert!(ws.cmd(&["run", "batch.apsis"], true).contains("Int(-2)"));
        assert_eq!(ws.get("balances.dat"), expected);
    }
    ws.put("payments.dat", &row[..20]);
    assert!(ws.cmd(&["run", "batch.apsis"], true).contains("Int(-1)"));
    ws.put("payments.dat", []);
    assert!(ws.cmd(&["run", "batch.apsis"], true).contains("Int(0)"));
    assert!(ws.get("balances.dat").is_empty());
    assert!(ws
        .cmd(
            &[
                "lift",
                "batch.cbl",
                "--link",
                "settle.cbl:closing-chf",
                "--verify"
            ],
            false
        )
        .contains("file I/O"));
}

#[test]
fn rom_and_uart_are_board_only() {
    let ws = Fixture::new("board-rom");
    ws.put(
        "model.apsis",
        include_str!("../../../firmware/tinystories/story.apsis"),
    );
    ws.put("data.bin", [1, 2, 3, 4, 5]);
    ws.cmd(
        &[
            "build",
            "model.apsis",
            "--board",
            "qemu-virt",
            "--rom",
            "data.bin",
            "-o",
            "out.bin",
        ],
        true,
    );
    assert_eq!(&ws.get("out.bin")[1 << 20..], &[1, 2, 3, 4, 5]);
    ws.cmd(&["build", "model.apsis", "--board", "qemu-virt"], false);
    ws.cmd(
        &[
            "build",
            "model.apsis",
            "--target",
            "linux-riscv64",
            "--rom",
            "data.bin",
        ],
        false,
    );
    ws.put(
        "bad.apsis",
        "fn main() -> i64 { uart_write_byte(1)\n return 0 }",
    );
    assert!(ws.cmd(&["check", "bad.apsis"], false).contains("!IO"));
    ws.put("bad.apsis", "fn main() -> i64 { return rom_byte(3.5) }");
    ws.cmd(&["check", "bad.apsis"], false);
}

#[test]
fn copy_replacing_preserves_text_and_packed_bytes() {
    let ws = Fixture::new("copytext");
    ws.put(
        "copytext.cbl",
        include_str!("../../../examples/cobol/copytext.cbl"),
    );
    fs::create_dir(ws.0.join("lib")).unwrap();
    ws.put(
        "lib/payment.cpy",
        include_str!("../../../examples/cobol/payment.cpy"),
    );
    ws.cmd(
        &[
            "lift",
            "copytext.cbl",
            "-I",
            "lib",
            "--data-encoding",
            "1148",
            "-o",
            "copy.apsis",
        ],
        true,
    );
    ws.put("label", "Zürich      CHF");
    ws.cmd(
        &[
            "transcode",
            "label",
            "--from",
            "utf8",
            "--to",
            "1148",
            "-o",
            "label.dat",
        ],
        true,
    );
    let mut row = ws.get("label.dat");
    row.extend([0, 0, 0, 0x12, 0x50, 0x0d, 0, 0, 5, 0x0f]);
    ws.put("read.dat", &row);
    ws.cmd(&["run", "copy.apsis"], true);
    assert_eq!(ws.get("write.dat"), row);
}

#[test]
fn signed_ebcdic_display_normalizes_sign_zones() {
    let ws = Fixture::new("zoned");
    ws.put(
        "zoned.cbl",
        "id division. program-id. zoned.
environment division. input-output section. file-control.
select f-in assign to 'in.dat'.
select f-out assign to 'out.dat'.
data division. file section.
fd f-in. 01 row-in pic s9(2)v9.
fd f-out. 01 row-out pic s9(2)v9.
working-storage section. 01 finished pic 9.
procedure division.
open input f-in output f-out
perform until finished = 1
read f-in at end move 1 to finished not at end
move row-in to row-out write row-out end-read
end-perform
close f-in f-out goback.",
    );
    ws.cmd(
        &[
            "lift",
            "zoned.cbl",
            "--data-encoding",
            "500",
            "-o",
            "zoned.apsis",
        ],
        true,
    );
    for (input, expected) in [
        (0xa1, 0xc1),
        (0xb2, 0xd2),
        (0xc3, 0xc3),
        (0xd4, 0xd4),
        (0xe5, 0xc5),
        (0xf6, 0xc6),
    ] {
        ws.put("in.dat", [0xf1, 0xf2, input]);
        assert!(ws.cmd(&["run", "zoned.apsis"], true).contains("Int(0)"));
        assert_eq!(ws.get("out.dat"), [0xf1, 0xf2, expected]);
    }
    for bad in [0x90, 0xfa] {
        ws.put("in.dat", [0xf1, 0xf2, bad]);
        assert!(ws.cmd(&["run", "zoned.apsis"], true).contains("Int(-2)"));
    }
}

impl Fixture {
    fn job_sources(&self) {
        self.put(
            "job.jcl",
            include_str!("../../../examples/cobol/accounts.jcl"),
        );
        self.put("init.cbl", include_str!("../../../examples/cobol/init.cbl"));
        self.put("pay.cbl", include_str!("../../../examples/cobol/pay.cbl"));
        self.put(
            "audit.cbl",
            include_str!("../../../examples/cobol/audit.cbl"),
        );
        self.put(
            "settle.cbl",
            include_str!("../../../examples/cobol/settle.cbl"),
        );
    }
}

const JOB: &[&str] = &[
    "job",
    "job.jcl",
    "--program",
    "INIT=init.cbl",
    "--program",
    "PAYMENT=pay.cbl",
    "--program",
    "CHECKBAL=audit.cbl",
    "--catalog",
    "data.cat",
    "--load",
    "settle.cbl:closing-chf",
];

#[test]
fn jcl_payment_and_audit_share_an_ebcdic_catalog() {
    let ws = Fixture::new("jcl-payment");
    ws.job_sources();
    let mut args = JOB.to_vec();
    args.extend(["--data-encoding", "1148"]);
    let result = ws.cmd(&args, true);
    assert_eq!(result.lines().filter(|s| s.ends_with("RC=0000")).count(), 3);
    let saved = ws.get("data.cat");
    let text = String::from_utf8(saved.clone()).unwrap();
    assert!(text.contains("KS:DEMO.ACCOUNTS\t5\t42=f0f0f0f4f200000037450c"));
    assert!(text.contains("SQL:POSTINGS"));
    ws.put(
        "job.jcl",
        "//DEMO JOB\n//POST EXEC PGM=PAYMENT\n//LEDGER DD DSN=DEMO.ACCOUNTS,DISP=OLD",
    );
    assert!(ws.cmd(&args, false).contains("RC=0012")); // duplicate posting rolls back CICS
    assert_eq!(ws.get("data.cat"), saved);
    ws.put(
        "job.jcl",
        "//DEMO JOB\n//CHECK EXEC PGM=CHECKBAL\n//LEDGER DD DSN=DEMO.ACCOUNTS,DISP=SHR",
    );
    assert!(ws.cmd(&args, true).contains("CHECK PGM=CHECKBAL RC=0000"));
}

#[test]
fn dynamic_call_is_resolved_after_lifting_and_validates_the_signature() {
    let ws = Fixture::new("late-call");
    ws.job_sources();
    ws.put(
        "client.cbl",
        "id division. program-id. client. data division. working-storage section.
01 target-name pic x(12) value 'UNKNOWN'.
01 a pic s9(9)v99 comp-3 value 500.
01 b pic 9(9)v99 comp-3 value 125.
01 c pic 9(5)v99 comp-3 value 0.50.
01 d pic s9(9)v99 comp-3.
procedure division.
move 'SETTLE-CHF' to target-name
call target-name using a b c d on exception move 8 to return-code end-call
if d = 374.50 move 0 to return-code end-if
goback.",
    );
    ws.cmd(&["lift", "client.cbl", "-o", "client.apsis"], true);
    assert!(ws
        .cmd(&["run", "client.apsis"], false)
        .contains("requires apsis job"));
    assert!(ws.cmd(&["job", "client.apsis"], false).contains("RC=0008"));
    let cmd = ["job", "client.apsis", "--load", "settle.cbl:closing-chf"];
    ws.cmd(&cmd, true);
    ws.put(
        "settle.cbl",
        include_str!("../../../examples/cobol/settle.cbl").replace("9(5)", "9(4)"),
    );
    assert!(ws.cmd(&cmd, false).contains("incompatible USING"));
}

#[test]
fn indexed_random_access_checks_mode_duplicates_and_missing_keys() {
    let ws = Fixture::new("ksds");
    let source = include_str!("../../../examples/cobol/init.cbl").replace(
        "move file-rc to return-code",
        "
write account-row
if file-rc <> 22 move 1 to return-code end-if
close accounts
open i-o accounts
move 2.75 to balance-chf
rewrite account-row
move 0 to balance-chf
read accounts key is account-id
if balance-chf <> 2.75 move 2 to return-code end-if
delete accounts record
read accounts
if file-rc <> 23 move 3 to return-code end-if
close accounts
open input accounts
write account-row
if file-rc <> 48 move 4 to return-code end-if",
    );
    ws.put("index.cbl", source);
    ws.cmd(&["job", "index.cbl"], true);
    ws.cmd(&["lift", "index.cbl", "--verify"], false);
}

#[test]
fn sqlcode_and_syncpoints_preserve_decimal_host_values() {
    let ws = Fixture::new("sql");
    ws.put(
        "sql.cbl",
        "id division. program-id. queries. data division.
working-storage section.
exec sql include sqlca end-exec.
01 k pic 9 value 1.
01 amount pic s9(4)v99 value -1.23.
01 small-amt pic 9v99 value 2.99.
procedure division.
exec sql insert into ledger (account_id, balance) values (:k, :amount) end-exec
exec sql commit work end-exec
exec sql update ledger set balance = :small-amt where account_id = :k end-exec
exec sql select balance into :amount from ledger where account_id = :k end-exec
if amount <> 2.99 move 1 to return-code end-if
exec sql rollback end-exec
exec sql select balance into :small-amt from ledger where account_id = :k end-exec
if sqlcode <> -304 move 2 to return-code end-if
if small-amt <> 2.99 move 3 to return-code end-if
exec sql select balance into :amount from ledger where account_id = :k end-exec
if amount <> -1.23 move 4 to return-code end-if
exec sql delete from ledger where account_id = :k end-exec
exec sql select balance into :amount from ledger where account_id = :k end-exec
if sqlcode <> 100 move 5 to return-code end-if
exec sql rollback work end-exec
if sqlcode <> 0 move 6 to return-code end-if
goback.",
    );
    ws.cmd(&["job", "sql.cbl"], true);
}

#[test]
fn cics_record_control_enforces_read_update_and_key_identity() {
    let ws = Fixture::new("file-control");
    ws.job_sources();
    ws.cmd(&["job", "init.cbl", "--catalog", "local.cat"], true);
    ws.put(
        "file.cbl",
        "id division. program-id. control. data division. working-storage section.
01 row-data. 05 k pic 9(5). 05 balance pic s9(9)v99 comp-3.
01 rid pic 9(5) value 42.
01 resp-code pic 99.
procedure division.
exec cics read file('LEDGER') ridfld(rid) into(row-data) resp(resp-code) end-exec
exec cics rewrite file('LEDGER') from(row-data) resp(resp-code) end-exec
if resp-code <> 16 move 1 to return-code end-if
exec cics write file('LEDGER') ridfld(rid) from(row-data) resp(resp-code) end-exec
if resp-code <> 14 move 2 to return-code end-if
exec cics delete file('LEDGER') ridfld(rid) resp(resp-code) end-exec
exec cics read file('LEDGER') ridfld(rid) into(row-data) resp(resp-code) end-exec
if resp-code <> 13 move 3 to return-code end-if
exec cics write file('LEDGER') ridfld(rid) from(row-data) resp(resp-code) end-exec
if resp-code <> 0 move 4 to return-code end-if
exec cics read file('LEDGER') ridfld(rid) into(row-data) update resp(resp-code) end-exec
move 43 to k
exec cics rewrite file('LEDGER') from(row-data) resp(resp-code) end-exec
if resp-code <> 16 move 5 to return-code end-if
goback.",
    );
    ws.cmd(&["job", "file.cbl", "--catalog", "local.cat"], true);
}

#[test]
fn jcl_preflight_cond_and_corrupt_catalog_fail_closed() {
    let ws = Fixture::new("preflight");
    ws.job_sources();
    assert!(ws
        .cmd(
            &[
                "job",
                "job.jcl",
                "--program",
                "INIT=init.cbl",
                "--catalog",
                "data.cat"
            ],
            false
        )
        .contains("unbound PGM PAYMENT"));
    assert!(!ws.0.join("data.cat").exists());
    ws.put(
        "job.jcl",
        "//DEMO JOB\n//A EXEC PGM=FAIL\n//B EXEC PGM=INIT,COND=(4,LT,A)",
    );
    ws.put("fail.apsis", "fn main() -> i64 { return 8 }");
    let r = Command::new(env!("CARGO_BIN_EXE_apsis"))
        .current_dir(&ws.0)
        .args([
            "job",
            "job.jcl",
            "--program",
            "FAIL=fail.apsis",
            "--program",
            "INIT=init.cbl",
        ])
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8(r.stdout).unwrap().contains("B SKIPPED"));
    ws.put("data.cat", "unrelated data");
    assert!(ws
        .cmd(&["job", "init.cbl", "--catalog", "data.cat"], false)
        .contains("invalid catalog"));
    assert_eq!(ws.get("data.cat"), b"unrelated data");
    ws.put(
        "job.jcl",
        "//DEMO JOB\n//S EXEC PGM=INIT\n//F DD DSN=../DATA",
    );
    assert!(ws.cmd(JOB, false).contains("invalid DD"));
}

#[test]
fn ksds_unload_round_trip_orders_records_and_keeps_packed_bytes() {
    let ws = Fixture::new("ksds-unload");
    let cmd = [
        "ksds",
        "import",
        "BANK.FILE",
        "rows",
        "--catalog",
        "data",
        "--key-width",
        "2",
        "--lrecl",
        "4",
    ];
    let row = [0xf1, 0xf2, 0x33, 0x4d];
    let earlier = [0xf0, 0xf9, 0x54, 0x0c];
    ws.put("rows", [row, row].concat());
    assert!(ws.cmd(&cmd, false).contains("duplicate"));
    ws.put("rows", &row[..3]);
    assert!(ws.cmd(&cmd, false).contains("partial"));
    ws.put("rows", [row, earlier].concat());
    ws.cmd(&cmd, true);
    let export = ["ksds", "export", "BANK.FILE", "sorted", "--catalog", "data"];
    ws.cmd(&export, true);
    assert_eq!(ws.get("sorted"), [earlier, row].concat());
    ws.cmd(&export, false);
    ws.cmd(&cmd, false);
}

#[cfg(unix)]
#[test]
fn live_adapters_pass_expected_arguments_to_local_test_doubles() {
    use std::os::unix::fs::PermissionsExt;
    let ws = Fixture::new("adapters");
    ws.job_sources();
    for tool in ["zowe", "db2"] {
        ws.put(
            tool,
            r#"#!/bin/sh
echo "$@" >> calls
case "$3" in SELECT*) echo "37450";; esac
exit 0
"#,
        );
        fs::set_permissions(ws.0.join(tool), fs::Permissions::from_mode(0o700)).unwrap();
    }
    let run = |args: &[&str]| {
        let r = Command::new(env!("CARGO_BIN_EXE_apsis"))
            .args(args)
            .env("PATH", &ws.0)
            .current_dir(&ws.0)
            .output()
            .unwrap();
        assert!(r.status.success(), "{r:?}");
    };
    ws.put(
        "query.cbl",
        "id division. program-id. query. data division. working-storage section.
01 id-no pic 9(5) value 42. 01 result-amt pic s9(9)v99 comp-3.
procedure division.
exec sql select balance into :result-amt from postings where acct = :id-no end-exec
if result-amt <> 374.50 move 8 to return-code end-if goback.",
    );
    run(&["job", "query.cbl", "--db2", "BANK"]);
    run(&["job", "--submit-zowe", "job.jcl"]);
    let calls = String::from_utf8(ws.get("calls")).unwrap();
    assert!(calls.starts_with(
        "+c -x CONNECT TO BANK\n+c -x SELECT BIGINT(BALANCE * 100) FROM POSTINGS WHERE ACCT = 42"
    ));
    assert!(calls.contains("+c -x COMMIT\n+c -x ROLLBACK\n+c -x CONNECT RESET\n"));
    assert!(calls.contains("zos-jobs submit local-file "));
    assert!(calls.ends_with("job.jcl --wait-for-output\n"));
}

#[test]
fn zos_batch_goff_cards_and_binder_job() {
    let f = Fixture::new("goff-batch");
    f.put(
        "batch.apsis",
        include_str!("../../../examples/88_zos_reconcile.apsis"),
    );
    let args = [
        "build",
        "batch.apsis",
        "--target",
        "zos-s390x",
        "--member",
        "APSBATCH",
        "--zos-hlq",
        "USER.APSIS",
        "--require-proof",
    ];
    assert!(f.cmd(&args, true).contains("proof gate"));
    let obj = f.get("batch.obj");
    let (cards, remainder) = obj.as_chunks::<80>();
    assert!(remainder.is_empty());
    assert!(cards.iter().all(|c| c[0] == 3 && c[2] == 0));
    assert_eq!(cards[0][1], 0xf0);
    assert_eq!(cards.last().unwrap()[1], 0x40);
    for (i, c) in cards[1..4].iter().enumerate() {
        assert_eq!(
            (c[1], c[3], c[7], c[11]),
            (0, i as u8, i as u8 + 1, i as u8)
        );
    }
    assert_eq!(cards[2][61], 3);
    assert_eq!(cards[3][60], 2);
    assert_eq!(
        &cards[3][72..],
        &[0xc1, 0xd7, 0xe2, 0xc2, 0xc1, 0xe3, 0xc3, 0xc8]
    );
    let mut text = vec![];
    for card in &cards[4..cards.len() - 1] {
        assert_eq!((card[1], card[7]), (0x10, 2));
        assert_eq!(&card[12..16], &(text.len() as u32).to_be_bytes());
        let n = card[23] as usize;
        assert!((1..=56).contains(&n));
        text.extend_from_slice(&card[24..24 + n]);
        assert!(card[24 + n..].iter().all(|&b| b == 0));
    }
    assert_eq!(&cards[2][24..28], &(text.len() as u32).to_be_bytes());
    assert_eq!(&text[..4], &[0x90, 0xec, 0xd0, 12]);
    let jcl = String::from_utf8(f.get("batch.obj.jcl")).unwrap();
    assert!(jcl.contains("USER.APSIS.OBJ(APSBATCH)") && jcl.contains(" NAME APSBATCH\n"));
    assert!(jcl.contains("PGM=APSBATCH,COND=(0,NE,BIND)") && jcl.contains("REUS"));
    f.cmd(&args, true);
    assert_eq!(obj, f.get("batch.obj"));
}

#[test]
fn zos_callable_copybook_and_read_only_text() {
    let f = Fixture::new("goff-call");
    f.put(
        "pay.apsis",
        include_str!("../../../examples/86_cobol_settlement.apsis"),
    );
    let report = f.cmd(
        &[
            "build",
            "pay.apsis",
            "--target",
            "s390x-ibm-zos",
            "--member",
            "APSSETTL",
            "--entry",
            "settle_chf",
            "--emit-header",
            "--zos-hlq",
            "USER.APSIS",
            "-o",
            "settle",
        ],
        true,
    );
    let cpy = String::from_utf8(f.get("settle.cpy")).unwrap();
    assert!(cpy.lines().all(|l| l.len() <= 72));
    assert_eq!(cpy.matches("-ARG-").count(), 3);
    assert!(cpy.contains("APSSETTL-VERSION PIC S9(9) COMP-5 VALUE 1."));
    let len = cpy
        .lines()
        .nth(1)
        .unwrap()
        .split_whitespace()
        .last()
        .unwrap()
        .trim_end_matches('.');
    assert!(report.contains(&format!("{len} byte parameter area")));
    assert_eq!(f.get("settle")[160 + 63], 10);
    let jcl = String::from_utf8(f.get("settle.jcl")).unwrap();
    assert!(jcl.contains("RENT") && !jcl.contains("//RUN"));
}

#[test]
fn zos_rejects_unsupported_programs_and_unsafe_deck_names() {
    let f = Fixture::new("goff-errors");
    f.put("x.apsis", "fn main() -> i64 { return 7 }");
    let build = ["build", "x.apsis", "--target", "zos-s390x"];
    for opts in [
        vec!["--member", "9ABC"],
        vec!["--member", "TOOLONGXX"],
        vec!["--zos-hlq", "A..B"],
        vec!["--zos-hlq", "A\n//BAD"],
        vec!["--entry", "missing"],
        vec!["--emit-header"],
        vec!["--prove-codegen"],
    ] {
        f.cmd(&[&build[..], &opts].concat(), false);
    }
    f.cmd(
        &[
            "build",
            "x.apsis",
            "--target",
            "linux-arm64",
            "--member",
            "PAY",
        ],
        false,
    );
    assert!(f
        .cmd(
            &[
                "run",
                "-e",
                "fn main() -> i64 { return 7 }",
                "--target",
                "zos-s390x"
            ],
            false
        )
        .contains("binder"));
    for src in [
        "fn main(a:i64) -> i64 {return a}",
        "fn main() -> f64 {return 1.0}",
        "fn main() -> i64 {return main()}",
    ] {
        f.put("x.apsis", src);
        f.cmd(&build, false);
    }
    assert!(!f.0.join("x.obj").exists());
}

#[test]
fn zos_amode64_os_save_area_and_dsect() {
    let f = Fixture::new("goff-os64");
    f.put(
        "pay.apsis",
        include_str!("../../../examples/86_cobol_settlement.apsis"),
    );
    let args = [
        "build",
        "pay.apsis",
        "--target",
        "zos-s390x",
        "--amode",
        "64",
        "--member",
        "APSOS64",
        "--zos-hlq",
        "USER.APSIS",
    ];
    f.cmd(
        &[&args[..], &["--entry", "settle_chf", "--emit-header"]].concat(),
        true,
    );
    let obj = f.get("pay.obj");
    assert_eq!(obj[3 * 80 + 60], 4);
    assert_eq!(obj[3 * 80 + 66], 0);
    assert_eq!(&obj[344..350], &[0xeb, 0xec, 0xd0, 8, 0, 0x24]);
    let dsect = String::from_utf8(f.get("pay.obj.dsect")).unwrap();
    assert!(dsect.contains("APSOS64P3 DS D") && dsect.contains("APSOS64N EQU *-APSOS64A"));
    assert!(!f.0.join("pay.obj.cpy").exists());
    f.cmd(&args, true);
    let jcl = String::from_utf8(f.get("pay.obj.jcl")).unwrap();
    assert!(jcl.contains("AMODE=64") && !jcl.contains("//RUN"));
}

#[test]
fn zos_xplink_leaf_has_consistent_entry_and_le_relocations() {
    let f = Fixture::new("goff-xplink");
    f.put(
        "pay.apsis",
        include_str!("../../../examples/86_cobol_settlement.apsis"),
    );
    let args = [
        "build",
        "pay.apsis",
        "--target",
        "zos-s390x",
        "--amode",
        "64",
        "--xplink",
        "--entry",
        "settle_chf",
        "--member",
        "APSXP64",
        "--emit-header",
        "--zos-hlq",
        "USER.APSIS",
        "--require-proof",
    ];
    f.cmd(&args, true);
    let obj = f.get("pay.obj");
    let (cards, remainder) = obj.as_chunks::<80>();
    assert!(remainder.is_empty());
    let word = |c: &[u8], at: usize| u32::from_be_bytes(c[at..at + 4].try_into().unwrap()) as usize;
    let entry = cards
        .iter()
        .find(|c| c[1] == 0 && c[3] == 2 && c[65] == 4)
        .unwrap();
    assert_eq!((entry[60], entry[66], word(entry, 16)), (4, 32, 16));
    let payload = |id: u8| {
        cards
            .iter()
            .filter(|c| c[1] == 16 && c[7] == id)
            .flat_map(|c| c[24..24 + c[23] as usize].iter().copied())
            .collect::<Vec<_>>()
    };
    let code = payload(2);
    assert_eq!(code.len(), word(&cards[2], 24));
    assert_eq!(&code[..8], &[0, 0xc3, 0, 0xc5, 0, 0xc5, 0, 0xf1]);
    let ppa1 = word(&code, 8);
    assert_eq!(word(&code, 12), 8);
    assert_eq!(&code[ppa1..ppa1 + 2], &[2, 0xce]);
    assert_eq!(word(&code, ppa1 + 14), ppa1);
    let ppa2 = ppa1 + word(&code, ppa1 + 4);
    assert_eq!(word(&payload(4), 4), ppa2);
    assert_eq!(word(&code, ppa2 + 4) as i32, -(ppa2 as i32));
    let rlds: Vec<_> = cards.iter().filter(|c| c[1] == 32).collect();
    assert_eq!(rlds.len(), 2);
    for (r, field, offset, width, plus, minus) in
        [(rlds[0], 2, ppa2 + 4, 4, 6, 5), (rlds[1], 4, 0, 8, 5, 6)]
    {
        assert_eq!(r[5], 40);
        for (at, id, sign) in [(6, plus, 0), (26, minus, 2)] {
            assert_eq!(
                (
                    r[at + 2],
                    r[at + 4],
                    word(r, at + 8),
                    word(r, at + 12),
                    word(r, at + 16)
                ),
                (sign, width, id, field, offset)
            );
        }
    }
    let jcl = String::from_utf8(f.get("pay.obj.jcl")).unwrap();
    assert!(
        jcl.contains(" ENTRY CELQSTRT") && jcl.contains("OBJ(APSDRV64)") && !jcl.contains("//RUN")
    );
    let header = String::from_utf8(f.get("pay.obj.h")).unwrap();
    assert!(header.lines().all(|line| line.len() <= 72));
    assert!(
        header.contains("long long args[3]") && header.contains("int APSXP64(APSXP64_area *area)")
    );
    f.cmd(&args, true);
    assert_eq!(obj, f.get("pay.obj"));
}

#[test]
fn zos_invalid_linkage_fails_before_emission() {
    let f = Fixture::new("goff-bad-abi");
    f.put("x.apsis", "fn main() -> i64 { return 7 }");
    for flags in [
        vec!["--amode", "24"],
        vec!["--amode"],
        vec!["--xplink"],
        vec!["--amode", "31", "--xplink", "--entry", "main"],
        vec!["--amode", "64", "--xplink"],
        vec![
            "--amode", "64", "--xplink", "--entry", "main", "--member", "CELQSTRT",
        ],
    ] {
        f.cmd(
            &[&["build", "x.apsis", "--target", "zos-s390x"][..], &flags].concat(),
            false,
        );
    }
    f.cmd(
        &[
            "build",
            "x.apsis",
            "--target",
            "linux-arm64",
            "--amode",
            "64",
        ],
        false,
    );
    assert!(!f.0.join("x.obj").exists());
}
