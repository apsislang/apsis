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
