# Tour of Apsis

**Apsis** is a zero-dependency, memory-safe, formally verified systems programming language that compiles directly to **26 native CPU, Solana sBPF, Linux Kernel eBPF, Ethereum EVM, PolkaVM/zkVM, GPU, WebAssembly, Quantum, and Zero-Knowledge targets** — with no LLVM, no C toolchain, and zero external crate dependencies, backed by dual independent `.apc` proof-certificate kernels.

---

## 1. Quick Start

```bash
# Verify types, units, effects, and SMT contracts
apsis check examples/44_named_args_defaults_bitnot.apsis

# Execute natively on your host CPU (Mach-O ARM64 / ELF x86_64 / PE x86_64)
apsis run examples/45_native_println_strings.apsis --native

# Compare the VM with Linux x86_64, Windows x86_64/ARM64 and all three bare-metal targets
apsis run examples/47_selfhost_stage2_and_simd.apsis --target all

# Build a Windows ARM64 executable and a bare-metal x86_64 payload
apsis build examples/47_selfhost_stage2_and_simd.apsis --target windows-arm64 -o simd.exe
apsis build examples/47_selfhost_stage2_and_simd.apsis --target freestanding-x86_64 -o simd.bin

# Run @test functions
apsis test examples
```

---

### Translating a COBOL calculation

[Example 86](https://apsislang.org/playground/#cobol) lifts a [CHF settlement subprogram](https://github.com/apsislang/apsis/blob/main/examples/cobol/settle.cbl) into a callable function. Run these commands from the repository root.

```sh
apsis bindgen examples/cobol/payment.cpy -o payment.apsis
apsis lift examples/cobol/settle.cbl --result CLOSING-CHF --verify -o settle.apsis
apsis check payment.apsis settle.apsis
apsis test examples/86_cobol_settlement.apsis
```

Save the following next to `settle.apsis` and run it with `apsis run main.apsis`. A balance of CHF 500.00 minus CHF 125.00 and a CHF 0.50 fee leaves 37,450 rappen.

```apsis
import settle.{settle_chf}

fn main() -> i64 {
    return settle_chf(50000, 12500, 50)
}
```

**Copybooks.** For a flat level-01 record, `bindgen` emits a logical record type with source byte offsets, widths and scales in comments. `PIC X` becomes a decoded string. A numeric field becomes an integer scaled by its implied decimal point. For example, `S9(9)V99 COMP-3` occupies six source bytes and has scale two. Supply decoded values at the boundary. The generated type does not unpack bytes or transcode EBCDIC. See the [GnuCOBOL data representation guide](https://gnucobol.sourceforge.io/HTML/gnucobpg.html).

**Programs.** Use ASCII fixed-format or free-format source. Fixed format uses columns 8–72. A `>>SOURCE FORMAT FREE` directive removes ambiguity. The translator supports scalar level-01 and level-77 numeric fields with up to 18 digits, `VALUE`, `DISPLAY` storage, `COMP-3`, `MOVE`, `ADD`, `SUBTRACT`, `MULTIPLY`, `COMPUTE` with `+`, `-`, `*` and parentheses, and comparisons with explicit `END-IF`. The following sections cover includes, external programs, loops and sequential files.

A standalone program becomes `main`. A `PROCEDURE DIVISION USING` subprogram becomes a function named after its program ID with up to eight scalar inputs. Each call initializes its own working storage. Use `--result` to select the output or use a `RETURNING` field. The default is `RETURN-CODE`. A selected linkage output must be written before being read on every path. Other arguments are read-only. Source names become lowercase and hyphens become underscores.

**Migration checks.** Arithmetic uses scaled integers. A store truncates excess fractional digits toward zero, drops high digits beyond the receiving picture and drops the sign for unsigned fields. The translator rejects expressions whose inferred bounds exceed its integer range. Review the field widths and overflow policy before reuse. `--verify` compares a wide-integer evaluator with the Apsis VM on sample inputs. It cannot establish full equivalence or check a specific mainframe dialect.

For an independent comparison with GnuCOBOL, run the supplied driver. Its four results correspond to 37450, 50000, −51 and −50 rappen in the Apsis tests. The last case deliberately exceeds the receiving field’s width.

```sh
cobc -x -free -o probe crates/apsis-cli/tests/fixtures/settle_driver.cob examples/cobol/settle.cbl
./probe
```

### External COBOL programs and loops

[Example 87](https://apsislang.org/playground/#monthly) pays three instalments from CHF 500.00. The [caller](../examples/cobol/monthly.cbl) includes its declarations with `COPY`, repeats a paragraph with `PERFORM` and calls the settlement module. Run these commands from the repository root.

```sh
apsis lift examples/cobol/monthly.cbl --link examples/cobol/settle.cbl:closing-chf --result closing-chf --verify -o monthly.apsis
apsis run monthly.apsis
apsis test examples/87_monthly_payments.apsis
```

The balance is 12,350 rappen. The generated caller and callee are ordinary Apsis functions. Review the following translation limits before migrating a job.

- `COPY` resolves bare or quoted member names next to the including file, then in directories supplied with `-I dir`. It tries the exact name, `.cpy` and `.copy`, ignoring case. Nested includes and single-word `REPLACING old BY new` or `REPLACING ==old== BY ==new==` are supported. Paths, ambiguous members, cycles and nesting beyond 32 files are rejected.
- Supply one `--link source.cbl:OUTPUT` per external program. Literal `CALL` targets resolve by program ID at translation time. Use matching numeric pictures in `USING` order, by reference, with read-only inputs and a distinct final output. Each linked program must be self-contained and use implicit success status. For identifier-based calls, see [mainframe jobs](#mainframe-jobs).
- Use inline `PERFORM … END-PERFORM` or call a single-sentence paragraph defined after the entry point’s terminating `GOBACK.`. Counts with `TIMES`, pretested `UNTIL` and integer `VARYING … FROM … BY … UNTIL` are supported. Paragraphs can also run once.

### Batch files and EBCDIC

Use `--encoding` for the source, copybooks and linked modules. Pass `--lrecl 80` for a stream of 80-byte source records without line separators. Use `--data-encoding` independently for record digits and space padding. Text conversion supports UTF-8 and [IBM CCSIDs](https://www.ibm.com/docs/en/zos/3.2.0?topic=support-supported-ccsids) 037, 500, 1047, 1140 and 1148. Conversion fails if a character cannot be represented.

```sh
apsis transcode notes.txt --from utf8 --to 1148 -o notes.ebc
apsis transcode notes.ebc --from 1148 --to utf8 -o restored.txt
apsis bindgen deck.cpy --encoding 500 --lrecl 80 -I copybooks -o deck.apsis
```

Do not transcode whole records containing packed amounts. The [batch example](../examples/cobol/batch.cbl) reads 21-byte records from `payments.dat` and replaces `balances.dat` at `CLOSE`. Use a scratch directory with fixture data. Here is a single payment with an EBCDIC account number, an opening balance of CHF 500, a debit of CHF 125 and a fee of CHF 0.50.

```sh
apsis lift examples/cobol/batch.cbl --link examples/cobol/settle.cbl:closing-chf --result processed --data-encoding 1148 -o batch.apsis
python3 -c 'from pathlib import Path; Path("payments.dat").write_bytes(bytes.fromhex("f0f0f0f0f1 00000050000c 00000012500f 0000050f"))'
apsis run batch.apsis
od -An -tx1 balances.dat
```

Expect one processed record and bytes `f0 f0 f0 f0 f1 00 00 00 37 45 0c`. Lifting only generates code. Running the generated `main` uses `!FS`. The `--verify` sampler refuses file programs, so compare fixture outputs with the original job. The generated program returns −1 for input errors or incomplete records, −2 for invalid numeric data and −3 for output capacity or write errors.

- Use one flat, fixed-length `FD` per `SELECT` with a quoted local file name. Each sequential file is buffered up to 1 MiB. Use one unconditional `OPEN INPUT` or `OPEN OUTPUT` and `CLOSE` per file. Use `READ … AT END … NOT AT END … END-READ` and `WRITE record`.
- Numeric fields support unsigned DISPLAY digits, EBCDIC trailing signed DISPLAY and signed or unsigned COMP-3. Signed fields accept [IBM sign codes](https://www.ibm.com/docs/en/cobol-zos/6.4.0?topic=arithmetic-sign-representation-zoned-packed-decimal-data) and write C for positive or zero and D for negative. Unsigned packed data requires F. Negative zero normalizes to zero.
- [Text and packed record example](../examples/cobol/copytext.cbl) uses `MOVE` between `PIC X` fields. Bytes are preserved, right-truncated or space-padded to the receiving width. No character set conversion occurs inside the record.

The source translator still excludes persistent subprogram storage, `REDEFINES`, `OCCURS`, edited pictures, rounding and size-error handlers, and variable-length files. For keyed files and transactions use the job runner below.

### Native z/OS objects

The Rust compiler can generate experimental z/Architecture code for batch steps and COBOL, assembler or LP64 C callers. [Build sample files in your browser](https://apsislang.org/tour/#zos) or run these commands from the repository root.

```sh
mkdir -p target/zos
apsis build examples/88_zos_reconcile.apsis --target zos-s390x \
  --member APSBATCH --zos-hlq USER.APSIS --require-proof \
  -o target/zos/APSBATCH.obj
apsis build examples/86_cobol_settlement.apsis --target zos-s390x \
  --entry settle_chf --member APSSETTL --zos-hlq USER.APSIS \
  --require-proof --emit-header -o target/zos/APSSETTL.obj
```

**What runs where.** The compiler writes fixed 80-byte [GOFF records](https://www.ibm.com/docs/en/zos/3.1.0?topic=facilities-generalized-object-file-format-goff) with a single position-independent code section. The [IBM binder](https://www.ibm.com/docs/en/zos-basic-skills?topic=zos-how-load-module-is-created) must build the program object. The CLI and website do not submit these jobs. Local tests check object records and execute the instructions under QEMU and Hercules. IBM binder acceptance, Language Environment interoperability and z/OS execution remain unverified.

#### Run locally with Apsis ZLab

[Try the browser lab](https://apsislang.org/tour/#zlab) or install [Apsis ZLab](https://github.com/apsislang/apsis-zlab) from a sibling checkout. From the Apsis repository, use the objects built above.

```sh
cargo install --path ../apsis-zlab
zlab job target/zos/APSBATCH.obj.jcl target/zos/APSBATCH.obj
zlab run target/zos/APSSETTL.obj 50000 12500 50
zlab payment target/zos/APSSETTL.obj 12500
zlab payment target/zos/APSSETTL.obj 12500 syncpoint
```

The settlement returns 37,450 rappen. The last command deliberately exits with status 32. Both balances stay at 50,000 and the postings table stays empty. Each invocation starts a fresh simulation.

ZLab binds the Apsis GOFF subset and interprets integer instructions. It models OS and XPLINK leaf calls, selected JCL steps and the CICS, VSAM and Db2 operations used by these examples. For an independent instruction check, run the Hercules script in the ZLab repository. Only an authorized IBM environment can verify the actual host integrations.

To test fresh compiler output, build the CLI and run the cross-repository checks with Python 3.

```sh
cargo build -p apsis-cli
python3 examples/zos/zlab_test.py --apsis target/debug/apsis --zlab "$(command -v zlab)"
```

#### Test on an IBM host

[Download APSTEST.jcl](https://apsislang.org/assets/zos/APSTEST.jcl) for a first binder check. The job includes the batch object as text and uses temporary data sets. Review the JOB card and the [host instructions](https://github.com/apsislang/apsis/blob/main/examples/zos/HOST.md) before submitting on an authorized system. Keep the four step codes and the binder map. The [full kit](https://apsislang.org/assets/zos/apsis-zos-lab.zip) adds the COBOL and LP64 C callers, VSAM and Db2 setup for synthetic records, and a CICS terminal program that calls APSQUOTE without posting a payment.

[IBM’s three-day ZD&T trial](https://early-access.ibm.com/software/support/trial/cst/welcomepage.wss?siteId=1179&tabId=3094&w=1) offers a prebuilt z/OS environment. Check the [trial rules](https://early-access.ibm.com/software/support/trial/cst/welcomepage.wss?siteId=1658&tabId=4529&w=1), transfer options and installed subsystems before starting. The [IBM Z and LinuxONE Partner Network validation program](https://zlpn.ibm.com/docs/validation/program-description/) is another option for eligible software vendors. Neither route guarantees access to a particular test region.

Rebuild the files locally with Python 3 and the CLI. Add `--native-tools` to the last command to check the decoder with Regina REXX and the terminal program with GnuCOBOL. These checks substitute local file I/O and simulated LINK responses. They cannot verify IBM services.

```sh
cargo build -p apsis-cli
python3 examples/zos/host_kit.py --apsis target/debug/apsis --out target/zos-host
python3 examples/zos/host_test.py target/zos-host
```

**Try it in a test library**

1. Substitute your own data set prefix for `USER.APSIS`. Each qualifier and member name must start with an uppercase letter and contain 1–8 uppercase letters or digits. Use an existing FB 80 object library and a separate program library (PDSE). Choose unused names. The default member is `APSMAIN`.
2. Transfer each `.obj` as **binary**, with no line endings or character conversion, to the matching member such as `USER.APSIS.OBJ(APSBATCH)`. Transfer the `.obj.jcl` and `.obj.cpy` sidecars as **text** using the installation's source encoding. Browser files use the shorter endings `.jcl` and `.cpy`.
3. Review the JOB card, storage and library names. The binder template uses `ENTRY` and `NAME` without replacement. Inspect the binder map for the intended entry, AMODE 31 and RMODE ANY. The batch template also runs the new member on a zero binder return code. Its parameterless `main` returns the step code in R15. Example 88 expects 0 for CHF 123.50 after three payments. Results outside 0–4095 give RC 16. Batch code uses writable storage in the section and requires serialized use (REUS).
4. The callable template binds only. Put the generated copybook in your copy library as `APSSETTL`. Compile [the sample driver](https://github.com/apsislang/apsis/blob/main/examples/zos/driver.cbl) with your 31-bit Enterprise COBOL procedure and include the new load library in its search path. The driver calls by program name, checks the status and expects 37,450 rappen. A missing routine gives driver RC 20.

**AMODE 31 calling convention.** An explicit `--entry` (even `--entry main`) selects the callable form. Pass one writable group BY REFERENCE, with a separate copy for each concurrent invocation. The generated copybook and object must come from the same build. The standard non-XPLINK interface expects R1 to point to a 31-bit parameter list, R13 to address a writable 72-byte save area, R14 to contain the return address and R15 the entry address. The last-parameter marker is masked off. The code preserves the full width of R2–R6 and leaves R7–R13 untouched.

| Byte offset | Big-endian field |
| --- | --- |
| 0, 4 | Two 32-bit integers with the exact generated group length and version 1 |
| 8 | Signed 64-bit result, valid only on RC 0 |
| 16–55 | Register saves, reserved |
| 56 onward | Signed 64-bit arguments in declaration order followed by private workspace |

RC 12 signals a null parameter list, null area, wrong declared length or wrong version. RC 16 signals division or remainder by zero or signed minimum divided by −1. Callers must provide accessible storage, validate refinements and convert decimal amounts to the right scale. The length field cannot establish actual buffer capacity. Treat the whole group as sensitive scratch storage.

**CICS, VSAM and Db2 example.** [APSQUOTE](https://github.com/apsislang/apsis/blob/main/examples/zos/apsquote.cbl) is a read-only host adapter. It uses [CICS READ](https://www.ibm.com/docs/en/cics-ts/6.x?topic=records-direct-reading-using-read-command) against a test KSDS named `APSACCT` (five EBCDIC digits at offset 0 followed by six bytes of signed packed rappen). A singleton SELECT checks the same balance in `APSIS.ACCOUNTS` with unique `ACCT_ID CHAR(5)` and non-null `BALANCE_RP DECIMAL(11,0)`. It calls the Apsis routine only when the two balances agree. These two reads do not guarantee a consistent snapshot. The example never posts a transaction.

Use your installation's CICS translator and Db2 SQL processor, compile with RENT and NODYNAM, and [statically bind](https://www.ibm.com/docs/en/cics-ts/6.x?topic=programs-rules-calling-subprograms) the APSSETTL object into the CICS program with your normal interface modules. Use the CICS program's entry point. The standalone binder job above is for a separate dynamic caller. The program needs an installed file, Db2 package and plan, read access and a CICS program definition. Invoke it via LINK with exactly the 35-byte [COMMAREA](https://github.com/apsislang/apsis/blob/main/examples/zos/apsquote.cpy). A different length returns without touching the caller's storage. Check AQ-STATUS before using AQ-CLOSING. Status 0 means success, 4 a mismatch, 8 a file error, 12 invalid data or picture overflow, 16 a SQL error and 20 a routine error.

#### AMODE 64 and XPLINK

Both 64-bit interfaces pass the same area layout as the 31-bit example, with 64-bit pointers. An area must belong to one invocation. Never pass an AMODE 31 copybook address directly across addressing modes.

```sh
apsis build examples/86_cobol_settlement.apsis --target zos-s390x \
  --amode 64 --entry settle_chf --member APSOS64 --emit-header \
  --require-proof --zos-hlq USER.APSIS -o target/zos/APSOS64.obj

apsis build examples/86_cobol_settlement.apsis --target zos-s390x \
  --amode 64 --xplink --entry settle_chf --member APSXP64 \
  --emit-header --require-proof --zos-hlq USER.APSIS -o target/zos/APSXP64.obj
```

| Interface | On entry | On return |
| --- | --- | --- |
| 64-bit OS linkage | R1 points to a single untagged doubleword area address. R13 points to a doubleword-aligned [144-byte F4SA save area](https://www.ibm.com/docs/en/SSLTBW_3.2.0/pdf/ieaa600_v3r2.pdf#page=42). | R15 holds the status. Return through R14. |
| XPLINK64 | R1 directly addresses the group. R4 remains the biased stack pointer. The caller supplies the XPLINK environment and return point. | R3 holds the status. Resume at R7 + 2. |

**Assembler caller.** Use the generated `.obj.dsect` as a layout, allocate the indicated length, set the length and version 1 and fill the arguments. Pass the address list to a caller already in AMODE 64. Without `--entry` an OS-linkage member uses internal storage and returns a bounded step code, as in the AMODE 31 batch case. The 64-bit job only binds the member. It does not generate a mode switch, a JES launch step or an LE startup routine.

**LP64 C caller.** Copy the generated `.obj.h` as `APSXP64.h` for [APSDRV64](https://github.com/apsislang/apsis/blob/main/examples/zos/apsdrv64.c). Compile that caller in LP64 XPLINK mode into `USER.APSIS.OBJ(APSDRV64)`. Transfer the Apsis object to `USER.APSIS.OBJ(APSXP64)`. Review the generated JCL, particularly the installed Language Environment libraries. The [64-bit binder job](https://publibz.boulder.ibm.com/epubs/pdf/ceeam160.pdf#page=57) uses `CELQSTRT` and creates `APSDRV64`. A successful run returns 0 after checking the balance and an invalid version. This is a fixed single-pointer, integer-status leaf interface with entry and prolog metadata. It does not implement arbitrary C signatures, variadic calls, callbacks, exception handling, DLL exports or 31-bit XPLINK.

#### Posting through CICS, VSAM and Db2

[APSPOST](https://github.com/apsislang/apsis/blob/main/examples/zos/apspost.cbl) is a writable AMODE 31 Enterprise COBOL example. It calls the same Apsis `APSSETTL` object as APSQUOTE. It locks the VSAM account with READ UPDATE, validates the calculation, inserts a unique request ID into Db2, updates the matching opening balance and rewrites the VSAM record. CICS coordinates the [unit of work](https://www.ibm.com/docs/en/db2-for-zos/12.0.0?topic=recovery-unit-work-in-cics). A failed operation requests rollback. A failed rollback triggers an abend. A repeated request can be rejected without returning the original result.

**Use an isolated test region with synthetic records.** APSPOST issues a [CICS syncpoint](https://www.ibm.com/docs/en/cics-ts/6.x?topic=summary-syncpoint) for the entire task. Give it a dedicated local caller with no other pending work. Do not call it from an existing business transaction. No authorization model, production recovery procedure or audit controls are provided.

1. In a separate schema, review [the sample tables and indexes](https://github.com/apsislang/apsis/blob/main/examples/zos/accounts.sql) and adjust the SQL qualifiers consistently. The two unique indexes are required. Seed account 00042 with 50,000 rappen.
2. Compile [APSSEED](https://github.com/apsislang/apsis/blob/main/examples/zos/apsseed.cbl). Adapt [seed.jcl](https://github.com/apsislang/apsis/blob/main/examples/zos/seed.jcl) to create a fresh KSDS. The loader opens OUTPUT. Never point it at existing data or restart at SEED. Install the file as a **recoverable**, update-enabled APSACCT under CICS. Configure the CICS Db2 connection and recovery resources before testing.
3. Translate, precompile, compile and statically bind APSPOST as described for APSQUOTE. Bind its Db2 package and grant the test identity access to the test resources. The program requires the generated APSSETTL copybook and [APSPOST copybook](https://github.com/apsislang/apsis/blob/main/examples/zos/apspost.cpy).
4. Invoke by local CICS LINK with exactly 51 bytes. Use a fresh 16-digit nonzero request ID, account 00042, debit 12500 and fee 50. A wrong length returns without touching the group. Initialize the status to a failure sentinel. On success check for 37450 in the returned group, the VSAM file and the Db2 mirror, with exactly one posting. Repeat the request and verify neither store changed. Test stale balances and forced write failures on the host.

| AP-STATUS | Meaning |
| --- | --- |
| 0 | Syncpoint returned normally. Check host recovery logs for in-doubt work. |
| 4 / 8 / 12 | Missing or stale mirror, file error, or invalid input or record |
| 16 / 20 | SQL failure or unexpected settlement result |
| 24 / 28 | Duplicate posting key or insufficient balance |
| 32 | CICS reported rollback at syncpoint |

On any uncertain outcome, reconcile the original request ID with both stores before retrying. These are sample native host programs. They do not turn the local job interpreter into a transaction server.

#### Choosing a z/OS test environment

| Goal | Environment |
| --- | --- |
| Test the instructions locally | [QEMU](https://www.qemu.org/docs/master/system/target-s390x.html) user mode runs a small s390x Linux harness. [Hercules](https://github.com/SDL-Hercules-390/hyperion) can run the two bare-metal 64-bit checks without an OS image. The harness was exercised with Debian Hercules 3.13. |
| Bind and run with IBM software | Use an authorized z/OS test LPAR or [IBM Test Accelerator for Z](https://www.ibm.com/docs/en/wazi-aas/1.1.0?topic=release-notes) On-Demand Environments on Linux x86-64 or s390x. IBM identifies it as the successor to Wazi as a Service. [IBM ZD&T](https://www.ibm.com/docs/en/zdt/14.0.x?topic=overview) also supports x86 Linux development labs. Check image, middleware and license availability with the installation. |
| Work from an Arm Mac | Run local checks in a Linux container and use a remote IBM environment for host tests. [VirtualBox](https://docs.oracle.com/en/virtualization/virtualbox/7.2/user/Introduction.html) alone does not emulate IBM Z. |

**Scope and local tests.** The target accepts integer and boolean operations, branches, loops and nonrecursive internal calls, with a 512 KiB workspace limit. Public inputs and results must be `i64`. It does not supply floating point, general I/O, in-process subsystem drivers or a Language Environment runtime. The COBOL adapter owns host services. The local job runner below is separate. `--require-proof` covers source obligations. Neither `run --target all` nor `--prove-codegen` validates this backend.

After the builds above, use Python 3, GNU SystemZ binutils and user-mode QEMU for the instruction checks. The second command uses GnuCOBOL with simulated responses in place of CICS, SQL and the external routine. It checks adapter decisions only.

```sh
python3 examples/zos/smoke.py target/zos
python3 examples/zos/quote_test.py target/zos/APSSETTL.obj.cpy
```

For the full set of 35 QEMU checks, generate the additional cases in a fresh directory. If you use a separate Linux test machine, transfer the directory in binary mode and run the second command there with the same test script.

```sh
python3 examples/zos/smoke.py target/zos-suite --build-only apsis
python3 examples/zos/smoke.py target/zos-suite
```

Run the optional tests below with Hercules, GnuCOBOL and Python 3 with SQLite. The posting harness uses the adapter’s SQL statements locally with simulated CICS and settlement responses. This checks control flow and failure handling without submitting a job.

```sh
python3 examples/zos/smoke.py target/zos-suite --hercules
python3 examples/zos/post_test.py target/zos-suite/APSSETTL.obj.cpy
```

For an independent ABI check, compile the supplied caller with Clang 22's SystemZ target as shown. Run the final command on Linux with the QEMU tools. The harness supplies a one-entry function descriptor table for this specific caller. It exercises two real calls above 4 GiB without performing the IBM bind or LE startup. Clang is only used for this optional reference caller.

```sh
cp target/zos-suite/APSXP64.obj.h target/zos-suite/APSXP64.h
clang -target s390x-ibm-zos -O2 -I target/zos-suite -c examples/zos/apsdrv64.c -o target/zos-suite/APSDRV64.obj
python3 examples/zos/smoke.py target/zos-suite --c-driver target/zos-suite/APSDRV64.obj
```

### Mainframe jobs

[Try the payment job in your browser](https://apsislang.org/tour/#mainframe). The WebAssembly build runs the same COBOL translator, VM and local job services as the CLI. The example uses synthetic data. Every browser run starts with a fresh catalog.

From the compiler repository root, run the [three-step deck](../examples/cobol/accounts.jcl) locally.

```sh
apsis job examples/cobol/accounts.jcl \
  --program INIT=examples/cobol/init.cbl \
  --program PAYMENT=examples/cobol/pay.cbl \
  --program CHECKBAL=examples/cobol/audit.cbl \
  --load examples/cobol/settle.cbl:closing-chf
```

| Step | What runs | Expected result |
| --- | --- | --- |
| SEED | [INIT](../examples/cobol/init.cbl) creates a keyed record for account 42 | CHF 500.00 |
| PAY | [PAYMENT](../examples/cobol/pay.cbl) reads for update, resolves a module name at runtime, rewrites the balance and inserts an SQL posting | CHF 374.50 after CHF 125.00 plus CHF 0.50 |
| AUDIT | [CHECKBAL](../examples/cobol/audit.cbl) compares the packed record and SQL result | Both equal 37,450 rappen |

All three steps should report `RC=0000`. Remove `--load` to exercise the missing-module path. PAY returns 8, its changes roll back and the deck skips AUDIT. Add `--data-encoding 1148` to exercise EBCDIC digits and program-name bytes. The browser also offers a repeated payment to exercise duplicate-key rollback.

**Execution and transaction boundaries**

- `apsis job main.cbl` lifts and executes one program. To inspect the translation first, run `apsis lift main.cbl -o main.apsis` and then `apsis job main.apsis`. Host operations require `!FS` and a VM job host. Lifting does not run them. The sample-based `--verify` option excludes host operations. Test jobs against fixtures.
- By default a catalog lives for one invocation. Add `--catalog fresh.cat` to keep records and SQL rows across invocations. Use a new path for the sample. `OPEN OUTPUT` replaces its dataset, and a previous SQL posting would cause a duplicate. The catalog is a single-writer fixture file with a sibling lock and a 64 MiB snapshot limit. It contains readable data. Use synthetic or de-identified fixtures.
- A local commit saves all pending keyed and SQL changes together. Rollback restores the last commit. An explicitly committed change survives a subsequent failure. Zero step status commits outstanding changes. A nonzero status discards them. These rules do not cover ordinary sequential files, other filesystem writes or external programs.
- Local JCL supports a named `JOB` card, one-line `EXEC PGM=`, keyed `DD DSN=` bindings and `COND=(code,op[,step])`. The comparison places the literal on the left. A true comparison against a selected previous return code **skips** the step. The runner reports each executed or skipped step and fails if any executed step returns nonzero. Bind every program with `--program NAME=file`. The runner checks bindings before execution. JOB accounting operands and DD dispositions `SHR` and `OLD` have no scheduling or allocation effects here. Procedures, continuations, in-stream data and JES scheduling require an external system.

**Supported COBOL services**

| Service | Local behavior | Boundaries |
| --- | --- | --- |
| Dynamic linkage | `CALL identifier USING … END-CALL` reads a working-storage or record `PIC X` name of up to 64 bytes. `--load module.cbl:OUTPUT` registers a translated module by program ID. A missing target can run `ON EXCEPTION MOVE 8 TO RETURN-CODE`. | Up to eight numeric inputs and a distinct final output. Pictures must match. Each call initializes working storage. Only explicitly registered modules are eligible. No native load modules or Language Environment ABI. |
| VSAM-style KSDS | `ORGANIZATION IS INDEXED ACCESS MODE IS RANDOM RECORD KEY IS key FILE STATUS IS status`. Open INPUT, OUTPUT or I-O, then READ, WRITE, REWRITE, DELETE and CLOSE. Check the two-digit numeric status after each command, including 22 for duplicate key and 23 for missing key. | One fixed, flat record with an unsigned DISPLAY key first and a separate `PIC 99` status. No direct VSAM control intervals, alternate indexes, RRDS or ESDS. |
| CICS file control | `EXEC CICS READ FILE('LEDGER') RIDFLD(id) INTO(row) UPDATE RESP(rc) END-EXEC` retrieves a flat working-storage group. REWRITE requires a prior READ UPDATE with the same key. WRITE and DELETE use RIDFLD. SYNCPOINT, SYNCPOINT ROLLBACK and final RETURN are supported. | One outstanding update per dataset. Inspect RESP for 13 (missing), 14 (duplicate) or 16 (invalid request). No CICS region, terminal maps, distributed locking or transaction routing. |
| Db2-style SQL | `EXEC SQL` with `INCLUDE SQLCA`, INSERT, SELECT INTO, UPDATE, DELETE, COMMIT or ROLLBACK. Bind numeric `:host-fields`. SELECT checks the receiving picture. Check SQLCODE after every statement, including 100 for no row and −803 for duplicate key. | Local tables have a single numeric key and one numeric value. First INSERT defines column names and scales. WHERE compares the key for equality. No arbitrary SQL, joins, cursors, NULL indicators or full SQLCA. |

**Exchange fixed-length KSDS records**

The following round trip uses a sequential unload of 11-byte logical records with a five-digit leading DISPLAY key. Use fresh output paths. Import rejects duplicate keys, incomplete records and invalid key digits. Export writes records in ascending key order. It retains packed bytes and the original ASCII or EBCDIC key encoding.

```sh
apsis ksds import DEMO.ACCOUNTS accounts.dat --catalog demo.cat --lrecl 11 --key-width 5
apsis ksds export DEMO.ACCOUNTS sorted.dat --catalog demo.cat
```

**Optional live connections**

These options can change external systems. Use an authorized test environment and inspect the original source or job deck first. The local integration tests substitute command-line clients. They do not establish interoperability with a specific IBM installation.

- `apsis job query.cbl --db2 ALIAS` connects through an installed, configured IBM Db2 CLP. Supply an existing database alias and pre-existing tables with a unique key and matching numeric scales. The adapter issues a restricted set of SQL statements using exact decimal literals. The client runs with autocommit disabled. Handle SQLCODE explicitly and return nonzero on errors that should roll back. Numeric values appear in local process arguments. Live Db2 mode excludes the local catalog and keyed record services. It does not coordinate a distributed transaction. See [IBM CLP connection behavior](https://www.ibm.com/docs/en/db2/11.5.x?topic=clp-command-line-processor-features).
- `apsis job --submit-zowe approved.jcl` sends the original file to JES through the configured [Zowe CLI](https://docs.zowe.org/stable/CLIReference_Zowe.pdf). It waits for output status. Inspect the returned job ID and spool for actual completion codes. This does not deploy translated Apsis programs. The sample deck above is intended for local execution.

For comparison with the source environment, see [IBM CICS record updates](https://www.ibm.com/docs/en/cics-ts/6.x?topic=operations-updating-records) and [Db2 SQL status codes](https://www.ibm.com/docs/en/db2-for-zos/12.0.0?topic=codes-success-warning-sql). Validate representative input, output and failure paths against the original system before migrating a workload.

### Booting a RISC-V image without a guest OS

[Example 85](https://apsislang.org/playground/#boot) embeds a tiny integer model with three token choices. It computes three scores per step, resolves ties deterministically and generates six token IDs. The constants are illustrative weights. The program needs no model file or allocator.

```sh
apsis build examples/85_boot_inference.apsis --board qemu-virt --require-proof -o apsis-virt.bin
qemu-system-riscv64 -machine virt -m 128M -nographic -bios apsis-virt.bin
```

Expect `102102` on the serial console, followed by shutdown. Alternatively, choose **Download RV64 firmware** in the playground and run the QEMU command on the downloaded file. The browser builds the current editor contents. Use the CLI for the optional source proof gate.

The board option selects `freestanding-riscv64` and packages a raw machine-mode image for [QEMU’s virt board](https://www.qemu.org/docs/master/system/riscv/virt.html). It starts at 0x80000000, parks secondary cores, enables floating point and sets a 16-byte-aligned stack. The first MiB is reserved for code, with seven MiB for a statically bounded stack. Use a parameterless `fn main() -> i64` without host I/O. The startup code writes the signed result to the UART and signals completion. The default freestanding payload still expects a loader. Physical boards require their own memory map and startup code.

### Running a pretrained transformer

[Set a prompt and download TinyStories firmware](https://apsislang.org/tour/#tinystories) or [build it from source](../firmware/tinystories/README.md). Boot the downloaded file with the following command.

```sh
qemu-system-riscv64 -machine virt -m 128M -nographic -bios tinystories-rv64.bin
```

The host encodes the prompt. Apsis executes the five transformer layers on the guest CPU, caches keys and values and chooses each new token. The 260,032-parameter model shares a 512-token context between prompt and continuation. The UART prints the generated story and then the exit value.

Use `--board qemu-virt --rom data.bin` to append up to 96 MiB of data at 0x80100000. The stack moves above this data. The guest reads the byte length with `rom_len()`, bytes with `rom_byte(i)` and little-endian float32 words with `rom_f32_as_f64(i)`. The last index counts words. Out-of-range loads return zero. The `uart_write_byte(i)` intrinsic requires `!IO`.

---

## 2. Variables, Tuples, Named & Default Arguments

```apsis
fn thrust_impulse(force: i64, duration: i64 = 10, scale: i64 = 1) -> i64 {
    return force * duration * scale
}

fn bounds(a: i64, b: i64) -> (i64, i64) {
    if a <= b { return (a, b) }
    return (b, a)
}

fn main() -> i64 with !IO {
    (lo, hi) := bounds(42, 7)
    imp := thrust_impulse(scale: 2, force: hi) // named + reordered + default duration=10
    println("Impulse:")
    println(imp + lo)
    return 0
}
```

---

## 3. Compile-Time Execution (`const fn` & `comptime`)

Pure `const fn` functions (verified effect-free with `E0314`) are evaluated at compile time by the `ApsisIR` CTFE pass and folded directly into native constants:

```apsis
const fn factorial(n: i64) -> i64 {
    if n <= 1 { return 1 }
    return n * factorial(n - 1)
}

fn main() -> i64 {
    return comptime { factorial(5) } // folded to literal 120
}
```

---

## 4. Exhaustive `match`, Guards, Or-Patterns & Ranges

```apsis
enum FlightPhase { PreLaunch, Ascent, Orbit, Reentry }

fn classify(temp: i64, phase: FlightPhase) -> i64 {
    band := match temp {
        -50..0 => 1,
        0 | 100 => 2,
        1..100 => 3,
        101..=500 => 4,
        _ => 5,
    }
    mode := match phase {
        FlightPhase.PreLaunch | FlightPhase.Orbit => 10,
        FlightPhase.Ascent | FlightPhase.Reentry => 90,
    }
    return band + mode
}
```

---

## 5. Formal Verification: Dual-Kernel `.apc` Proofs, Quantifiers, Universal Retries & Fleet Skew

Apsis ships a sound, certificate-producing deductive verification suite directly on executable `.apsis` source code:
- **Deductive Hoare Prover (`apsis prove`):** Proves `requires` / `ensures` (`E0501`), bounded `forall(lo, hi, |i| P)` & `exists(lo, hi, |i| P)` quantifiers, recursive & loop `decreases` termination (`E0512`), `@idempotent` exact-once transitions (`E0526`), and SPARK-class Absence of Runtime Errors (`E0503`–`E0524`), emitting `.apc` proof certificates checked by **two independent ~350-LOC kernels** (`prove::kernel` in Rust and `selfhost/proof_kernel.apsis` in native ARM64).
- **Universal Concurrent Retry & Fault Model Checker (`apsis model`):** Exhaustively explores multi-actor concurrent retries, RF retransmissions, cell-handover replays, and mid-flight timeouts (`@step`, `@fault`, `@replay`) across spaceflight CCSDS FARM-1, aviation/ATC CPDLC, SIL-4 rail ERTMS/ETCS, IEC 62304 medical pumps, and enterprise EFT payments.
- **Rolling-Deploy Version-Skew Analyzer (`apsis impact`):** Proves Liskov Behavioral Subtyping (`requires_old ⊢ requires_new`, `ensures_new ⊢ ensures_old`) and wire compatibility across independently deployed service fleets.

```apsis
@verified
fn sorted4_max(a: Array[i64, 4]) -> i64
    requires forall(0, 3, |i| a[i] <= a[i + 1])
    ensures |r| forall(0, 4, |k| a[k] <= r) && exists(0, 4, |k| a[k] == r)
{
    return a[3]
}
```

---

## 6. Physical Units, Reference Frames & Algebraic Effects

- **Dimensional units:** `unit m`, `unit s`, `100_m / 10_s` (incompatible dimensions rejected statically with `E0101`).
- **Coordinate frames:** `space World`, `space Body` (mismatched frames rejected statically).
- **Algebraic effects:** `fn log() with !IO { ... }` — pure functions cannot call effectful functions.
- **Constant-time secrets:** `Secret[i64]` cannot branch or leak to `!IO` (`E0406`).

---

## 7. Standard Library (64 Modules, 483 Functions)

Importable with `import std.<module>` (with optional Austral capability firewalls `allow !Pure`):
`std.units`, `std.space`, `std.math`, `std.bits`, `std.core`, `std.testing`, `std.bank`, `std.qrbill`, `std.ledger`, `std.fx`, `std.risk`, `std.security`, `std.audit`, `std.can`, `std.modbus`, `std.plc`, `std.energy`, `std.telemetry`, `std.inference`, `std.stats`, `std.interval`, `std.vec`, `std.ascii`, `std.hex`, `std.utf8`, `std.csv`, `std.decimal`, `std.text` (6.5 GB/s 64-bit SWAR scanners), `std.arena` (proved generational handles), `std.simd`, `std.nn`, `std.optim`, `std.quantum`, `std.crypto`, `std.bytes`, `std.calendar`, `std.time`, `std.io`, `std.sync`, `std.os`, `std.net`, `std.db` (zero-GC MVCC & O(1) live queries), `std.arrow`, `std.dsp`, `std.world`, `std.control`, `std.ui`, `std.chem`, `std.fin`, `std.bio`, `std.dist`, `std.orbit`, `std.safety`, `std.bpf`, `std.chain`, `std.tx`, `std.enterprise`, `std.aviation`, `std.launch`, `std.recovery`, `std.ev`, `std.robotics`, `std.rail`, `std.medical`.

[Example 77](../examples/77_booster_ev_robotics.apsis) combines byte decoding and monotonic timestamps with reusable booster maintenance, EV energy budgets and a simulated robot arm. Run its boundary tests and check the contracts with the proof kernel.

```sh
apsis test examples/77_booster_ev_robotics.apsis
apsis prove examples/77_booster_ev_robotics.apsis --strict
```

[Example 78](../examples/78_hex_utf8_stream.apsis) decodes mixed-case hex digits with `hex_byte`. Start `utf8_step` at zero and carry its result across chunks. A positive state means the character needs more bytes. A negative state signals invalid input. Call `utf8_complete` at the end to catch a truncated character.

### Reading a daily sensor log

[Example 80](../examples/80_daily_readings.apsis) reads `21,99,23` and returns the median, `23`. It combines five standard modules.

| Module | What to use |
| --- | --- |
| `std.calendar` | Use `date_valid` for Gregorian dates in years 1–9999. February 29 is valid in 2000 and invalid in 1900. |
| `std.interval` | Test whether a timestamp falls inside a window with `interval_contains`. The start is inclusive and the end exclusive, so adjacent windows never count a reading twice. |
| `std.csv` | Start `csv_step` at zero and carry its state across chunks. A separator returns zero, a record ending returns five and malformed input returns −1. Check `csv_complete` at end of input. |
| `std.decimal` | Use `decimal_pair` for two ASCII digits. For longer unsigned fields, start `decimal_u32_step` at zero, require a nonempty field and reject −1 for invalid digits or overflow. |
| `std.stats` | Use `median3_i64` for the middle reading, `mean3_i32` for a mean rounded toward zero and `spread3_i32` for the difference between maximum and minimum. |

### Selecting individual functions

Imports from the same module combine. You can call `read_le32` without importing its internal helpers. Each import's effect restrictions apply to its helpers too.

```apsis
import std.bytes.{read_le32}
import std.bytes.{read_be24, sign_extend24}
import std.time.{ticks_elapsed32}

fn main() -> i64 {
    stamp := read_le32(254, 255, 255, 255)
    if ticks_elapsed32(3, stamp) > 5 { return 0 }
    return sign_extend24(read_be24(255, 255, 254))
}
```

The clock wraps from 4,294,967,295 to zero. The sample is five ticks old and decodes to −2. [Example 79](../examples/79_selective_imports_and_telemetry.apsis) also checks half-turn ties and UTF-8 continuation counts.

For a small buffer of readings, `vec_sort` performs stable insertion sort in place. On ascending data, `vec_lower_bound` and `vec_upper_bound` give the start and exclusive end of a run of equal values. `vec_binary_search` returns the first match or −1. See [Example 54](../examples/54_fs_vec_and_neon_simd.apsis).

### Unit and package tests

[Example 82](../examples/82_unit_tests.apsis) checks a percentage at both limits, compares a floating-point sum within a tolerance and checks a string. Open the [unit test playground](https://apsislang.org/playground/#testing), choose **Run tests**, then **Inject Bug** to see a failing comparison.

```apsis
import std.testing.{assert_eq_i64, assert_near_f64}

@test
fn test_measurement() {
    assert_eq_i64(6 * 7, 42)
    assert_near_f64(0.1 + 0.2, 0.3, 0.000001)
}
```

Declare a zero-argument `@test` next to the function it checks. Inside a package, `apsis test` finds the nearest `apsis.toml`, scans `src/` and `tests/` recursively and includes the package entry file. From `tests/`, use the package name in an import. For example, `import counter` loads `src/lib.apsis` in a package named `counter`, falling back to the configured entry. Importing a file leaves its tests callable. Only the declaring file schedules them.

```sh
apsis test
apsis test apsis.toml --filter limits --json
apsis test examples/82_unit_tests.apsis
apsis test std
apsis test std.math std.testing
```

Each selected test gets a fresh VM. A failed runtime assertion, a returned `false` or a VM error fails that test. The next test still runs. Static diagnostics can reject a file before execution. Use `--filter` for a case-sensitive substring of the function name. A filter matching no tests fails. The MCP tool `apsis_test` accepts the same paths and a `filter` field.

[`std.testing`](https://apsislang.org/docs/#std.testing) offers `assert_true`, `assert_false`, `assert_eq_i64`, `assert_ne_i64`, `assert_in_range_i64`, `assert_eq_str` and `assert_near_f64`. Range endpoints and absolute tolerance are inclusive. The predicates `equal_i64`, `in_range_i64` and `approx_eq_f64` return booleans. Normal builds erase assertion statements. Use `apsis test` for runtime checks and `apsis prove` for proof obligations.

Each of the 483 library functions has a named `@test` with multiple inputs. The CLI and playground use the [same test sources](https://github.com/apsislang/apsis/tree/main/crates/apsis-ir/src/stdlib_tests). Run a suite locally or open it from the module page in the [reference](https://apsislang.org/docs/).

```sh
apsis test std.bank std.security
apsis test std.qrbill --filter qr_digit_step --json
```

### Reviewing a Swiss payment

[Example 83](../examples/83_swiss_payment.apsis) starts with CHF 500.00. A CHF 125.00 debit plus a CHF 0.50 fee leaves 37,450 rappen. Holds and reserves reduce the available balance. Only the principal counts toward this example’s daily limit. [Change the checker ID from 9 to 7](https://apsislang.org/playground/#banking) in the call to `review` in `main`. The two operators now match, so the example returns −1.

- [`std.bank`](https://apsislang.org/docs/#std.bank) checks funds, limits and independent approval. `std.ledger` checks journal totals and reconciles balances. `std.fx` quotes target minor units per million source minor units and exposes the remainder after truncation. `std.risk` checks exposure and collateral using caller-supplied limits.
- [`std.qrbill`](https://apsislang.org/docs/#std.qrbill) checks selected [SIX QR-bill fields](https://www.six-group.com/en/products-services/banking-services/payment-standardization/downloads-faq/faq.html). CHF and EUR are accepted. A QRR reference pairs a QR-IID from 30000 through 31999 with 27 digits. To check the final digit, start at zero and pass each of the first 26 digits to `qr_digit_step`. Compare `qr_check_digit` of the resulting carry to digit 27. [Run the tests](https://apsislang.org/playground/#std.qrbill) for a [published SIX example](https://www.six-group.com/dam/download/banking-services/standardization/qr-bill/ig-qr-bill-v2.3-en.pdf#page=61).
- [`std.security`](https://apsislang.org/docs/#std.security) follows the [OWASP deny-by-default principle](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html). An explicit denial wins. Test tenant membership, policy version and grant lifetime separately. `std.audit` checks event sequences, retention holds and which fields can be logged.

These helpers evaluate caller-supplied values. The application remains responsible for authentication, complete payment validation, settlement, durable logging and regulatory compliance.

### Sizing a meter batch

[Example 84](../examples/84_meter_batch.apsis) simulates an industrial gateway. [Run it](https://apsislang.org/playground/#meter) and change the batch count from 3 to 5 to exceed the frame capacity.

1. `std.plc` models an input edge and timer. `std.modbus` checks the register span and response size for a [Read Holding Registers request](https://www.modbus.org/docs/Modbus_Application_Protocol_V1_1b3.pdf#page=15).
2. `std.telemetry` counts missing samples across a 16-bit rollover. A four-byte header and three three-byte samples need 13 bytes. `std.can` selects [CAN FD length code 10](https://onlinedocs.microchip.com/oxy/GUID-8EEC42D5-8494-4492-9C61-54942C8844FE-en-US-1/GUID-CE852E97-DBB4-4862-A073-B3CDDCA2AE13.html), which carries 16 bytes.
3. `std.energy` counts five watt-hours from 9998 to 3 on a meter that wraps after 9999. At 250,000 micro-units per kWh the charge is 1,250 micro-units.

For token batches, [`std.inference`](https://apsislang.org/docs/#std.inference) checks context capacity, estimates dense key/value storage and calculates padding. [Try the boundary cases](https://apsislang.org/playground/#std.inference).

### Following a wrapping encoder

[Example 81](../examples/81_encoder_packet.apsis) reads three redundant encoder values from a simulated packet. [Try it in the playground](https://apsislang.org/playground/#encoder).

1. Use `ccsds_seq_count` to discard the two flag bits. The next sequence count after 16383 is zero.
2. Decode big-endian byte pairs with `read_be16`. The three readings are 1, 99 and 1. The whole-value majority from `tmr_vote_or` is 1.
3. Call `encoder_delta16(65534, 1)`. Moving forward three ticks crosses zero. A half-turn tie always returns −32768.

Change the last reading to 2. The three readings now disagree, so the example returns −32769, outside the range of any valid delta.

### New functions by module

The table lists selected additions across the library. See [Unit and package tests](#unit-and-package-tests) for assertion helpers. Search the [API reference](https://apsislang.org/docs/) for a signature or run `apsis context --search encoder_delta16` locally. To import a single function, write `import std.robotics.{encoder_delta16}`.

| Module | Additions |
| --- | --- |
| `std.bank` | `available_minor`, `daily_remaining_minor`, `debit_allowed`, `independent_approval` |
| `std.qrbill` | `qr_iid`, `qr_currency`, `qr_reference_shape`, `qr_digit_step`, `qr_check_digit` |
| `std.ledger` | `closing_minor`, `journal_balanced`, `reconciliation_gap`, `posting_period_open` |
| `std.fx` | `quote_valid`, `spread_ticks`, `convert_minor`, `fx_remainder` |
| `std.risk` | `exposure_fits`, `concentration_fits`, `collateral_after_haircut`, `margin_shortfall` |
| `std.security` | `access_allowed`, `tenant_matches`, `grant_active`, `policy_current` |
| `std.audit` | `audit_successor`, `audit_time_ok`, `retention_elapsed`, `log_field_allowed` |
| `std.can` | `can_id_valid`, `can_payload_valid`, `can_fd_bytes`, `can_fd_dlc` |
| `std.modbus` | `register_span_valid`, `holding_read_valid`, `register_bytes`, `holding_reply_valid` |
| `std.plc` | `rising_edge`, `falling_edge`, `reset_dominant`, `on_delay_elapsed` |
| `std.energy` | `meter_delta`, `grid_net_wh`, `interval_joules`, `tariff_micro_units` |
| `std.telemetry` | `sequence_delta16`, `dropped_samples16`, `timestamp_in_window`, `batch_fits` |
| `std.inference` | `context_remaining`, `context_fits`, `kv_bytes_per_token`, `padding_tokens` |
| `std.arena` | `arena_alloc_end` |
| `std.arrow` | `arrow_clear_valid`, `arrow_word_index` |
| `std.ascii` | `ascii_is_control`, `ascii_is_hex_digit`, `ascii_eq_ignore_case` |
| `std.aviation` | `arinc653_window_active` |
| `std.bio` | `packed_dna_bytes` |
| `std.bits` | `low_mask_u32`, `extract_u32`, `rotl32`, `rotr32` |
| `std.bpf` | `packet_range_ok` |
| `std.bytes` | `read_be_i16`, `read_le_i16` |
| `std.calendar` | `days_until_month_end` |
| `std.chain` | `lamports_spendable` |
| `std.chem` | `mass_grams`, `amount_moles` |
| `std.control` | `integral_clamped` |
| `std.core` | `abs_diff_i32`, `saturate_i32` |
| `std.crypto` | `pkcs7_padding_len` |
| `std.csv` | `csv_encoded_len` |
| `std.db` | `wal_header_kind`, `wal_record_bytes` |
| `std.decimal` | `decimal_u32_len` |
| `std.dist` | `raft_votes_needed` |
| `std.dsp` | `dc_block_step`, `moving_average4` |
| `std.enterprise` | `invoice_share` |
| `std.ev` | `charge_limit_w` |
| `std.fin` | `realized_pnl` |
| `std.hex` | `hex_encoded_len`, `hex_decoded_len` |
| `std.interval` | `gap_ticks`, `interval_covers` |
| `std.io` | `varint_first_byte`, `varint_payload`, `varint_has_more` |
| `std.launch` | `payload_margin_kg` |
| `std.math` | `floor_div_i64`, `rem_euclid_i64` |
| `std.medical` | `missing_samples` |
| `std.net` | `ipv4_header_bytes`, `ipv4_payload_bytes` |
| `std.nn` | `relu6_f64`, `hard_sigmoid_f64`, `hard_swish_f64` |
| `std.optim` | `linear_decay_lr`, `ema_weight` |
| `std.orbit` | `ccsds_apid`, `ccsds_seq_count`, `ccsds_next_seq` |
| `std.os` | `ring_free`, `ring_prev` |
| `std.quantum` | `qubit_norm_sq`, `pauli_x_expect`, `pauli_y_expect` |
| `std.rail` | `arrival_delay_s` |
| `std.recovery` | `booster_next_slot_min` |
| `std.robotics` | `encoder_delta16` |
| `std.safety` | `tmr_has_majority`, `tmr_vote_or` |
| `std.simd` | `vec4_add`, `vec4_sub`, `vec4_mul`, `vec4_dot` |
| `std.space` | `distance_sq3`, `point_in_sphere` |
| `std.stats` | `median4_i32` |
| `std.sync` | `barrier_remaining` |
| `std.text` | `json_is_space`, `json_escape_width` |
| `std.time` | `us_to_ms_ceil` |
| `std.tx` | `tx_savepoint_valid` |
| `std.ui` | `rgba_with_alpha`, `ui_center_offset` |
| `std.units` | `s_to_ms`, `m_to_km`, `kmh_to_mps`, `mps_to_kmh`, `wh_to_j`, `j_to_wh` |
| `std.utf8` | `utf8_is_scalar`, `utf8_is_boundary` |
| `std.vec` | `vec_count`, `vec_find_last`, `vec_equal` |
| `std.world` | `aabb_overlap_2d` |

---

## 8. Editor Support

- **LSP server:** `apsis lsp`
- **Formatter:** `apsis fmt`
- **VS Code extension:** see [editors/vscode/](../editors/vscode/package.json)
