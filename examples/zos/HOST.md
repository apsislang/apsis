# Apsis z/OS validation lab

These are experimental inputs for an authorized, isolated test system. The kit contains synthetic data. It has not been validated on IBM z/OS. Nothing is submitted when you download or build it.

Start with the temporary batch test. The next steps are independent. If the trial restricts custom objects, data transfer or access to a subsystem, mark that check unavailable and ask the provider. Use the site's normal job card, text transfer, compilers, libraries and resource definitions.

## 1. Binder and batch execution

Review APSTEST.jcl and transfer it as **text**. Replace the JOB card for your site. This is the only file needed for this step. It embeds the same example 88 object as binary/APSBATCH.obj in hexadecimal. IEBGENER writes a temporary REXX member. IRXJCL checks the records and converts them into a temporary FB 80 object. IEWL binds a temporary program object. RUN executes the reconciliation calculation. The job needs TSO/E REXX, temporary PDS and PDSE allocation and permission to execute a user program.

Expect MAKE, DECODE, BIND and RUN each to finish with RC 0000. Look for the record count in SYSTSPRT and APSBATCH, AMODE 31 and RMODE ANY in the binder map. A skipped step is not a pass. Inspect any IEW messages before continuing. This job does not exercise Language Environment or any database.

## 2. Language Environment

Verify SHA256SUMS locally before transfer. Use **binary** transfer for binary/*.obj to FB 80 members of USER.APSIS.OBJ, without line endings or conversion. Use **text** transfer for source and JCL. Replace USER.APSIS throughout with your test prefix. Use new member names in a private PDSE load library. The jobs under bind/ are alternatives for separate object files. Only bind/APSBATCH.jcl has a run step.

- For 31-bit COBOL, bind APSSETTL with its JCL. Put APSSETTL.cpy in the copy library as APSSETTL. Compile and run APSDRIVE.cbl with Enterprise COBOL and the load library in the search path. Expect RC 0 and a displayed closing balance of 37450 rappen.
- For LP64 C, compile apsdrv64.c as XPLINK with APSXP64.h on the include path. Store the caller object as APSDRV64. Check CEE.SCEEBND2 and CEE.SCEELIB(CELQS003) against the installation. Use bind/APSXP64.jcl to link both objects with entry CELQSTRT. Run APSDRV64 with the site's LE runtime libraries. RC 0 checks the numeric result and rejection of version 2. RC 8 indicates a result mismatch. RC 16 can indicate a failed negative test.
- Optional assembler check. Bind APSOS64 and inspect the map for AMODE 64. Use APSOS64.dsect for a separate 64-bit OS-linkage caller. A successful bind alone does not demonstrate execution.

## 3. CICS, VSAM and Db2

This step needs a CICS region with Db2 attachment, Enterprise COBOL, a private Db2 schema and permission to define a test KSDS and programs. Ask the region owner to review it. Skip it on a shared installation without these permissions.

1. Compile APSSEED into the test load library. Review seed.jcl, using a fresh cluster name only. The loader opens OUTPUT. Never restart at SEED or point it at existing data. The expected account is 00042 followed by a signed packed 50000, with an 11-byte record and five-byte key at offset zero. Install the file as APSACCT for read access.
2. Use accounts.sql in a new test schema with the same account and balance. Update the schema qualifier in apsquote.cbl to match. The read-only probe needs the accounts table, its unique index and seed row only. The postings table is optional.
3. Translate and compile APSQUOTE using the CICS and Db2 procedures for the installation, APSQUOTE and APSSETTL copybooks and NODYNAM, RENT, AMODE 31. Statically include binary/APSSETTL.obj with the CICS program and normal interface modules. Bind the Db2 package and grant the test identity read access. Install APSQUOTE.
4. Translate and compile APSCHECK with the APSQUOTE copybook. Install it as a new terminal transaction in that region. It links to APSQUOTE with 35 bytes and displays the result. It does not call APSPOST. Expect 'PASS APSQUOTE 00042 37450 RAPPEN'. Verify both stored balances remain 50000.
5. For a negative test in this isolated schema only, set the test mirror to 50001 and commit, leaving VSAM at 50000. Expect APSQUOTE status 4. Restore the synthetic mirror to 50000, commit and repeat the positive test. Status 8 indicates a file error, 12 invalid data, 16 an SQL error and 20 a routine error. A LINK failure is reported separately.

This probe checks reads. It cannot establish atomic updates or recovery. The optional writable example and its additional requirements are in the [posting guide](https://github.com/apsislang/apsis/blob/main/docs/TOUR.md#posting-through-cics-vsam-and-db2).

## Report

For each check, record PASS, FAIL or NOT RUN, the kit checksum, z/OS and compiler releases, step names and return codes, relevant binder messages and the exact synthetic results. Remove user IDs, network addresses, job accounting information and site-specific data set names. Do not send credentials, real records or full spool dumps.

[Regenerate the lab from source](https://github.com/apsislang/apsis/blob/main/docs/TOUR.md#test-on-an-ibm-host)
