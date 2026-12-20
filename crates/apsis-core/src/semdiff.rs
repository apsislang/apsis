//! Semantic AST hashing, structural diff (`apsis diff`), and content-addressed
//! proof snapshots (`apsis snap`).
//!
//! Unlike text-based `git diff`, semantic hashing strips source spans, comments,
//! and whitespace so formatting-only edits produce identical hashes, while changes
//! to `!Effect` rows, `requires`/`ensures` contracts, `@layout` bitfields, or
//! function signatures are flagged explicitly as interface/safety changes.

use std::collections::BTreeMap;

use crate::ast::*;
use crate::lockfile::hash_source;
use crate::sha256::{
    hex_encode, merkle_leaf, merkle_proof, merkle_root, verify_merkle_proof, MerkleStep,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItemFingerprint {
    pub kind: String,
    pub name: String,
    pub sig_hash: String,
    pub full_hash: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiffEntry {
    Added(ItemFingerprint),
    Removed(ItemFingerprint),
    BodyChanged {
        kind: String,
        name: String,
        old_hash: String,
        new_hash: String,
    },
    InterfaceChanged {
        kind: String,
        name: String,
        old_summary: String,
        new_summary: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleSnapshot {
    pub root_hash: String,
    pub items: BTreeMap<String, ItemFingerprint>,
}

/// Computes span-free semantic fingerprints and a SHA-256 Merkle root for a module.
pub fn fingerprint_module(module: &Module) -> ModuleSnapshot {
    let mut items = BTreeMap::new();
    for item in &module.items {
        if let Some(fp) = fingerprint_item(item) {
            let key = format!("{}:{}", fp.kind, fp.name);
            items.insert(key, fp);
        }
    }
    let leaves = snapshot_leaves(&items);
    ModuleSnapshot {
        root_hash: hex_encode(&merkle_root(&leaves)),
        items,
    }
}

fn snapshot_leaves(items: &BTreeMap<String, ItemFingerprint>) -> Vec<[u8; 32]> {
    items
        .iter()
        .map(|(k, fp)| merkle_leaf(format!("{k}={}", fp.full_hash).as_bytes()))
        .collect()
}

/// Generates an O(log N) Merkle inclusion proof that `key` (e.g. `"fn:control"`) belongs to `snap`.
pub fn prove_item_inclusion(
    snap: &ModuleSnapshot,
    key: &str,
) -> Option<([u8; 32], Vec<MerkleStep>)> {
    let leaves = snapshot_leaves(&snap.items);
    let idx = snap.items.keys().position(|k| k == key)?;
    let proof = merkle_proof(&leaves, idx)?;
    Some((leaves[idx], proof))
}

/// Verifies a Merkle inclusion proof against a snapshot's hex `root_hash`.
pub fn verify_item_inclusion(
    key: &str,
    full_hash: &str,
    proof: &[MerkleStep],
    expected_root_hex: &str,
) -> bool {
    if expected_root_hex.len() != 64 {
        return false;
    }
    let mut root = [0u8; 32];
    for (i, slot) in root.iter_mut().enumerate() {
        let Ok(byte) = u8::from_str_radix(&expected_root_hex[i * 2..i * 2 + 2], 16) else {
            return false;
        };
        *slot = byte;
    }
    let leaf = merkle_leaf(format!("{key}={full_hash}").as_bytes());
    verify_merkle_proof(leaf, proof, root)
}

/// Computes a semantic diff between two parsed modules.
pub fn diff_modules(old: &Module, new: &Module) -> Vec<DiffEntry> {
    let a = fingerprint_module(old);
    let b = fingerprint_module(new);
    diff_snapshots(&a, &b)
}

pub fn diff_snapshots(a: &ModuleSnapshot, b: &ModuleSnapshot) -> Vec<DiffEntry> {
    let mut out = Vec::new();
    for (key, old_fp) in &a.items {
        match b.items.get(key) {
            None => out.push(DiffEntry::Removed(old_fp.clone())),
            Some(new_fp) => {
                if old_fp.sig_hash != new_fp.sig_hash {
                    out.push(DiffEntry::InterfaceChanged {
                        kind: old_fp.kind.clone(),
                        name: old_fp.name.clone(),
                        old_summary: old_fp.summary.clone(),
                        new_summary: new_fp.summary.clone(),
                    });
                } else if old_fp.full_hash != new_fp.full_hash {
                    out.push(DiffEntry::BodyChanged {
                        kind: old_fp.kind.clone(),
                        name: old_fp.name.clone(),
                        old_hash: old_fp.full_hash.clone(),
                        new_hash: new_fp.full_hash.clone(),
                    });
                }
            }
        }
    }
    for (key, new_fp) in &b.items {
        if !a.items.contains_key(key) {
            out.push(DiffEntry::Added(new_fp.clone()));
        }
    }
    out
}

pub fn serialize_snapshot(snap: &ModuleSnapshot) -> String {
    let mut out = String::from("# apsis.snap — Content-Addressed Semantic Proof Snapshot\n");
    out.push_str(&format!("root = \"{}\"\n\n", snap.root_hash));
    for fp in snap.items.values() {
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\n",
            fp.kind, fp.name, fp.sig_hash, fp.full_hash, fp.summary
        ));
    }
    out
}

pub fn parse_snapshot(text: &str) -> ModuleSnapshot {
    let mut root_hash = String::new();
    let mut items = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(r) = line.strip_prefix("root = ") {
            root_hash = r.trim_matches('"').to_string();
            continue;
        }
        let parts: Vec<&str> = line.splitn(5, '\t').collect();
        if parts.len() == 5 {
            let fp = ItemFingerprint {
                kind: parts[0].to_string(),
                name: parts[1].to_string(),
                sig_hash: parts[2].to_string(),
                full_hash: parts[3].to_string(),
                summary: parts[4].to_string(),
            };
            items.insert(format!("{}:{}", fp.kind, fp.name), fp);
        }
    }
    ModuleSnapshot { root_hash, items }
}

fn fingerprint_item(item: &Item) -> Option<ItemFingerprint> {
    match item {
        Item::UnitDecl { name, .. } => {
            let s = format!("unit {name}");
            let h = hash_source(&s);
            Some(ItemFingerprint {
                kind: "unit".into(),
                name: name.clone(),
                sig_hash: h.clone(),
                full_hash: h,
                summary: s,
            })
        }
        Item::SpaceDecl { name, .. } => {
            let s = format!("space {name}");
            let h = hash_source(&s);
            Some(ItemFingerprint {
                kind: "space".into(),
                name: name.clone(),
                sig_hash: h.clone(),
                full_hash: h,
                summary: s,
            })
        }
        Item::TypeDecl {
            attrs,
            is_distinct,
            name,
            body,
            ..
        } => {
            let mut s = String::new();
            fmt_attrs(attrs, &mut s);
            if *is_distinct {
                s.push_str("distinct ");
            }
            s.push_str(&format!("type {name} = "));
            match body {
                TypeDefBody::Alias(t) => fmt_type(t, &mut s),
                TypeDefBody::Struct(fields) => {
                    s.push('{');
                    for f in fields {
                        s.push_str(&f.name);
                        s.push(':');
                        fmt_type(&f.ty, &mut s);
                        if let Some((lo, hi)) = f.bit_range {
                            s.push_str(&format!("@{lo}..{hi}"));
                        }
                        if let Some(d) = &f.default {
                            s.push('=');
                            fmt_expr(d, &mut s);
                        }
                        s.push(';');
                    }
                    s.push('}');
                }
            }
            let h = hash_source(&s);
            Some(ItemFingerprint {
                kind: "type".into(),
                name: name.clone(),
                sig_hash: h.clone(),
                full_hash: h,
                summary: s,
            })
        }
        Item::EnumDecl { name, variants, .. } => {
            let mut s = format!("enum {name} {{");
            for v in variants {
                s.push_str(&v.name);
                s.push('(');
                for f in &v.fields {
                    s.push_str(&f.name);
                    s.push(':');
                    fmt_type(&f.ty, &mut s);
                    s.push(',');
                }
                s.push_str(");");
            }
            s.push('}');
            let h = hash_source(&s);
            Some(ItemFingerprint {
                kind: "enum".into(),
                name: name.clone(),
                sig_hash: h.clone(),
                full_hash: h,
                summary: s,
            })
        }
        Item::FnDecl(f) => {
            let mut sig = String::new();
            fmt_attrs(&f.attrs, &mut sig);
            sig.push_str(&format!("fn {}(", f.name));
            for (i, p) in f.params.iter().enumerate() {
                if i > 0 {
                    sig.push_str(", ");
                }
                match p.mode {
                    ParamMode::Let => {}
                    ParamMode::Inout => sig.push_str("inout "),
                    ParamMode::Take => sig.push_str("take "),
                    ParamMode::Mut => sig.push_str("mut "),
                }
                sig.push_str(&p.name);
                sig.push_str(": ");
                fmt_type(&p.ty, &mut sig);
            }
            sig.push(')');
            if let Some(rt) = &f.ret_ty {
                sig.push_str(" -> ");
                fmt_type(rt, &mut sig);
            }
            if !f.effects.is_empty() {
                sig.push_str(" with ");
                for (i, e) in f.effects.iter().enumerate() {
                    if i > 0 {
                        sig.push_str(", ");
                    }
                    sig.push('!');
                    sig.push_str(e);
                }
            }
            for req in &f.requires {
                sig.push_str(" requires ");
                fmt_expr(req, &mut sig);
            }
            for ens in &f.ensures {
                sig.push_str(" ensures ");
                fmt_expr(ens, &mut sig);
            }

            let mut full = sig.clone();
            full.push_str(" {");
            for st in &f.body {
                fmt_stmt(st, &mut full);
            }
            full.push('}');

            Some(ItemFingerprint {
                kind: "fn".into(),
                name: f.name.clone(),
                sig_hash: hash_source(&sig),
                full_hash: hash_source(&full),
                summary: sig,
            })
        }
        Item::ConstDecl {
            name, ty, value, ..
        } => {
            let mut s = format!("const {name}: ");
            fmt_type(ty, &mut s);
            s.push_str(" = ");
            fmt_expr(value, &mut s);
            let h = hash_source(&s);
            Some(ItemFingerprint {
                kind: "const".into(),
                name: name.clone(),
                sig_hash: h.clone(),
                full_hash: h,
                summary: s,
            })
        }
        Item::TraitDecl { name, .. } => {
            let s = format!("trait {name}");
            let h = hash_source(&s);
            Some(ItemFingerprint {
                kind: "trait".into(),
                name: name.clone(),
                sig_hash: h.clone(),
                full_hash: h,
                summary: s,
            })
        }
        Item::ImportDecl { .. } | Item::ImplDecl { .. } => None,
    }
}

fn fmt_attrs(attrs: &[Attribute], out: &mut String) {
    for a in attrs {
        out.push('@');
        out.push_str(&a.name);
        if !a.args.is_empty() {
            out.push('(');
            for (k, v) in &a.args {
                if let Some(kn) = k {
                    out.push_str(kn);
                    out.push(':');
                }
                fmt_expr(v, out);
                out.push(',');
            }
            out.push(')');
        }
        out.push(' ');
    }
}

fn fmt_type(t: &TypeExpr, out: &mut String) {
    if t.is_linear {
        out.push('~');
    }
    if t.is_dyn {
        out.push_str("dyn ");
    }
    out.push_str(&t.name);
    if !t.args.is_empty() {
        out.push('[');
        for (i, a) in t.args.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            fmt_type_arg(a, out);
        }
        out.push(']');
    }
}

fn fmt_type_arg(a: &TypeArg, out: &mut String) {
    match a {
        TypeArg::Type(inner) => fmt_type(inner, out),
        TypeArg::FrameTransform { from, to } => {
            out.push_str(from);
            out.push_str("->");
            out.push_str(to);
        }
        TypeArg::Shape(dims) => {
            out.push('[');
            out.push_str(&dims.join(","));
            out.push(']');
        }
        TypeArg::Unit(u) => {
            for (k, exp) in u {
                out.push_str(&format!("{k}^{exp}*"));
            }
        }
        TypeArg::KeyValue { key, value } => {
            out.push_str(key);
            out.push(':');
            fmt_type_arg(value, out);
        }
        TypeArg::ConstInt(n) => out.push_str(&n.to_string()),
        TypeArg::Expr(e) => fmt_expr(e, out),
    }
}

fn fmt_stmt(st: &Stmt, out: &mut String) {
    match st {
        Stmt::Let {
            is_mut,
            is_ghost,
            name,
            ty,
            init,
            ..
        } => {
            if *is_ghost {
                out.push_str("ghost ");
            }
            if *is_mut {
                out.push_str("mut ");
            }
            out.push_str(name);
            if let Some(t) = ty {
                out.push(':');
                fmt_type(t, out);
            }
            out.push('=');
            fmt_expr(init, out);
            out.push(';');
        }
        Stmt::Assign {
            target, op, value, ..
        } => {
            out.push_str(&format!("{target}{op:?}"));
            fmt_expr(value, out);
            out.push(';');
        }
        Stmt::MultiIndexAssign {
            target,
            indices,
            op,
            value,
            ..
        } => {
            out.push_str(target);
            out.push('[');
            for (i, idx) in indices.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                fmt_expr(idx, out);
            }
            out.push_str(&format!("]{op:?}"));
            fmt_expr(value, out);
            out.push(';');
        }
        Stmt::DynamicFieldAssign {
            target,
            field_var,
            op,
            value,
            ..
        } => {
            out.push_str(&format!("{target}.({field_var}){op:?}"));
            fmt_expr(value, out);
            out.push(';');
        }
        Stmt::Expr { expr, .. } => {
            fmt_expr(expr, out);
            out.push(';');
        }
        Stmt::Defer { expr, .. } => {
            out.push_str("defer ");
            fmt_expr(expr, out);
            out.push(';');
        }
        Stmt::ErrDefer { expr, .. } => {
            out.push_str("errdefer ");
            fmt_expr(expr, out);
            out.push(';');
        }
        Stmt::OkDefer { expr, .. } => {
            out.push_str("okdefer ");
            fmt_expr(expr, out);
            out.push(';');
        }
        Stmt::StaticIf {
            cond,
            then_body,
            else_body,
            ..
        } => {
            out.push_str("static if ");
            fmt_expr(cond, out);
            out.push('{');
            for s in then_body {
                fmt_stmt(s, out);
            }
            out.push('}');
            if !else_body.is_empty() {
                out.push_str("else{");
                for s in else_body {
                    fmt_stmt(s, out);
                }
                out.push('}');
            }
        }
        Stmt::StaticFor {
            var,
            start,
            end,
            inclusive,
            enum_iter,
            fields_iter,
            body,
            ..
        } => {
            out.push_str(&format!("static for {var} in "));
            if let Some(ft) = fields_iter {
                out.push_str(&format!("fields_of({ft})"));
            } else if let Some(en) = enum_iter {
                out.push_str(en);
            } else {
                fmt_expr(start, out);
                out.push_str(if *inclusive { "..=" } else { ".." });
                fmt_expr(end, out);
            }
            out.push('{');
            for s in body {
                fmt_stmt(s, out);
            }
            out.push('}');
        }
        Stmt::Guard {
            cond, else_body, ..
        } => {
            out.push_str("guard ");
            fmt_expr(cond, out);
            out.push_str(" else {");
            for s in else_body {
                fmt_stmt(s, out);
            }
            out.push('}');
        }
        Stmt::Break { label, .. } => {
            out.push_str("break");
            if let Some(l) = label {
                out.push_str(&format!(" '{l}"));
            }
            out.push(';');
        }
        Stmt::Continue { label, .. } => {
            out.push_str("continue");
            if let Some(l) = label {
                out.push_str(&format!(" '{l}"));
            }
            out.push(';');
        }
        Stmt::Return { expr, .. } => {
            out.push_str("ret ");
            if let Some(e) = expr {
                fmt_expr(e, out);
            }
            out.push(';');
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
            ..
        } => {
            out.push_str("if(");
            fmt_expr(cond, out);
            out.push_str("){");
            for s in then_body {
                fmt_stmt(s, out);
            }
            out.push_str("}else{");
            for s in else_body {
                fmt_stmt(s, out);
            }
            out.push('}');
        }
        Stmt::While {
            cond,
            invariant,
            decreases,
            body,
            ..
        } => {
            out.push_str("while(");
            fmt_expr(cond, out);
            if let Some(inv) = invariant {
                out.push_str(" inv ");
                fmt_expr(inv, out);
            }
            if let Some(d) = decreases {
                out.push_str(" dec ");
                fmt_expr(d, out);
            }
            out.push_str("){");
            for s in body {
                fmt_stmt(s, out);
            }
            out.push('}');
        }
        Stmt::ForRange {
            var,
            start,
            end,
            inclusive,
            body,
            ..
        } => {
            out.push_str("for ");
            out.push_str(var);
            out.push_str(" in ");
            fmt_expr(start, out);
            out.push_str(if *inclusive { "..=" } else { ".." });
            fmt_expr(end, out);
            out.push('{');
            for s in body {
                fmt_stmt(s, out);
            }
            out.push('}');
        }
        Stmt::ForIn {
            var, iter, body, ..
        } => {
            out.push_str("for ");
            out.push_str(var);
            out.push_str(" in ");
            fmt_expr(iter, out);
            out.push('{');
            for s in body {
                fmt_stmt(s, out);
            }
            out.push('}');
        }
        Stmt::IndexAssign {
            target,
            index,
            op,
            value,
            ..
        } => {
            out.push_str(target);
            out.push('[');
            fmt_expr(index, out);
            out.push(']');
            out.push_str(&format!("{op:?}"));
            fmt_expr(value, out);
            out.push(';');
        }
        Stmt::Match {
            scrutinee, arms, ..
        } => {
            out.push_str("match(");
            fmt_expr(scrutinee, out);
            out.push_str("){");
            for a in arms {
                out.push_str(&format!("{:?}", a.pattern));
                if let Some(g) = &a.guard {
                    out.push_str(" if ");
                    fmt_expr(g, out);
                }
                out.push_str("=>");
                for s in &a.body {
                    fmt_stmt(s, out);
                }
            }
            out.push('}');
        }
        Stmt::GhostBlock { body, .. } => {
            out.push_str("ghost{");
            for s in body {
                fmt_stmt(s, out);
            }
            out.push('}');
        }
        Stmt::TupleLet { names, init, .. } => {
            out.push('(');
            out.push_str(&names.join(","));
            out.push_str("):=");
            fmt_expr(init, out);
            out.push(';');
        }
        Stmt::ArrayLet {
            is_mut,
            names,
            has_rest,
            init,
            ..
        } => {
            if *is_mut {
                out.push_str("mut ");
            }
            out.push('[');
            out.push_str(&names.join(","));
            if *has_rest {
                out.push_str(",..");
            }
            out.push_str("]:=");
            fmt_expr(init, out);
            out.push(';');
        }
        Stmt::BitLet {
            is_mut,
            segments,
            init,
            ..
        } => {
            if *is_mut {
                out.push_str("mut ");
            }
            out.push_str("<<");
            for (n, w, _) in segments {
                out.push_str(&format!("{n}:{w},"));
            }
            out.push_str(">>:=");
            fmt_expr(init, out);
            out.push(';');
        }
        Stmt::Calc {
            start_expr, steps, ..
        } => {
            out.push_str("calc{");
            fmt_expr(start_expr, out);
            for (op, rhs, _) in steps {
                out.push_str(&format!("{op:?}"));
                fmt_expr(rhs, out);
            }
            out.push('}');
        }
    }
}

fn fmt_expr(e: &Expr, out: &mut String) {
    match e {
        Expr::IntLit { value, unit, .. } => {
            out.push_str(&value.to_string());
            if let Some(u) = unit {
                out.push('_');
                out.push_str(u);
            }
        }
        Expr::FloatLit { value, unit, .. } => {
            out.push_str(&format!("{:016x}", value.to_bits()));
            if let Some(u) = unit {
                out.push('_');
                out.push_str(u);
            }
        }
        Expr::StringLit { prefix, value, .. } => {
            if let Some(p) = prefix {
                out.push_str(p);
            }
            out.push('"');
            out.push_str(value);
            out.push('"');
        }
        Expr::BoolLit { value, .. } => out.push_str(if *value { "true" } else { "false" }),
        Expr::ArrayLit { elements, .. } => {
            out.push('[');
            for el in elements {
                fmt_expr(el, out);
                out.push(',');
            }
            out.push(']');
        }
        Expr::Tuple { elements, .. } => {
            out.push('(');
            for el in elements {
                fmt_expr(el, out);
                out.push(',');
            }
            out.push(')');
        }
        Expr::InferredVariant {
            variant, payload, ..
        } => {
            out.push('.');
            out.push_str(variant);
            if let Some(p) = payload {
                out.push('(');
                fmt_expr(p, out);
                out.push(')');
            }
        }
        Expr::Path { segments, .. } => out.push_str(&segments.join(".")),
        Expr::Block { stmts, .. } => {
            out.push('{');
            for s in stmts {
                fmt_stmt(s, out);
            }
            out.push('}');
        }
        Expr::StructInit {
            path, fields, base, ..
        } => {
            out.push_str(&path.join("."));
            out.push('{');
            if let Some(b) = base {
                out.push_str("..");
                fmt_expr(b, out);
                out.push(',');
            }
            for (k, v) in fields {
                out.push_str(k);
                out.push(':');
                fmt_expr(v, out);
                out.push(',');
            }
            out.push('}');
        }
        Expr::EnumArrayLit { entries, .. } => {
            out.push('[');
            for (k, v, _) in entries {
                out.push_str(&k.join("."));
                out.push(':');
                fmt_expr(v, out);
                out.push(',');
            }
            out.push(']');
        }
        Expr::BitPack { segments, .. } => {
            out.push_str("<<");
            for (v, w, _) in segments {
                fmt_expr(v, out);
                out.push_str(&format!(":{w},"));
            }
            out.push_str(">>");
        }
        Expr::FieldAccess {
            receiver, field, ..
        } => {
            fmt_expr(receiver, out);
            out.push('.');
            out.push_str(field);
        }
        Expr::Index {
            receiver, index, ..
        } => {
            fmt_expr(receiver, out);
            out.push('[');
            fmt_expr(index, out);
            out.push(']');
        }
        Expr::UnaryNeg { inner, .. } => {
            out.push_str("(-");
            fmt_expr(inner, out);
            out.push(')');
        }
        Expr::UnaryNot { inner, .. } => {
            out.push_str("(!");
            fmt_expr(inner, out);
            out.push(')');
        }
        Expr::Try { inner, .. } => {
            fmt_expr(inner, out);
            out.push('?');
        }
        Expr::OrElse { expr, fallback, .. } => {
            fmt_expr(expr, out);
            out.push_str(" or { ");
            for s in fallback {
                fmt_stmt(s, out);
                out.push_str("; ");
            }
            out.push('}');
        }
        Expr::EmbedFile { path, .. } => {
            out.push_str(&format!("@embed_file({path:?})"));
        }
        Expr::IndexDollar { .. } => {
            out.push('$');
        }
        Expr::CharLit { value, .. } => {
            out.push_str(&format!("char({value})"));
        }
        Expr::DynamicField {
            receiver,
            field_var,
            ..
        } => {
            fmt_expr(receiver, out);
            out.push_str(&format!(".({field_var})"));
        }
        Expr::MultiIndex {
            receiver, indices, ..
        } => {
            fmt_expr(receiver, out);
            out.push('[');
            for (i, idx) in indices.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                fmt_expr(idx, out);
            }
            out.push(']');
        }
        Expr::Slice {
            receiver,
            start,
            end,
            inclusive,
            ..
        } => {
            fmt_expr(receiver, out);
            out.push('[');
            fmt_expr(start, out);
            out.push_str(if *inclusive { "..=" } else { ".." });
            fmt_expr(end, out);
            out.push(']');
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            out.push('(');
            fmt_expr(lhs, out);
            out.push_str(&format!(" {op:?} "));
            fmt_expr(rhs, out);
            out.push(')');
        }
        Expr::Call { callee, args, .. } => {
            fmt_expr(callee, out);
            out.push('(');
            for a in args {
                out.push_str(&format!("{:?}:", a.mode));
                fmt_expr(&a.expr, out);
                out.push(',');
            }
            out.push(')');
        }
        Expr::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            fmt_expr(receiver, out);
            out.push('.');
            out.push_str(method);
            out.push('(');
            for a in args {
                out.push_str(&format!("{:?}:", a.mode));
                fmt_expr(&a.expr, out);
                out.push(',');
            }
            out.push(')');
        }
        Expr::Closure { params, body, .. } => {
            out.push('|');
            out.push_str(&params.join(","));
            out.push('|');
            fmt_expr(body, out);
        }
        Expr::IfExpr {
            cond,
            then_expr,
            else_expr,
            ..
        } => {
            out.push_str("if(");
            fmt_expr(cond, out);
            out.push_str("){");
            fmt_expr(then_expr, out);
            out.push_str("}else{");
            fmt_expr(else_expr, out);
            out.push('}');
        }
        Expr::MatchExpr {
            scrutinee, arms, ..
        } => {
            out.push_str("match(");
            fmt_expr(scrutinee, out);
            out.push_str("){");
            for arm in arms {
                fn fmt_pat(pat: &Pattern, out: &mut String) {
                    match pat {
                        Pattern::Wildcard(_) => out.push('_'),
                        Pattern::Ident(s, _) => out.push_str(s),
                        Pattern::IntLit(v, _) => out.push_str(&v.to_string()),
                        Pattern::Range {
                            start,
                            end,
                            inclusive,
                            ..
                        } => {
                            out.push_str(&start.to_string());
                            out.push_str(if *inclusive { "..=" } else { ".." });
                            out.push_str(&end.to_string());
                        }
                        Pattern::Or(alts, _) => {
                            for (i, a) in alts.iter().enumerate() {
                                if i > 0 {
                                    out.push('|');
                                }
                                fmt_pat(a, out);
                            }
                        }
                        Pattern::Variant { path, bindings, .. } => {
                            out.push_str(&path.join("."));
                            if !bindings.is_empty() {
                                out.push('{');
                                out.push_str(&bindings.join(","));
                                out.push('}');
                            }
                        }
                        Pattern::BitString { segments, .. } => {
                            out.push_str("<<");
                            for seg in segments {
                                out.push_str(&format!("{:?}:{},", seg.kind, seg.width));
                            }
                            out.push_str(">>");
                        }
                    }
                }
                fmt_pat(&arm.pattern, out);
                if let Some(g) = &arm.guard {
                    out.push_str(" if ");
                    fmt_expr(g, out);
                }
                out.push_str("=>{");
                for st in &arm.body {
                    fmt_stmt(st, out);
                }
                out.push('}');
            }
            out.push('}');
        }
        Expr::Handle {
            expr,
            arms,
            handler,
            ..
        } => {
            out.push_str("handle(");
            fmt_expr(expr, out);
            out.push_str(")with{");
            for arm in arms {
                out.push('!');
                out.push_str(&arm.effect);
                if let Some(op) = &arm.op {
                    out.push('.');
                    out.push_str(op);
                }
                out.push('(');
                out.push_str(&arm.params.join(","));
                out.push_str(")=>");
                fmt_expr(&arm.body, out);
                out.push(',');
            }
            if let Some(h) = handler {
                fmt_expr(h, out);
            }
            out.push('}');
        }
    }
}
