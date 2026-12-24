//! Proof-Aware API Documentation Generator (`apsis doc`).
//!
//! Renders clean Markdown API documentation from verified Apsis ASTs, including
//! `!Effect` capability rows, `requires`/`ensures` contracts, `@envelope`/`@rate`
//! physical & AI bounds, `@layout` bitfield tables, and SHA-256 Merkle roots.

use crate::ast::*;
use crate::semdiff;

/// Generates a Markdown API & proof-certificate document for a parsed module.
pub fn render_module_docs(title: &str, module: &Module) -> String {
    let snap = semdiff::fingerprint_module(module);
    let mut out = String::new();
    out.push_str(&format!("# `{title}` — Apsis API & Proof Reference\n\n"));
    out.push_str(&format!(
        "> **Merkle Root (SHA-256):** `{}` ({} verified declaration(s))\n\n",
        snap.root_hash,
        snap.items.len()
    ));

    let mut units = Vec::new();
    let mut spaces = Vec::new();
    let mut consts = Vec::new();
    let mut types = Vec::new();
    let mut enums = Vec::new();
    let mut traits = Vec::new();
    let mut impls = Vec::new();
    let mut fns = Vec::new();

    if !module.attrs.is_empty() {
        out.push_str(&format!(
            "**Module Attributes:** {}\n\n",
            fmt_attrs(&module.attrs)
        ));
    }

    for item in &module.items {
        match item {
            Item::UnitDecl { name, .. } => units.push(name.as_str()),
            Item::SpaceDecl { name, .. } => spaces.push(name.as_str()),
            Item::ConstDecl {
                name, ty, value, ..
            } => consts.push((name.as_str(), ty, value)),
            Item::TypeDecl {
                attrs,
                is_distinct,
                name,
                body,
                ..
            } => types.push((attrs, *is_distinct, name.as_str(), body)),
            Item::EnumDecl { name, variants, .. } => enums.push((name.as_str(), variants)),
            Item::TraitDecl { name, methods, .. } => traits.push((name.as_str(), methods)),
            Item::ImplDecl {
                trait_name,
                target_ty,
                methods,
                ..
            } => impls.push((trait_name.as_deref(), target_ty, methods)),
            Item::FnDecl(f) => fns.push(f),
            _ => {}
        }
    }

    if !consts.is_empty() {
        out.push_str("## Constants\n\n");
        for (name, ty, val) in consts {
            out.push_str(&format!(
                "- `const {name}: {} = {}`\n",
                fmt_type(ty),
                fmt_expr_brief(val)
            ));
        }
        out.push('\n');
    }

    if !units.is_empty() || !spaces.is_empty() {
        out.push_str("## Dimensional Units & Coordinate Spaces\n\n");
        if !units.is_empty() {
            out.push_str(&format!(
                "- **SI Units:** {}\n",
                units
                    .iter()
                    .map(|u| format!("`{u}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if !spaces.is_empty() {
            out.push_str(&format!(
                "- **Coordinate Spaces:** {}\n",
                spaces
                    .iter()
                    .map(|s| format!("`{s}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        out.push('\n');
    }

    if !types.is_empty() {
        out.push_str("## Types & `@layout` Registers\n\n");
        for (attrs, is_distinct, name, body) in types {
            let distinct = if is_distinct { "distinct " } else { "" };
            out.push_str(&format!("### `{distinct}type {name}`\n\n"));
            if !attrs.is_empty() {
                out.push_str(&format!("Attributes: {}\n\n", fmt_attrs(attrs)));
            }
            match body {
                TypeDefBody::Alias(te) => {
                    out.push_str(&format!("Alias of `{}`.\n\n", fmt_type(te)));
                }
                TypeDefBody::Struct(fields) => {
                    out.push_str("| Field | Type | Bit Range |\n| :--- | :--- | :--- |\n");
                    for f in fields {
                        let bits = f
                            .bit_range
                            .map(|(lo, hi)| format!("`@{lo}..{hi}`"))
                            .unwrap_or_else(|| "—".to_string());
                        out.push_str(&format!(
                            "| `{}` | `{}` | {bits} |\n",
                            f.name,
                            fmt_type(&f.ty)
                        ));
                    }
                    out.push('\n');
                }
            }
        }
    }

    if !enums.is_empty() {
        out.push_str("## Enums\n\n");
        for (name, variants) in enums {
            let vlist = variants
                .iter()
                .map(|v| format!("`{}`", v.name))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!("- `enum {name}`: {vlist}\n"));
        }
        out.push('\n');
    }

    if !traits.is_empty() {
        out.push_str("## Traits\n\n");
        for (name, methods) in traits {
            out.push_str(&format!("- `trait {name}` ({} method(s))\n", methods.len()));
        }
        out.push('\n');
    }

    if !impls.is_empty() {
        out.push_str("## Implementations\n\n");
        for (trait_name, target_ty, methods) in impls {
            let hdr = match trait_name {
                Some(t) => format!("`impl {t} for {}`", fmt_type(target_ty)),
                None => format!("`impl {}`", fmt_type(target_ty)),
            };
            let mlist = methods
                .iter()
                .map(|m| format!("`{}`", m.name))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!("- {hdr}: {mlist}\n"));
        }
        out.push('\n');
    }

    if !fns.is_empty() {
        out.push_str("## Functions & Static Proof Obligations\n\n");
        out.push_str("| Function | Effects | Contracts | Envelopes / Attributes | Fingerprint |\n");
        out.push_str("| :--- | :--- | :---: | :--- | :--- |\n");
        for f in &fns {
            let effs = if f.effects.is_empty() {
                "pure".to_string()
            } else {
                f.effects
                    .iter()
                    .map(|e| format!("`!{e}`"))
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            let contracts = if f.requires.is_empty() && f.ensures.is_empty() {
                "—".to_string()
            } else {
                format!("{} req / {} ens", f.requires.len(), f.ensures.len())
            };
            let attrs = if f.attrs.is_empty() {
                "—".to_string()
            } else {
                fmt_attrs(&f.attrs)
            };
            let fp = snap
                .items
                .get(&format!("fn:{}", f.name))
                .map(|i| format!("`{}`", &i.full_hash[..12]))
                .unwrap_or_else(|| "—".to_string());
            let params = f
                .params
                .iter()
                .map(|p| {
                    let mode = match p.mode {
                        ParamMode::Let => "",
                        ParamMode::Mut => "mut ",
                        ParamMode::Inout => "inout ",
                        ParamMode::Take => "take ",
                    };
                    format!("{mode}{}: {}", p.name, fmt_type(&p.ty))
                })
                .collect::<Vec<_>>()
                .join(", ");
            let kw = if f.is_ghost { "ghost fn" } else { "fn" };
            let ret = f
                .ret_ty
                .as_ref()
                .map(|t| format!(" -> {}", fmt_type(t)))
                .unwrap_or_default();
            out.push_str(&format!(
                "| `{kw} {}({params}){ret}` | {effs} | {contracts} | {attrs} | {fp} |\n",
                f.name
            ));
        }
        out.push('\n');
    }

    out
}

fn fmt_attrs(attrs: &[Attribute]) -> String {
    attrs
        .iter()
        .map(|a| {
            if a.args.is_empty() {
                format!("`@{}`", a.name)
            } else {
                let args = a
                    .args
                    .iter()
                    .map(|(k, v)| match k {
                        Some(name) => format!("{name}: {}", fmt_expr_brief(v)),
                        None => fmt_expr_brief(v),
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("`@{}({args})`", a.name)
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn fmt_expr_brief(e: &Expr) -> String {
    match e {
        Expr::IntLit { value, unit, .. } => match unit {
            Some(u) => format!("{value}_{u}"),
            None => format!("{value}"),
        },
        Expr::FloatLit { value, unit, .. } => match unit {
            Some(u) => format!("{value}_{u}"),
            None => format!("{value}"),
        },
        Expr::Path { segments, .. } => segments.join("."),
        Expr::StringLit { value, .. } => format!("{value:?}"),
        Expr::BoolLit { value, .. } => format!("{value}"),
        _ => "...".to_string(),
    }
}

fn fmt_type(t: &TypeExpr) -> String {
    let mut s = String::new();
    if t.is_linear {
        s.push('~');
    }
    if t.is_dyn {
        s.push_str("dyn ");
    }
    s.push_str(&t.name);
    if !t.args.is_empty() {
        s.push('[');
        for (i, a) in t.args.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            match a {
                TypeArg::Type(inner) => s.push_str(&fmt_type(inner)),
                TypeArg::Shape(dims) => s.push_str(&format!("[{}]", dims.join(", "))),
                TypeArg::FrameTransform { from, to } => s.push_str(&format!("{from} -> {to}")),
                TypeArg::Unit(m) => {
                    let u = m
                        .iter()
                        .map(|(k, v)| {
                            if *v == 1 {
                                k.clone()
                            } else {
                                format!("{k}^{v}")
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("*");
                    s.push_str(&u);
                }
                TypeArg::ConstInt(n) => s.push_str(&format!("{n}")),
                TypeArg::KeyValue { key, .. } => s.push_str(&format!("{key}: ...")),
                TypeArg::Expr(e) => s.push_str(&fmt_expr_brief(e)),
            }
        }
        s.push(']');
    }
    if let Some((lo, hi)) = t.refinement.as_deref() {
        s.push_str(&format!(
            " in {}..={}",
            fmt_expr_brief(lo),
            fmt_expr_brief(hi)
        ));
    }
    s
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn json_str_arr(items: &[String]) -> String {
    let inner: Vec<String> = items
        .iter()
        .map(|s| format!("\"{}\"", json_esc(s)))
        .collect();
    format!("[{}]", inner.join(","))
}

fn fmt_fn_sig(f: &FnDecl) -> String {
    let mut s = String::new();
    if f.is_ghost {
        s.push_str("ghost ");
    }
    if f.attrs.iter().any(|a| a.name == "const") {
        s.push_str("const ");
    }
    s.push_str("fn ");
    s.push_str(&f.name);
    if !f.generics.is_empty() {
        let gs: Vec<String> = f
            .generics
            .iter()
            .map(|(g, b)| match b {
                Some(tr) => format!("{g}: {tr}"),
                None => g.clone(),
            })
            .collect();
        s.push('[');
        s.push_str(&gs.join(", "));
        s.push(']');
    }
    s.push('(');
    let ps: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let mode = match p.mode {
                ParamMode::Let => "",
                ParamMode::Inout => "inout ",
                ParamMode::Take => "take ",
                ParamMode::Mut => "mut ",
            };
            let def = p
                .default
                .as_ref()
                .map(|d| format!(" = {}", fmt_expr_brief(d)))
                .unwrap_or_default();
            format!("{mode}{}: {}{def}", p.name, fmt_type(&p.ty))
        })
        .collect();
    s.push_str(&ps.join(", "));
    s.push(')');
    if let Some(rt) = &f.ret_ty {
        s.push_str(" -> ");
        s.push_str(&fmt_type(rt));
    }
    if !f.effects.is_empty() {
        let effs: Vec<String> = f.effects.iter().map(|e| format!("!{e}")).collect();
        s.push_str(" with ");
        s.push_str(&effs.join(", "));
    }
    s
}

fn extract_doc_comment(src: &str, line_1based: usize) -> String {
    let lines: Vec<&str> = src.lines().collect();
    if line_1based <= 1 || lines.is_empty() {
        return String::new();
    }
    let mut idx = (line_1based - 2).min(lines.len() - 1);
    // Skip attribute lines (`@...`) immediately above the `fn` declaration.
    loop {
        let trimmed = lines[idx].trim();
        if trimmed.starts_with('@') {
            if idx == 0 {
                return String::new();
            }
            idx -= 1;
        } else {
            break;
        }
    }
    let mut doc_lines = Vec::new();
    loop {
        let trimmed = lines[idx].trim();
        if let Some(rest) = trimmed.strip_prefix("///") {
            doc_lines.push(rest.trim());
            if idx == 0 {
                break;
            }
            idx -= 1;
        } else {
            break;
        }
    }
    doc_lines.reverse();
    doc_lines.join(" ")
}

/// Generates a complete, machine-readable JSON reference index for all embedded `std.*`
/// modules (parsed live from `apsis-core`), plus built-in types, error codes, CLI, targets,
/// and compiler crates. Powers the searchable `/docs/` developer reference on `apsislang.org`.
pub fn render_std_reference_json() -> String {
    let mut mod_entries = Vec::new();
    let mut total_fns = 0usize;
    let mut total_types = 0usize;
    let mut total_consts = 0usize;
    let mut total_units = 0usize;

    for &(mod_path, category, summary) in crate::loader::STD_MODULES {
        let segs: Vec<String> = mod_path.split('.').map(str::to_string).collect();
        let Some(src) = crate::loader::builtin_std_module(&segs) else {
            continue;
        };
        let Ok(module) = crate::parse_source(src) else {
            continue;
        };
        let mut units = Vec::new();
        let mut spaces = Vec::new();
        let mut consts = Vec::new();
        let mut types = Vec::new();
        let mut fns = Vec::new();

        for item in &module.items {
            match item {
                Item::UnitDecl { name, .. } => {
                    units.push(name.clone());
                    total_units += 1;
                }
                Item::SpaceDecl { name, .. } => {
                    spaces.push(name.clone());
                }
                Item::ConstDecl {
                    name, ty, value, ..
                } => {
                    total_consts += 1;
                    consts.push(format!(
                        "{{\"name\":\"{}\",\"ty\":\"{}\",\"value\":\"{}\"}}",
                        json_esc(name),
                        json_esc(&fmt_type(ty)),
                        json_esc(&fmt_expr_brief(value))
                    ));
                }
                Item::TypeDecl {
                    is_distinct,
                    name,
                    body,
                    ..
                } => {
                    total_types += 1;
                    let detail = match body {
                        TypeDefBody::Struct(fields) => {
                            let fs: Vec<String> = fields
                                .iter()
                                .map(|fl| format!("{}: {}", fl.name, fmt_type(&fl.ty)))
                                .collect();
                            format!("{{ {} }}", fs.join(", "))
                        }
                        TypeDefBody::Alias(t) => fmt_type(t),
                    };
                    let kind = if *is_distinct {
                        "distinct type"
                    } else {
                        "type"
                    };
                    types.push(format!(
                        "{{\"name\":\"{}\",\"kind\":\"{}\",\"detail\":\"{}\"}}",
                        json_esc(name),
                        kind,
                        json_esc(&detail)
                    ));
                }
                Item::EnumDecl { name, variants, .. } => {
                    total_types += 1;
                    let vs: Vec<String> = variants.iter().map(|v| v.name.clone()).collect();
                    types.push(format!(
                        "{{\"name\":\"{}\",\"kind\":\"enum\",\"detail\":\"{}\"}}",
                        json_esc(name),
                        json_esc(&vs.join(" | "))
                    ));
                }
                Item::FnDecl(f) => {
                    total_fns += 1;
                    let sig = fmt_fn_sig(f);
                    let doc = extract_doc_comment(src, f.span.line);
                    let reqs: Vec<String> = f.requires.iter().map(fmt_expr_brief).collect();
                    let enss: Vec<String> = f.ensures.iter().map(fmt_expr_brief).collect();
                    let attrs: Vec<String> =
                        f.attrs.iter().map(|a| format!("@{}", a.name)).collect();
                    fns.push(format!(
                        "{{\"name\":\"{}\",\"sig\":\"{}\",\"doc\":\"{}\",\"effects\":{},\"requires\":{},\"ensures\":{},\"attrs\":{}}}",
                        json_esc(&f.name),
                        json_esc(&sig),
                        json_esc(&doc),
                        json_str_arr(&f.effects),
                        json_str_arr(&reqs),
                        json_str_arr(&enss),
                        json_str_arr(&attrs)
                    ));
                }
                _ => {}
            }
        }

        mod_entries.push(format!(
            "{{\"name\":\"{}\",\"category\":\"{}\",\"summary\":\"{}\",\"units\":{},\"spaces\":{},\"consts\":[{}],\"types\":[{}],\"functions\":[{}]}}",
            json_esc(mod_path),
            json_esc(category),
            json_esc(summary),
            json_str_arr(&units),
            json_str_arr(&spaces),
            consts.join(","),
            types.join(","),
            fns.join(",")
        ));
    }

    format!(
        "{{\"stats\":{{\"modules\":{},\"functions\":{},\"types\":{},\"consts\":{},\"units\":{}}},\"modules\":[{}]}}",
        mod_entries.len(),
        total_fns,
        total_types,
        total_consts,
        total_units,
        mod_entries.join(",")
    )
}

/// Looks up a standard library function by name across all embedded `std.*` modules,
/// returning `(module_path, formatted_signature, doc_comment)` for IDE hover/docs.
pub fn lookup_std_fn_doc(fn_name: &str) -> Option<(String, String, String)> {
    for &(mod_path, _, _) in crate::loader::STD_MODULES {
        let segs: Vec<String> = mod_path.split('.').map(str::to_string).collect();
        let src = crate::loader::builtin_std_module(&segs)?;
        let Ok(module) = crate::parse_source(src) else {
            continue;
        };
        for item in &module.items {
            if let Item::FnDecl(f) = item {
                if f.name == fn_name {
                    let sig = fmt_fn_sig(f);
                    let doc = extract_doc_comment(src, f.span.line);
                    return Some((mod_path.to_string(), sig, doc));
                }
            }
        }
    }
    None
}

/// Looks up any symbol (function, constant, type, enum, SI unit, or coordinate space)
/// across all embedded `std.*` modules, returning `(module_path, signature, doc_or_summary)`.
pub fn lookup_std_symbol(sym_name: &str) -> Option<(String, String, String)> {
    for &(mod_path, _, summary) in crate::loader::STD_MODULES {
        let segs: Vec<String> = mod_path.split('.').map(str::to_string).collect();
        let src = crate::loader::builtin_std_module(&segs)?;
        let Ok(module) = crate::parse_source(src) else {
            continue;
        };
        for item in &module.items {
            match item {
                Item::FnDecl(f) if f.name == sym_name => {
                    let sig = fmt_fn_sig(f);
                    let doc = extract_doc_comment(src, f.span.line);
                    return Some((
                        mod_path.to_string(),
                        sig,
                        if doc.is_empty() {
                            summary.to_string()
                        } else {
                            doc
                        },
                    ));
                }
                Item::ConstDecl { name, ty, .. } if name == sym_name => {
                    return Some((
                        mod_path.to_string(),
                        format!("const {name}: {}", fmt_type(ty)),
                        summary.to_string(),
                    ));
                }
                Item::TypeDecl {
                    is_linear,
                    is_distinct,
                    name,
                    ..
                } if name == sym_name => {
                    let prefix = if *is_linear {
                        "linear type"
                    } else if *is_distinct {
                        "distinct type"
                    } else {
                        "type"
                    };
                    return Some((
                        mod_path.to_string(),
                        format!("{prefix} {name}"),
                        summary.to_string(),
                    ));
                }
                Item::EnumDecl { name, .. } if name == sym_name => {
                    return Some((
                        mod_path.to_string(),
                        format!("enum {name}"),
                        summary.to_string(),
                    ));
                }
                Item::UnitDecl { name, .. } if name == sym_name => {
                    return Some((
                        mod_path.to_string(),
                        format!("unit {name}"),
                        summary.to_string(),
                    ));
                }
                Item::SpaceDecl { name, .. } if name == sym_name => {
                    return Some((
                        mod_path.to_string(),
                        format!("space {name}"),
                        summary.to_string(),
                    ));
                }
                _ => {}
            }
        }
    }
    None
}

/// Computes bounded Levenshtein edit distance between two identifier strings.
pub fn edit_distance(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let m = ac.len();
    let n = bc.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

/// Finds the closest identifier match within edit distance `<= 2` (or `<= 3` for longer identifiers).
pub fn closest_symbol<'a>(
    needle: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    if needle.len() < 2 {
        return None;
    }
    let max_dist = if needle.len() >= 7 { 3 } else { 2 };
    let needle_low = needle.to_ascii_lowercase();
    let mut best: Option<(usize, String)> = None;
    for cand in candidates {
        if cand == needle || cand.starts_with("__") {
            continue;
        }
        let d = edit_distance(&needle_low, &cand.to_ascii_lowercase());
        if d <= max_dist && best.as_ref().is_none_or(|(bd, _)| d < *bd) {
            best = Some((d, cand.to_string()));
        }
    }
    best.map(|(_, s)| s)
}

/// Fuzzy-searches all embedded `std.*` modules by substring or edit distance,
/// returning `(module_path, symbol_name, signature, doc_or_summary)` tuples for agents & MCP.
pub fn search_std_symbols(query: &str, limit: usize) -> Vec<(String, String, String, String)> {
    let q = query.trim().to_ascii_lowercase();
    let mut exact_or_sub = Vec::new();
    let mut fuzzy = Vec::new();

    for &(mod_path, category, summary) in crate::loader::STD_MODULES {
        let segs: Vec<String> = mod_path.split('.').map(str::to_string).collect();
        let Some(src) = crate::loader::builtin_std_module(&segs) else {
            continue;
        };
        let Ok(module) = crate::parse_source(src) else {
            continue;
        };
        if !q.is_empty()
            && (mod_path.to_ascii_lowercase().contains(&q)
                || category.to_ascii_lowercase().contains(&q)
                || summary.to_ascii_lowercase().contains(&q))
        {
            exact_or_sub.push((
                mod_path.to_string(),
                mod_path.to_string(),
                format!("import {mod_path}"),
                summary.to_string(),
            ));
        }
        for item in &module.items {
            match item {
                Item::FnDecl(f) => {
                    let sig = fmt_fn_sig(f);
                    let doc = extract_doc_comment(src, f.span.line);
                    let hay = format!("{} {} {}", f.name, sig, doc).to_ascii_lowercase();
                    if q.is_empty() || hay.contains(&q) {
                        exact_or_sub.push((
                            mod_path.to_string(),
                            f.name.clone(),
                            sig,
                            if doc.is_empty() {
                                summary.to_string()
                            } else {
                                doc
                            },
                        ));
                    } else if q.len() >= 3 && edit_distance(&q, &f.name.to_ascii_lowercase()) <= 2 {
                        fuzzy.push((
                            mod_path.to_string(),
                            f.name.clone(),
                            sig,
                            if doc.is_empty() {
                                summary.to_string()
                            } else {
                                doc
                            },
                        ));
                    }
                }
                Item::TypeDecl {
                    is_linear,
                    is_distinct,
                    name,
                    ..
                } => {
                    let prefix = if *is_linear {
                        "linear type"
                    } else if *is_distinct {
                        "distinct type"
                    } else {
                        "type"
                    };
                    if q.is_empty() || name.to_ascii_lowercase().contains(&q) {
                        exact_or_sub.push((
                            mod_path.to_string(),
                            name.clone(),
                            format!("{prefix} {name}"),
                            summary.to_string(),
                        ));
                    }
                }
                Item::ConstDecl { name, ty, .. }
                    if q.is_empty() || name.to_ascii_lowercase().contains(&q) =>
                {
                    exact_or_sub.push((
                        mod_path.to_string(),
                        name.clone(),
                        format!("const {name}: {}", fmt_type(ty)),
                        summary.to_string(),
                    ));
                }
                _ => {}
            }
        }
    }
    exact_or_sub.extend(fuzzy);
    exact_or_sub.truncate(limit.max(1));
    exact_or_sub
}

/// Renders a token-dense, LLM-optimized Apsis language, verification, stdlib, and CLI cheat-sheet
/// (`apsis context`) so coding agents can write verified `.apsis` on the first turn.
pub fn render_agent_context(include_std: bool, project_module: Option<(&str, &Module)>) -> String {
    let mut out = String::from(
        "# Apsis Agent Context Cheat-Sheet (v0.4.0 — Stage-3 Self-Hosted, Zero-GC, Zero-LLVM)\n\n\
         ## 1. Fast Agent Feedback Loop (CLI & MCP)\n\
         - Inline one-liner check/run (no temp file): `apsis run -e 'fn main() -> i64 { 21 * 2 }' --json`\n\
         - Machine-readable diagnostics + fix hints: `apsis check <file.apsis> --json`\n\
         - Auto-repair missing `std.*` imports, `inout`/`take` call modes & `ensures` clamps: `apsis repair <file.apsis> --apply`\n\
         - Unit tests: `apsis test` (package src/ and tests/), `apsis test std`, `apsis test std.math`, `apsis test --filter name --json`. Use `import std.testing.{assert_eq_i64}`.\n\
         - Run `@test` + 11-target cross-VM equivalence (`VM`/`linux-x86_64`/`windows-x86_64`/`windows-arm64`/`freestanding-x86_64`/`freestanding-arm64`/`freestanding-riscv64`/`solana-sbpf`/`ebpf`/`evm`/`zkvm-rv64`): `apsis test <path> --json && apsis verify-codegen <file.apsis> --json`\n\
         - Start stdio MCP server for Claude Code / Antigravity / Cursor / Codex: `apsis mcp`\n\n\
         ## 2. Core Syntax & Polyglot Agent Tolerance\n\
         - Canonical bindings: `x := 42`, `mut acc: i64 = 0`, `(a, b) := pair`, `[h, ..] := arr`, `{ x, y } := pt`.\n\
           (Rust/TS habits `let x = 42`, `let mut x: i64 = 0`, `pub fn`, `struct Foo { ... }`, `#[total]`, `Enum::Variant`, `use std::math`, `/* ... */`, and tail-return `{ a + b }` are also accepted and normalized by `apsis fmt`.)\n\
         - Generics use square brackets `[T]` (not `<T>`): `Option[i64]`, `Result[i64, i64]`, `Slice[i64]`, `BoundedVec[i64, 8]`, `Fin[4]`, `Fixed[32, 16]`, `Simd[i64, 4]`, `Grid[i64, 2, 3]`.\n\
         - Mutable Value Semantics (no `&`/`&mut`/`'a` lifetimes): parameters default to immutable `let`; use `inout p: T` for exclusive in-place mutation (`foo(inout x)`) and `take r: ~T` for ownership transfer (`bar(take coin)`).\n\
         - Linear resources (`~Arena`, `~Lamports`, `~Tx`, `~Qubit`, `~Budget`, `~Grant`, `linear type Foo = { ... }`): MUST be consumed exactly once (`E0301`/`E0302`); retire user linear structs with `consume_linear(take v)`.\n\
         - Epistemic & security wrappers:\n\
           - `Claim[T]` (AI/sensor output) -> `proposal.verify_or(|v| v >= 0 && v <= 100, fallback)` before `!Actuator`/`!DB`/`!Net`/`!MMIO` (`E0402`).\n\
           - `Untrusted[T]` (external input) -> `raw.sanitize(|v| v >= 0, 0)` (`E0403`).\n\
           - `Secret[T]` (constant-time crypto) -> no secret branches/indexing/`/`/`%`/`!IO` without `.declassify()` (`E0406`).\n\
         - Interactive holes for sketch-first coding:\n\
           - Expression hole: `todo()` / `todo(\"goal\")` / `?goal` emits `[E0523]` with expected type/unit/frame, type-matched in-scope locals, and enclosing `ensures` goal.\n\
           - Proof-state hole: `proof_hole()` emits `[E0518]` with live interval bounds, path facts, and postcondition goals.\n\n\
         ## 3. Formal Contracts, `@total` & Envelopes\n\
         ```apsis\n\
         @total\n\
         @envelope(wcet: 40_us, max_heap: 0_B, max_stack: 256_B, determinism: strict)\n\
         fn sum_prefix(xs: Slice[i64], n: usize) -> i64\n\
             requires { n <= length xs.now }\n\
             ensures { result.now >= 0 || result.now < 0 }\n\
         {\n\
             mut i: usize = 0\n\
             mut acc: i64 = 0\n\
             while i < n\n\
                 invariant { i <= n }\n\
                 decreases { n - i }\n\
             {\n\
                 acc += xs.at(i) // zero-bounds-check verified by `i < n <= length xs.now`!\n\
                 i += 1\n\
             }\n\
             return acc\n\
         }\n\
         ```\n\n\
         ## 4. 26 Zero-LLVM Compilation Targets (`apsis build <file> --target <t> -o <out>`)\n\
         - Experimental z/OS: `zos-s390x` (AMODE 31/64 GOFF, optional XPLINK64 leaf with `--amode 64 --xplink --entry fn`, Rust compiler only, needs the IBM binder)\n\
         - Native/Mobile/Bare-Metal CPU: `macos-arm64`, `ios-arm64`, `linux-arm64`, `android-arm64`, `freestanding-arm64`, `linux-x86_64`, `windows-x86_64`, `windows-arm64`, `freestanding-x86_64`, `linux-riscv64`, `freestanding-riscv64`\n\
         - Verifiable On-Chain & Kernel VMs (float-free `E0433` — use `i64` / `Fixed[32, 16]`): `solana-sbpf` (`.so`, 4 KB frame), `ebpf` (`.o`, 512 B stack), `evm` (`.bin` + `--emit-header` Keccak-256 `.abi.json`), `zkvm-rv64` (PolkaVM/SP1/RISC0), `wasm-contract` (Soroban/CosmWasm)\n\
         - Web/WASI, GPU, Quantum & ZK: `wasm32`, `wasip1`, `ptx`, `metal`, `spirv`, `wgsl`, `qasm3`, `qir`, `r1cs`\n",
    );

    if include_std {
        out.push_str(&format!(
            "\n## 5. Embedded Standard Library (`{} std.*` Modules)\n",
            crate::loader::STD_MODULES.len()
        ));
        for &(mod_path, category, summary) in crate::loader::STD_MODULES {
            out.push_str(&format!(
                "- `import {mod_path}` (*{category}*): {summary}\n"
            ));
        }
    }

    if let Some((label, module)) = project_module {
        out.push_str(&format!("\n## 6. Current Workspace Module (`{label}`)\n"));
        for item in &module.items {
            match item {
                Item::TypeDecl {
                    is_linear, name, ..
                } => {
                    let p = if *is_linear { "linear type" } else { "type" };
                    out.push_str(&format!("- `{p} {name}`\n"));
                }
                Item::EnumDecl { name, variants, .. } => {
                    let vs: Vec<&str> = variants.iter().map(|v| v.name.as_str()).collect();
                    out.push_str(&format!("- `enum {name} {{ {} }}`\n", vs.join(", ")));
                }
                Item::FnDecl(f) => {
                    out.push_str(&format!("- `{}`\n", fmt_fn_sig(f)));
                }
                _ => {}
            }
        }
    }

    out
}
