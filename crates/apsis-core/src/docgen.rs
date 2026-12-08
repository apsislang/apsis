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
        out.push_str(&format!("**Module Attributes:** {}\n\n", fmt_attrs(&module.attrs)));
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
                        out.push_str(&format!("| `{}` | `{}` | {bits} |\n", f.name, fmt_type(&f.ty)));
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
                        .map(|(k, v)| if *v == 1 { k.clone() } else { format!("{k}^{v}") })
                        .collect::<Vec<_>>()
                        .join("*");
                    s.push_str(&u);
                }
                TypeArg::ConstInt(n) => s.push_str(&format!("{n}")),
                TypeArg::KeyValue { key, .. } => s.push_str(&format!("{key}: ...")),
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
