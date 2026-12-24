//! Shared VM job runner. External database adapters are provided by the CLI.
mod catalog;
mod host;
pub mod jcl;
use crate::{lower_module, IrModule, Timeline, Val, Vm};
use apsis_core::cobol::{Encoding, LiftedCobol};
pub use catalog::{Catalog, Table};
pub use host::Host;
use host::Module;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, String>;
fn err(e: impl ToString) -> String {
    e.to_string()
}

pub trait Database {
    fn finish(&self, commit: bool) -> Result<()>;
    fn query(&self, verb: &str, spec: &str, data: &mut [i64], key: i64, value: i64) -> Result<i64>;
}

pub fn compile(source: &str) -> Result<IrModule> {
    let (ast, _) = apsis_core::check_source(source).map_err(|ds| ds[0].message.clone())?;
    let ir = lower_module(&ast);
    if let Some(e) = ir.lowering_errors.first() {
        return Err(e.clone());
    }
    if ir.find_fn("main").is_none_or(|f| !f.params.is_empty()) {
        return Err("job program requires a parameterless main".into());
    }
    Ok(ir)
}
impl Host {
    pub fn register(&mut self, id: String, sig: String, module: LiftedCobol) -> Result<()> {
        let (ast, _) =
            apsis_core::check_source(&module.source).map_err(|ds| ds[0].message.clone())?;
        let m = Module {
            sig,
            entry: module.name,
            ir: lower_module(&ast),
        };
        if self.modules.insert(id.clone(), m).is_some() {
            return Err(format!("duplicate dynamic module {id}"));
        }
        Ok(())
    }
}

pub fn execute(
    host: &mut Host,
    steps: Vec<jcl::Step>,
    compiled: &BTreeMap<String, IrModule>,
    mut report: impl FnMut(&str),
) -> Result<i64> {
    let mut prior = BTreeMap::new();
    for step in steps {
        let name = if step.name.is_empty() {
            "MAIN"
        } else {
            &step.name
        };
        if step.skip(&prior) {
            report(&format!("{name} SKIPPED"));
            continue;
        }
        let pgm = if step.program.is_empty() {
            "MAIN"
        } else {
            &step.program
        };
        host.dd = step.dd;
        host.updates.clear();
        let mut vm = Vm::new(
            compiled.get(pgm).ok_or("unbound program")?,
            Timeline::new_live(),
        );
        vm.job = Some(&mut *host);
        let (Val::Int(rc), _) = vm.call_fn("main", vec![])? else {
            return Err("step must return i64".into());
        };
        for msg in &vm.timeline.stdout_log {
            report(msg)
        }
        drop(vm);
        if !host.opened.is_empty() {
            return Err(format!("{name}: missing CLOSE"));
        }
        if !(0..=4095).contains(&rc) {
            return Err(format!("{name}: abnormal return {rc}"));
        }
        host.finish(rc == 0)?;
        report(&format!("{name} PGM={pgm} RC={rc:04}"));
        prior.insert(name.to_string(), rc);
    }
    let max = prior.values().max().copied().unwrap_or_default();
    Ok(max)
}
