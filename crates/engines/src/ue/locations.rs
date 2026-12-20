//! Associate DXC's physical debug coordinates with the verified program.
//! Debug containers are never used as a substitute for the DXIL being proved.
use super::*;
use sv_dxil_frontend::{parse_dxil_container, DxilModule, DxilOp};

pub(super) fn companion(
    product: &CompiledArtifact,
    mut cmd: Command,
    input: &Path,
    dir: &Path,
) -> Result<(), EngineError> {
    let path = dir.join("locations.dxil");
    let listing = dir.join("locations.asm");
    cmd.args(["-Zi", "-Qembed_debug", "-Fo"])
        .arg(&path)
        .arg("-Fc")
        .arg(&listing)
        .arg(input);
    let result = sv_ir::subprocess::run_bounded(&mut cmd, vec![], Duration::from_secs(30), 2 << 20);
    let mapped = (|| {
        if result?.is_some_and(|o| o.status.success()) {
            let code = |p: &Path| {
                fs::read(p)
                    .ok()
                    .and_then(|b| parse_dxil_container(&b).ok())
                    .map(|m| m.bitcode)
            };
            if let Some(bytes) = code(&product.path) {
                if Some(bytes) == code(&path) {
                    record(product, &fs::read_to_string(&listing)?)?;
                }
            }
        }
        Ok(())
    })();
    for file in [path, listing] {
        if file.is_file() {
            fs::remove_file(file)?;
        }
    }
    mapped
}

fn kind(op: &DxilOp) -> Option<String> {
    match op {
        DxilOp::Call {
            dx_op_id: Some(id), ..
        } => Some(format!("dx{id}")),
        DxilOp::BinOp { opcode, is_fp, .. } => Some(
            match (*is_fp, *opcode) {
                (true, 4) => "fdiv",
                (false, 3) => "udiv",
                (false, 4) => "sdiv",
                (true, 6) => "frem",
                (false, 5) => "urem",
                (false, 6) => "srem",
                _ => return None,
            }
            .into(),
        ),
        _ => None,
    }
}

fn listed(line: &str) -> Option<(String, Option<(u32, u32)>)> {
    let op = if line.contains("@dx.op.") {
        let id = line
            .split_once("(i32 ")?
            .1
            .split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse::<u32>()
            .ok()?;
        format!("dx{id}")
    } else {
        let op = line.split_once(" = ")?.1.split_whitespace().next()?;
        if !matches!(op, "fdiv" | "udiv" | "sdiv" | "frem" | "urem" | "srem") {
            return None;
        }
        op.into()
    };
    let number = |tag: &str| {
        line.split_once(tag)?
            .1
            .split_whitespace()
            .next()?
            .parse::<u32>()
            .ok()
    };
    Some((op, number("; line:").zip(number("col:"))))
}

pub(super) fn record(product: &CompiledArtifact, dump: &str) -> Result<(), EngineError> {
    let Some(map) = &product.sourcemap else {
        return Ok(());
    };
    if !dump.contains("!dbg !") {
        return Ok(());
    }
    let Ok(module) = DxilModule::from_file(&scan::io_path(&product.path)?) else {
        return Ok(());
    };
    let mut result = BTreeMap::new();
    for func in module.functions.values() {
        let marker = format!(" @{}(", func.name);
        let mut lines = dump
            .lines()
            .skip_while(|l| !l.starts_with("define ") || !l.contains(&marker))
            .skip(1)
            .take_while(|l| !l.starts_with('}'))
            .filter_map(listed);
        let mut locations = BTreeMap::new();
        for block in &func.blocks {
            for (i, inst) in block.instructions.iter().enumerate() {
                let Some(expected) = kind(&inst.op) else {
                    continue;
                };
                let Some((actual, pos)) = lines.next() else {
                    return Ok(());
                };
                if actual != expected {
                    return Ok(());
                }
                if let Some((line, col)) = pos.filter(|p| p.0 != 0) {
                    locations.insert(format!("{}:bb{}:{i}", func.name, block.index), (line, col));
                }
            }
        }
        if lines.next().is_some() {
            return Ok(());
        }
        result.extend(locations);
    }
    let map_io = scan::io_path(map)?;
    let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&map_io)?)?;
    doc["dxil_locations"] = serde_json::to_value(result)?;
    fs::write(&map_io, serde_json::to_vec_pretty(&doc)?)?;
    Ok(())
}

#[derive(Deserialize)]
pub struct LineTable {
    final_module_sha256: String,
    entries: Vec<SourceLineMapping>,
    #[serde(default)]
    dxil_locations: BTreeMap<String, (u32, u32)>,
}

impl LineTable {
    pub fn load(
        module: &mut DxilModule,
        path: Option<&String>,
    ) -> Result<Option<Self>, EngineError> {
        let Some(p) = path else { return Ok(None) };
        let table: Self = serde_json::from_slice(&fs::read(scan::io_path(Path::new(p))?)?)?;
        if table.final_module_sha256 != module.container.container_sha256 {
            return Err(EngineError::Invalid("DXIL source map hash mismatch".into()));
        }
        for func in module.functions.values_mut() {
            for block in &mut func.blocks {
                for (i, inst) in block.instructions.iter_mut().enumerate() {
                    if let Some(&pos) = table
                        .dxil_locations
                        .get(&format!("{}:bb{}:{i}", func.name, block.index))
                    {
                        inst.debug_loc = Some(pos);
                    }
                }
            }
        }
        Ok(Some(table))
    }

    pub fn remap(&self, ir: &mut sv_ir::CoreSsaIr) {
        for loc in &mut ir.provenance_table {
            if let Some(m) = self.entries.iter().rev().find(|m| m.pp_line <= loc.line) {
                loc.file.clone_from(&m.file);
                loc.line = m.line.saturating_add(loc.line - m.pp_line);
            }
        }
    }
}
