use super::*;
mod includes;
mod locations;
pub use includes::CompileOptions;
use includes::{expanded, translation, valid_define};
pub use locations::LineTable;
use std::{
    fs,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

fn needs_short_path(path: &Path) -> bool {
    cfg!(windows)
        && (path.as_os_str().len() >= 220
            || !path.as_os_str().is_ascii()
            || path.to_string_lossy().starts_with(r"\\?\"))
}

/// A private directory per invocation. Never reuse an existing directory,
/// including one left by a previous process with the same PID.
struct DxcStage(PathBuf);

impl DxcStage {
    fn for_paths(paths: &[&Path]) -> Result<Option<Self>, EngineError> {
        if !paths.iter().any(|p| needs_short_path(p)) {
            return Ok(None);
        }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir();
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = root.join(format!("sv-dxc-{}-{id}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Some(Self(dir))),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }

    fn input(&self, source: &Path, name: &str) -> Result<PathBuf, EngineError> {
        let path = self.0.join(name);
        // Preserve bytes (including BOM and #line), but not read-only attributes.
        fs::write(&path, fs::read(scan::io_path(source)?)?)?;
        Ok(path)
    }
}

impl Drop for DxcStage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub struct UnrealAdapter;
pub fn spirv_dxc(tools: &sv_ir::ResolvedToolchain) -> Option<PathBuf> {
    std::env::var_os("SV_SPIRV_DXC_BIN")
        .or_else(|| std::env::var_os("SV_DXC_BIN"))
        .map(PathBuf::from)
        .or_else(|| sv_ir::profile::cached_tool("dxc/bin/x64/dxc.exe"))
        .or_else(|| tools.dxc_bin.clone())
}

impl EngineAdapter for UnrealAdapter {
    fn info(&self) -> EngineAdapterInfo {
        EngineAdapterInfo {
            kind: EngineKind::Unreal,
            name: "Unreal Engine 5.x",
            support: SupportLevel::Full,
            frontends: generic::ALL,
            default_profile: Some("profiles/ue5-default.json"),
        }
    }
    fn default_domain_contract_paths(&self, root: &Path) -> Vec<PathBuf> {
        vec![root.join("engines/ue/contracts/ue_view_uniforms_domain.json")]
    }
    fn compile_if_needed(
        &self,
        e: &ShaderDumpEntry,
        ctx: &CompileContext,
    ) -> Result<CompiledArtifact, EngineError> {
        if e.artifact_kind != ShaderArtifactKind::HlslSource {
            let mut product = generic::GenericAdapter.compile_if_needed(e, ctx)?;
            // Metadata-only inspection of precompiled DXIL. A source compiler
            // override may point at a disabled or custom build wrapper.
            let inspector = ctx
                .tools
                .dxil_dll
                .as_ref()
                .map(|p| p.with_file_name("dxc.exe"))
                .filter(|p| p.is_file());
            if let (ShaderArtifactKind::Dxil, Some(dxc)) = (
                product.kind,
                inspector.as_ref().or(ctx.tools.dxc_bin.as_ref()),
            ) {
                // The external validator will reopen the original binary.
                product.path = scan::io_path(&product.path)?.into_owned();
                let dump = disassemble(dxc, &product.path)?;
                reflect_uniforms(&dump, &mut product);
                locations::record(&product, &dump)?;
            }
            return Ok(product);
        }
        let source = e
            .source_path
            .as_deref()
            .ok_or_else(|| EngineError::Invalid("missing UE source".into()))?;
        let model = e.shader_model.as_deref().ok_or_else(|| {
            EngineError::Invalid(format!("no shader stage for {}", source.display()))
        })?;
        validate_entry(e)?;
        let spirv = ctx.spirv || e.platform.to_ascii_uppercase().contains("VULKAN");
        let spirv_dxc = spirv_dxc(&ctx.tools).filter(|_| spirv);
        let dxc = spirv_dxc
            .as_ref()
            .or(ctx.tools.dxc_bin.as_ref())
            .ok_or_else(|| EngineError::Compile("set SV_DXC_BIN to dxc.exe".into()))?;
        let dir = &ctx.out_dir;
        fs::create_dir_all(scan::io_path(dir)?)?;
        let output = dir.join(if spirv { "shader.spv" } else { "shader.dxil" });
        let stage = DxcStage::for_paths(&[source, &output, &dir.join("translation.hlsl")])?;
        let work = stage.as_ref().map_or(dir, |s| &s.0);
        let target = if stage.is_some() {
            work.join(if spirv { "out.spv" } else { "out.dxil" })
        } else {
            output.clone()
        };
        let mut cmd = Command::new(dxc);
        if !e.dxc_flags.iter().any(|f| f == "-HV") {
            cmd.args(["-HV", "2018"]);
        }
        if e.stage != ShaderStage::Lib {
            cmd.args(["-E", &e.entry_point]);
        } else if !e.exports.is_empty() {
            cmd.arg("-exports").arg(e.exports.join(";"));
        }
        cmd.args(&e.dxc_flags).args(["-nologo", "-T", model]);
        if let Some(parent) = source.parent().filter(|p| !needs_short_path(p)) {
            cmd.arg("-I").arg(parent);
        }
        if let Some(root) = &ctx.engine_root {
            let shaders = root.join("Engine/Shaders");
            if !shaders.is_dir() {
                return Err(EngineError::Invalid(format!(
                    "missing {}",
                    shaders.display()
                )));
            }
            cmd.arg("-I").arg(&shaders).arg("-I").arg(root);
        }
        for path in ctx.ue.virtual_mounts.values().chain(&ctx.ue.extra_includes) {
            cmd.arg("-I").arg(path);
        }
        for tag in e.variant_tags.iter().chain(&ctx.ue.extra_defines) {
            cmd.arg(format!("-D{tag}"));
        }
        if !e.preprocessed {
            for (key, stage) in [
                ("COMPUTESHADER", ShaderStage::Cs),
                ("PIXELSHADER", ShaderStage::Ps),
                ("VERTEXSHADER", ShaderStage::Vs),
            ] {
                if !e
                    .variant_tags
                    .iter()
                    .chain(&ctx.ue.extra_defines)
                    .any(|s| s.split('=').next() == Some(key))
                {
                    cmd.arg(format!("-D{key}={}", u8::from(e.stage == stage)));
                }
            }
        }
        if spirv {
            cmd.args(["-spirv", "-fspv-debug=line", "-fspv-debug=file"]);
        }
        // Expanded UE dumps already contain their own #line directives.
        let wrapper = work.join("translation.hlsl");
        let input = if e.preprocessed {
            match &stage {
                Some(s) => s.input(source, "in.usf")?,
                None => source.to_owned(),
            }
        } else {
            let text = fs::read_to_string(scan::io_path(source)?)?;
            // Resolve relative includes against the real source. Rewritten
            // private headers must be short enough for DXC as well.
            let mut local = ctx.clone();
            local.out_dir.clone_from(work);
            fs::write(&wrapper, translation(source, &text, &local)?)?;
            wrapper.clone()
        };
        let mut debug = Command::new(dxc);
        debug.args(cmd.get_args());
        cmd.arg("-Fo").arg(&target).arg(&input);
        let result =
            sv_ir::subprocess::run_bounded(&mut cmd, vec![], Duration::from_secs(120), 2 << 20);
        if !e.preprocessed {
            fs::remove_file(&wrapper)?;
        }
        let result = result?.ok_or_else(|| EngineError::Compile("DXC timeout".into()))?;
        if !result.status.success() {
            return Err(EngineError::Compile(format!(
                "{}: {}{}",
                source.display(),
                String::from_utf8_lossy(&result.stderr),
                String::from_utf8_lossy(&result.stdout)
            )));
        }
        let mut compiled = scan::artifact(
            e,
            ctx,
            if spirv {
                ShaderArtifactKind::Spirv
            } else {
                ShaderArtifactKind::Dxil
            },
            target,
        )?;
        if !spirv {
            reflect_uniforms(&disassemble(dxc, &compiled.path)?, &mut compiled);
            if e.preprocessed && compiled.sourcemap.is_some() {
                locations::companion(&compiled, debug, &input, work)?;
            }
        }
        if stage.is_some() {
            let dest = scan::io_path(&output)?;
            fs::copy(&compiled.path, &dest)?;
            compiled.path = dest.into_owned();
        }
        Ok(compiled)
    }
}

// Only bind explicitly reflected float fields. Respect register packing and spaces.
fn disassemble(dxc: &Path, path: &Path) -> Result<String, EngineError> {
    // This also handles precompiled binaries discovered in a deep dump.
    let stage = DxcStage::for_paths(&[path])?;
    let mut cmd = Command::new(dxc);
    cmd.arg("-dumpbin").arg(match &stage {
        Some(s) => s.input(path, "in.dxil")?,
        None => path.to_owned(),
    });
    let output =
        sv_ir::subprocess::run_bounded(&mut cmd, vec![], Duration::from_secs(30), 32 << 20)?
            .ok_or_else(|| EngineError::Compile("DXC reflection timeout".into()))?;
    if !output.status.success() {
        return Err(EngineError::Compile("DXC reflection failed".into()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// A single scalar word, retaining the whole declared type for shape checking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniformField {
    pub buffer: String,
    pub name: String,
    pub ty: String,
    pub word: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Alignment {
    pub matched: BTreeMap<String, [String; 3]>,
    pub unaligned_old: usize,
    pub unaligned_new: usize,
}

impl Alignment {
    pub fn from_fields(old: &[UniformField], new: &[UniformField]) -> Self {
        fn unique(fields: &[UniformField]) -> BTreeMap<&str, &UniformField> {
            let mut names = BTreeMap::new();
            let mut words = BTreeMap::new();
            for f in fields {
                *names.entry(&f.name).or_insert(0) += 1;
                *words.entry(&f.word).or_insert(0) += 1;
            }
            fields
                .iter()
                .filter(|f| names[&f.name] == 1 && words[&f.word] == 1)
                .map(|f| (f.name.as_str(), f))
                .collect()
        }
        let right = unique(new);
        let mut matched = BTreeMap::new();
        for (name, a) in unique(old) {
            if let Some(b) = right.get(name) {
                if a.buffer == b.buffer && a.ty == b.ty {
                    matched.insert(
                        format!("{}.{}", a.buffer, name),
                        [a.ty.clone(), a.word.clone(), format!("rhs_{}", b.word)],
                    );
                }
            }
        }
        Self {
            unaligned_old: old.len() - matched.len(),
            unaligned_new: new.len() - matched.len(),
            matched,
        }
    }
}

fn fields(dump: &str) -> Vec<UniformField> {
    let mut members = vec![];
    let mut bindings = BTreeMap::new();
    let mut buffer = None;
    let mut depth = 0usize;
    let mut nested = Vec::new();
    for s in dump
        .lines()
        .filter_map(|s| s.strip_prefix(';'))
        .map(str::trim)
    {
        if let Some(name) = s.strip_prefix("cbuffer ") {
            nested.clear();
            buffer = Some(name);
            depth = 0;
            continue;
        }
        if s.starts_with('{') {
            depth += 1;
            continue;
        }
        if s.starts_with('}') {
            if depth == 3 {
                // UE may insert a single wrapper with the same instance name
                // as the buffer. DXC emits its name and offset only at the
                // closing brace. Never flatten arrays or offset subobjects.
                let instance = s
                    .split_whitespace()
                    .nth(1)
                    .and_then(|n| n.strip_suffix(';'));
                let origin = s.split_once("Offset:").map(|(_, offset)| offset.trim());
                if instance.is_some() && instance == buffer && origin == Some("0") {
                    members.append(&mut nested);
                }
                nested.clear();
            }
            depth = depth.saturating_sub(1);
            if depth == 0 {
                buffer = None;
            }
            continue;
        }
        let mut words = s.split_whitespace();
        let (Some(a), Some(b)) = (words.next(), words.next()) else {
            continue;
        };
        if b == "cbuffer" {
            // Only single descriptors with an unambiguous reflected register.
            let Some((spec, "1")) = words.find_map(|t| t.strip_prefix("cb")).zip(words.next())
            else {
                continue;
            };
            let (slot, space) = spec.split_once(",space").unwrap_or((spec, "0"));
            if let (Ok(slot), Ok(space)) = (slot.parse::<u32>(), space.parse::<u32>()) {
                bindings
                    .entry(a)
                    .and_modify(|v| *v = None)
                    .or_insert(Some((slot, space)));
            }
            continue;
        }
        let Some(cb) = buffer.filter(|_| matches!(depth, 2 | 3)) else {
            continue;
        };
        let Some(suffix) = ["float", "uint", "int"]
            .iter()
            .find_map(|base| a.strip_prefix(base))
        else {
            continue;
        };
        let width = match suffix {
            "" => 1,
            "2" => 2,
            "3" => 3,
            "4" => 4,
            _ => continue,
        };
        let field = b.trim_end_matches(';');
        if !b.ends_with(';') || !identifier(field) {
            continue;
        }
        let Some(offset) = s
            .split_once("Offset:")
            .and_then(|(_, n)| n.trim().parse::<u32>().ok())
        else {
            continue;
        };
        if offset % 4 == 0 && offset / 4 % 4 + width <= 4 {
            let target = if depth == 3 {
                &mut nested
            } else {
                &mut members
            };
            target.push((cb, field, a, offset / 4, width, depth == 3));
        }
    }
    let mut result = Vec::new();
    for (cb, name, ty, word, width, wrapped) in members {
        if let Some(Some((slot, space))) = bindings.get(cb) {
            for (i, axis) in "xyzw".chars().take(width as usize).enumerate() {
                let name = if width == 1 {
                    name.to_owned()
                } else {
                    format!("{name}.{axis}")
                };
                result.push(UniformField {
                    buffer: if wrapped {
                        format!("{cb}.{cb}")
                    } else {
                        cb.to_owned()
                    },
                    name,
                    ty: ty.to_owned(),
                    word: format!("ubo_s{space}_b{slot}_{}_f{}", word / 4, word % 4 + i as u32),
                });
            }
        }
    }
    result
}

fn reflect_uniforms(dump: &str, product: &mut CompiledArtifact) {
    product.reflected_fields = fields(dump);
    let mut names = BTreeMap::new();
    // Preserve the existing flat domain namespace. Only the comparison
    // table can distinguish nested and top-level declarations.
    for f in product
        .reflected_fields
        .iter()
        .filter(|f| !f.buffer.contains('.'))
    {
        *names.entry(&f.name).or_insert(0) += 1;
    }
    product.uniform_bindings = product
        .reflected_fields
        .iter()
        .filter(|f| !f.buffer.contains('.') && names[&f.name] == 1 && f.ty.starts_with("float"))
        .map(|f| (f.name.clone(), f.word.clone()))
        .collect();
}

fn normalized(part: &str) -> &str {
    match part.rsplit_once('_') {
        Some((name, hash))
            if matches!(hash.len(), 16 | 32 | 40 | 64)
                && hash.bytes().all(|c| c.is_ascii_hexdigit()) =>
        {
            name
        }
        _ => part,
    }
}
pub(crate) fn identity(root: &Path, rel: &Path) -> (String, String) {
    let mut parts = Vec::new();
    let mut platform = String::new();
    let without_ext = rel.with_extension("");
    let mut prefix = true;
    for part in root
        .iter()
        .rev()
        .find(|n| {
            let upper = n.to_string_lossy().to_ascii_uppercase();
            ["PCD3D_", "SF_", "GLSL_", "WEBGPU"]
                .iter()
                .any(|s| upper.starts_with(s))
        })
        .into_iter()
        .chain(without_ext.iter())
    {
        let part = part.to_string_lossy();
        let upper = part.to_ascii_uppercase();
        if ["PCD3D_", "SF_", "GLSL_", "WEBGPU"]
            .iter()
            .any(|s| upper.starts_with(s))
        {
            platform = upper;
            parts.clear();
            prefix = false;
        } else if prefix && part.eq_ignore_ascii_case("ShaderDebugInfo") {
            parts.clear()
        } else {
            parts.push(normalized(&part).to_string())
        }
    }
    (parts.join("/"), platform)
}

// Parse data only. Never execute any supplied script, response file or output flag.
fn words(line: &str) -> Result<Vec<String>, EngineError> {
    let mut words = vec![];
    let mut word = String::new();
    let mut quoted = false;
    for ch in line.chars() {
        if ch == '"' {
            quoted = !quoted
        } else if ch.is_whitespace() && !quoted {
            if !word.is_empty() {
                words.push(std::mem::take(&mut word))
            }
        } else {
            word.push(ch)
        }
    }
    if !word.is_empty() {
        words.push(word)
    }
    if quoted {
        return Err(EngineError::Invalid("unterminated DXC argument".into()));
    }
    Ok(words)
}
pub(crate) fn output_hash(
    path: &Path,
    manifest: Option<String>,
) -> Result<Option<String>, EngineError> {
    let sidecar = path.with_file_name("OutputHash.txt");
    let io = scan::io_path(&sidecar)?;
    let disk = if io.is_file() && !io.is_symlink() {
        Some(
            fs::read_to_string(&io)?
                .trim_start_matches('\u{feff}')
                .trim()
                .to_owned(),
        )
    } else {
        None
    };
    if manifest
        .as_ref()
        .zip(disk.as_ref())
        .is_some_and(|(a, b)| !a.eq_ignore_ascii_case(b))
    {
        return Err(EngineError::Invalid("manifest OutputHash mismatch".into()));
    }
    let digest = manifest.or(disk);
    if digest
        .as_ref()
        .is_some_and(|s| s.is_empty() || s.len() > 128 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err(EngineError::Invalid(format!(
            "invalid OutputHash for {}",
            path.display()
        )));
    }
    Ok(digest)
}

fn identifier(name: &str) -> bool {
    name.starts_with(|c: char| c == '_' || c.is_ascii_alphabetic())
        && name.bytes().all(|b| b == b'_' || b.is_ascii_alphanumeric())
}

fn valid_model(s: &str) -> bool {
    ShaderStage::frontier_model(s).is_some()
        || matches!(
            s.as_bytes(),
            [b'p' | b'v' | b'c', b's', b'_', b'6', b'_', b'0'..=b'9']
        )
}

pub(crate) fn validate_entry(e: &ShaderDumpEntry) -> Result<(), EngineError> {
    // The supervised worker deserializes entries. Recheck that every token
    // is a canonical option produced by the same whitelist as discovery.
    if flags(&e.dxc_flags.join(" "))?.options != e.dxc_flags
        || !identifier(&e.entry_point)
        || (!e.exports.is_empty()
            && (e.stage != ShaderStage::Lib
                || !e.exports.contains(&e.entry_point)
                || e.exports.iter().any(|name| !identifier(name))))
        || e.shader_model
            .as_deref()
            .is_some_and(|m| !valid_model(m) || scan::stage(m) != e.stage)
        || e.variant_tags.iter().any(|d| !valid_define(d))
    {
        return Err(EngineError::Invalid(format!(
            "invalid DXC entry, target or definition for {}",
            e.logical_name
        )));
    }
    Ok(())
}

#[derive(Default)]
struct Flags {
    model: Option<String>,
    entry: Option<String>,
    exports: Vec<String>,
    defines: Vec<String>,
    options: Vec<String>,
}
fn flags(line: &str) -> Result<Flags, EngineError> {
    let mut out = Flags::default();
    let mut tokens = words(line)?.into_iter();
    while let Some(token) = tokens.next() {
        let Some(arg) = token.strip_prefix(['-', '/']) else {
            continue;
        };
        let value = |tokens: &mut std::vec::IntoIter<String>, n: usize| {
            if arg.len() == n {
                tokens.next().unwrap_or_default()
            } else {
                arg[n..].trim_start_matches('=').to_owned()
            }
        };
        match arg {
            "Zpr"
            | "Zpc"
            | "enable-16bit-types"
            | "disable-lifetime-markers"
            | "Od"
            | "O0"
            | "O1"
            | "O2"
            | "O3" => out.options.push(format!("-{arg}")),
            // UE's warning policy depends on its DXC build. Keep diagnostics
            // non-fatal when recompiling with an independently installed SDK.
            "WX" => {}
            "exports" => {
                let names = tokens.next().unwrap_or_default();
                if !out.exports.is_empty() {
                    return Err(EngineError::Invalid("duplicate -exports".into()));
                }
                for name in names.split(';') {
                    if !identifier(name) || out.exports.iter().any(|s| s == name) {
                        return Err(EngineError::Invalid("invalid DXC export list".into()));
                    }
                    out.exports.push(name.to_owned());
                }
            }
            _ if arg.starts_with("exports") => {
                return Err(EngineError::Invalid(
                    "expected -exports NAME[;NAME...]".into(),
                ))
            }
            warn if warn.starts_with("Wno-")
                && warn.len() > 4
                && warn
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_')) =>
            {
                out.options.push(format!("-{arg}"))
            }
            _ if arg.starts_with("Wno-") => {
                return Err(EngineError::Invalid("invalid warning flag".into()))
            }
            flag if flag.starts_with("HV") || flag.starts_with("auto-binding-space") => {
                let name = if flag.starts_with("HV") {
                    "HV"
                } else {
                    "auto-binding-space"
                };
                let v = value(&mut tokens, name.len());
                if !v.bytes().all(|b| b.is_ascii_digit())
                    || v.parse::<u32>().is_err()
                    || (name == "HV" && !matches!(v.as_str(), "2016" | "2017" | "2018" | "2021"))
                {
                    return Err(EngineError::Invalid(format!("invalid -{name}")));
                }
                out.options.extend([format!("-{name}"), v]);
            }
            "Fo" | "Fc" | "Fd" | "Fe" | "I" | "FI" | "Fh" | "validator-version" => {
                tokens.next();
            }
            _ if arg.starts_with('T') => {
                let v = value(&mut tokens, 1);
                if out.model.is_some() || !valid_model(&v) {
                    return Err(EngineError::Invalid(format!(
                        "unsupported shader target {v}"
                    )));
                }
                out.model = Some(v);
            }
            _ if arg.starts_with('E') => {
                let v = value(&mut tokens, 1);
                if out.entry.is_some() || !identifier(&v) {
                    return Err(EngineError::Invalid("invalid DXC entry".into()));
                }
                out.entry = Some(v);
            }
            _ if arg.starts_with('D') => {
                let v = value(&mut tokens, 1);
                if !valid_define(&v) {
                    return Err(EngineError::Invalid("invalid DXC definition".into()));
                }
                out.defines.push(v);
            }
            _ => {}
        }
    }
    if !out.exports.is_empty() {
        if out.entry.is_some() || out.model.as_deref().map(scan::stage) != Some(ShaderStage::Lib) {
            return Err(EngineError::Invalid(
                "-exports requires a library target without -E".into(),
            ));
        }
        // A display name for discovery and pairing. Only an explicit --export
        // selects a single function for verification.
        out.entry = out.exports.first().cloned();
    }
    Ok(out)
}
fn companion(source: &Path) -> Result<Flags, EngineError> {
    let Some(dir) = source.parent() else {
        return Ok(Flags::default());
    };
    let filename = source
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut paths = vec![];
    for entry in fs::read_dir(scan::io_path(dir)?)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".bat")
            || name.ends_with(".cmd")
            || name.ends_with(".rsp")
            || name.starts_with("compiledxc")
        {
            paths.push(entry.path())
        }
    }
    paths.sort_by_key(|p| {
        (
            !p.file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("CompileDXC.bat")),
            p.clone(),
        )
    });
    let mut fallback = None;
    for p in paths {
        let text = String::from_utf8_lossy(&fs::read(scan::io_path(&p)?)?)
            .replace("^\r\n", " ")
            .replace("^\n", " ");
        for line in text.lines() {
            let lower = line.to_ascii_lowercase();
            if lower.trim_start().starts_with("rem ") || lower.trim_start().starts_with("::") {
                continue;
            }
            let matched = words(line)?.iter().any(|word| {
                word.rsplit(['/', '\\'])
                    .next()
                    .is_some_and(|s| s.eq_ignore_ascii_case(&filename))
            });
            if !matched && (lower.contains(".usf") || lower.contains(".hlsl")) {
                continue;
            }
            let opts = flags(line)?;
            if opts.entry.is_none() && opts.model.is_none() && opts.defines.is_empty() {
                continue;
            }
            if matched || p.file_stem() == source.file_stem() {
                return Ok(opts);
            }
            if !lower.contains(".usf") && !lower.contains(".hlsl") && fallback.is_none() {
                fallback = Some(opts)
            }
        }
    }
    Ok(fallback.unwrap_or_default())
}
pub(crate) fn infer(
    path: &Path,
    text: &str,
    entry: &mut ShaderDumpEntry,
) -> Result<(), EngineError> {
    let args = companion(path)?;
    entry.has_dxc_command = args.model.is_some()
        && (args.entry.is_some() || args.model.as_deref().is_some_and(|m| m.starts_with("lib_")));
    entry.preprocessed = expanded(text);
    entry.exports = args.exports;
    entry.dxc_flags = args.options;
    entry.variant_tags = args.defines;
    if !entry.preprocessed
        && !entry
            .variant_tags
            .iter()
            .any(|d| d.split('=').next() == Some("SUBSTRATE_ENABLED"))
    {
        // Preserve the source setting for any user-supplied prelude.
        for line in text.trim_start_matches('\u{feff}').lines() {
            let Some(def) = line.trim_start().strip_prefix('#') else {
                continue;
            };
            let mut words = def.split_whitespace();
            if words.next() == Some("define") && words.next() == Some("SUBSTRATE_ENABLED") {
                if matches!(words.next(), Some("1" | "(1)")) {
                    entry.variant_tags.push("SUBSTRATE_ENABLED=1".into());
                }
                break;
            }
        }
    }
    let mut stage = args
        .model
        .as_deref()
        .map(scan::stage)
        .or_else(|| args.entry.as_deref().map(scan::stage))
        .filter(|s| *s != ShaderStage::Unknown)
        .unwrap_or(entry.stage);
    if let (Some(ep), Some(model)) = (&args.entry, &args.model) {
        entry.entry_point.clone_from(ep);
        entry.shader_model = Some(model.clone());
        entry.stage = stage;
        return Ok(());
    }
    let functions = text
        .lines()
        .map(|l| l.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    let found = |name: &str| {
        functions.match_indices(name).any(|(pos, _)| {
            !functions[..pos].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
                && functions[pos + name.len()..].trim_start().starts_with('(')
        })
    };
    let candidates = ["MainCS", "MainPS", "MainVS", "MainMS", "MainAS"];
    let main = candidates
        .into_iter()
        .find(|n| scan::stage(n) == stage && found(n))
        .or_else(|| candidates.into_iter().find(|n| found(n)));
    if stage == ShaderStage::Unknown {
        stage = main
            .map(scan::stage)
            .or_else(|| {
                entry
                    .logical_name
                    .split('/')
                    .rev()
                    .map(scan::stage)
                    .find(|s| *s != ShaderStage::Unknown)
            })
            .unwrap_or(ShaderStage::Unknown)
    }
    entry.entry_point = args
        .entry
        .or_else(|| main.map(String::from))
        .unwrap_or_else(|| {
            if found("Main") {
                "Main".into()
            } else {
                "main".into()
            }
        });
    entry.stage = stage;
    entry.shader_model = args
        .model
        .or_else(|| (stage != ShaderStage::Unknown).then(|| stage.default_dxil_model()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_same_name_zero_offset_wrapper_has_a_scalar_origin() {
        let dump = "; cbuffer Params\n; {\n; struct Params\n; {\n; struct FParams\n; {\n; float4 Tint; ; Offset: 32\n; } Params; ; Offset: 0\n; } Params; ; Offset: 0 Size: 48\n; }\n; Params cbuffer NA NA CB0 cb2,space3 1";
        for unsupported in [
            "float4x4 Tint;",
            "float4 Tint[2];",
            "min16float4 Tint;",
            "half4 Tint;",
        ] {
            assert!(fields(&dump.replace("float4 Tint;", unsupported)).is_empty());
        }
        let words = fields(dump);
        let integers = fields(&dump.replace("float4 Tint;", "uint4 Tint;"));
        assert_eq!(integers.len(), 4);
        assert!(Alignment::from_fields(&words, &integers).matched.is_empty());
        assert_eq!(words.len(), 4);
        assert_eq!(words[3].word, "ubo_s3_b2_2_f3");
        assert_eq!(words[3].buffer, "Params.Params");
        for other in [
            "} Child; ; Offset: 0",
            "} Params[2]; ; Offset: 0",
            "} Params; ; Offset: 16",
        ] {
            assert!(fields(&dump.replacen("} Params; ; Offset: 0", other, 1)).is_empty());
        }
    }

    #[test]
    fn reflection_does_not_equate_ambiguous_names_or_registers() {
        let field = UniformField {
            buffer: "View".into(),
            name: "Exposure".into(),
            ty: "float".into(),
            word: "ubo_s0_b0_0_f0".into(),
        };
        let a = std::slice::from_ref(&field);
        for other in [
            UniformField {
                buffer: "Material".into(),
                word: "ubo_s0_b1_2_f1".into(),
                ..field.clone()
            },
            UniformField {
                name: "Other".into(),
                ..field.clone()
            },
        ] {
            let b = [field.clone(), other];
            for result in [Alignment::from_fields(a, &b), Alignment::from_fields(&b, a)] {
                assert!(result.matched.is_empty());
                assert_eq!(result.unaligned_old + result.unaligned_new, 3);
            }
        }
        assert!(Alignment::from_fields(a, &[]).matched.is_empty());
    }

    #[test]
    fn frontier_commands_keep_only_typed_options() {
        let lib = flags("%DXC% -HV 2021 -exports MaterialCHS;MaterialAHS -enable-16bit-types -T lib_6_6 -Fo ignored.dxil source.usf").unwrap();
        assert_eq!(lib.exports, ["MaterialCHS", "MaterialAHS"]);
        assert_eq!(lib.entry.as_deref(), Some("MaterialCHS"));
        assert_eq!(lib.options, ["-HV", "2021", "-enable-16bit-types"]);
        let ms = flags("%DXC% -HV 2021 -WX -Od -Wno-ignored-attributes -T ms_6_6 -E HWRasterizeMS")
            .unwrap();
        assert_eq!(
            ms.options,
            ["-HV", "2021", "-Od", "-Wno-ignored-attributes"]
        );
        assert_eq!(ms.entry.as_deref(), Some("HWRasterizeMS"));
        for bad in [
            "",
            "a;",
            "a;;b",
            "a;a",
            "1bad",
            "a/b",
            r"a\b",
            "a&echo",
            "@args",
            "a|b",
            "a=other",
            "a%X%",
            "x:foo",
            "-Fo",
            "a -exports b",
            "a -E b",
            "\"a b\"",
            "\"a",
        ] {
            assert!(
                flags(&format!("-T lib_6_6 -exports {bad}")).is_err(),
                "{bad}"
            );
        }
        for bad in [
            "-T ms_6_6 -exports a",
            "-T lib_6_6 -exports=a",
            "-HV 9999",
            "-Wno-x&echo",
            "-T ms_6_6 -T lib_6_6",
        ] {
            assert!(flags(bad).is_err());
        }
    }
    #[test]
    fn only_parse_dxc_metadata() {
        let f = flags(
            r#"dxc -Tcs_6_6 /E "Custom" -D "LABEL=two words" /DCOUNT=2 -Fo ignored -I outside"#,
        )
        .unwrap();
        assert_eq!(f.entry.as_deref(), Some("Custom"));
        assert_eq!(f.model.as_deref(), Some("cs_6_6"));
        assert_eq!(f.defines, ["LABEL=two words", "COUNT=2"]);
    }
    #[test]
    fn flag_allowlist_excludes_io_and_response_files() {
        let f = flags("dxc -T vs_6_9 -E Vertex -Zpc -O0 -HV2021 -auto-binding-space=3 -enable-16bit-types -Wno-test -disable-lifetime-markers -DDEBUG=1 -Vd -Fo out.dxil -I bad @evil").unwrap();
        assert_eq!(f.model.as_deref(), Some("vs_6_9"));
        assert_eq!(f.defines, ["DEBUG=1"]);
        assert_eq!(
            f.options,
            [
                "-Zpc",
                "-O0",
                "-HV",
                "2021",
                "-auto-binding-space",
                "3",
                "-enable-16bit-types",
                "-Wno-test",
                "-disable-lifetime-markers"
            ]
        );
        for bad in [
            "-T ps_6_10",
            "-T lib_6_2",
            "-T ms_6_4",
            "-T as_6_4",
            "-E -Fo",
            "-E Foo&echo",
            "-D9bad=1",
            "-HV @args",
            "-auto-binding-space -1",
        ] {
            assert!(flags(bad).is_err());
        }
    }
    #[test]
    fn strips_only_hash_suffixes() {
        assert_eq!(normalized("M_Oak_1234567890abcdef"), "M_Oak");
        assert_eq!(normalized("M_Oak_0123"), "M_Oak_0123");
        assert_eq!(
            normalized("M_Oak_1234567890abcdef_LOD"),
            "M_Oak_1234567890abcdef_LOD"
        );
    }
}
