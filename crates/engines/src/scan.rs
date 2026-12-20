use super::*;
use std::{collections::BTreeSet, fs};
use sv_spirv_frontend::SpirvModuleView;
use ShaderArtifactKind::*;

// Keep ordinary paths in identities, filters and receipts. Only extend absolute
// paths at the filesystem boundary, after normalizing separators and "..".
pub(crate) fn io_path(path: &Path) -> std::io::Result<std::borrow::Cow<'_, Path>> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        if path.is_absolute() && path.as_os_str().encode_wide().count() >= 220 {
            let full = std::path::absolute(path)?;
            if let Some(s) = full.to_str() {
                if !s.starts_with(r"\\?\") && !s.starts_with(r"\\.\") {
                    let extended = match s.strip_prefix(r"\\") {
                        Some(unc) => format!(r"\\?\UNC\{unc}"),
                        None => format!(r"\\?\{s}"),
                    };
                    return Ok(std::borrow::Cow::Owned(PathBuf::from(extended)));
                }
            }
        }
    }
    Ok(std::borrow::Cow::Borrowed(path))
}

pub(crate) fn lines(text: &str) -> Vec<SourceLineMapping> {
    text.trim_start_matches('\u{feff}')
        .lines()
        .enumerate()
        .filter_map(|(i, s)| {
            let rest = s.trim_start().strip_prefix('#')?.trim_start();
            let rest = rest.strip_prefix("line").unwrap_or(rest).trim_start();
            let (n, tail) = rest.split_once(char::is_whitespace)?;
            let (file, _) = tail.trim_start().strip_prefix('"')?.split_once('"')?;
            Some(SourceLineMapping {
                pp_line: u32::try_from(i).ok()?.checked_add(2)?,
                line: n.parse().ok()?,
                file: file.replace("\\\\", "/").replace('\\', "/"),
            })
        })
        .collect()
}

pub(crate) fn artifact(
    entry: &ShaderDumpEntry,
    ctx: &CompileContext,
    kind: ShaderArtifactKind,
    path: PathBuf,
) -> Result<CompiledArtifact, EngineError> {
    if !io_path(&path)?.is_file() {
        return Err(EngineError::Invalid(format!(
            "missing artifact {}",
            path.display()
        )));
    }
    let mut instructions = vec![];
    let mut uniform_bindings = BTreeMap::new();
    let io = io_path(&path)?;
    let hash = sv_ir::sha256_file(&io).map_err(|e| EngineError::Invalid(e.to_string()))?;
    if kind == Spirv {
        let view =
            SpirvModuleView::from_file(&io).map_err(|e| EngineError::Invalid(e.to_string()))?;
        uniform_bindings = view.uniform_bindings();
        for (key, (file, line, col)) in &view.inst_oplines {
            if let Some(offset) = view.inst_word_offsets.get(key) {
                // DXC normally resolves #line itself. Remap physical coordinates
                // only if they refer to this exact original preprocessed file.
                let mapping = entry
                    .source_path
                    .as_ref()
                    .filter(|p| {
                        p.as_path() == Path::new(file)
                            || entry.extracted_source.is_some()
                            || (p.file_name() == Path::new(file).file_name()
                                && !entry.source_map.iter().any(|m| m.file == *file))
                    })
                    .and_then(|_| entry.source_map.iter().rev().find(|m| m.pp_line <= *line));
                let (file, line) = mapping.map_or((file, *line), |m| {
                    (&m.file, m.line.saturating_add(*line - m.pp_line))
                });
                instructions.push(
                    serde_json::json!({"word_offset":offset,"file":file,"line":line,"col":col}),
                );
            }
        }
    }
    let sourcemap = if entry.source_map.is_empty() && instructions.is_empty() {
        None
    } else {
        fs::create_dir_all(io_path(&ctx.out_dir)?)?;
        let output = ctx.out_dir.join("sourcemap.json");
        let doc = serde_json::json!({"schema_version":"sourcemap.v1","final_module_sha256":hash,
            "entries":entry.source_map, "instructions":instructions});
        fs::write(io_path(&output)?, serde_json::to_vec_pretty(&doc)?)?;
        Some(output)
    };
    Ok(CompiledArtifact {
        kind,
        path,
        sourcemap,
        uniform_bindings,
        reflected_fields: Vec::new(),
    })
}

pub(crate) fn naga_artifact(
    entry: &ShaderDumpEntry,
    ctx: &CompileContext,
    path: &Path,
) -> Result<CompiledArtifact, EngineError> {
    let source = fs::read_to_string(path)?;
    let bytes = if entry.artifact_kind == Wgsl {
        sv_wgsl_frontend::compile_wgsl(&source, path, Some(&entry.entry_point))
    } else {
        sv_wgsl_frontend::compile_godot_compute(&source, path)
    }
    .map_err(|e| match e {
        sv_wgsl_frontend::Error::Invalid { message, line, col } => EngineError::Validation {
            path: path.into(),
            message,
            line,
            col,
        },
        other => EngineError::Compile(other.to_string()),
    })?;
    fs::create_dir_all(&ctx.out_dir)?;
    let output = ctx.out_dir.join("shader.spv");
    fs::write(&output, bytes)?;
    artifact(entry, ctx, Spirv, output)
}

fn matches(pattern: &str, text: &str) -> bool {
    if !pattern.contains(['*', '?']) && pattern.is_ascii() && !pattern.contains('\\') {
        return pattern.eq_ignore_ascii_case(text);
    }
    let p: Vec<_> = pattern.replace('\\', "/").to_lowercase().chars().collect();
    let mut active = vec![false; p.len() + 1];
    active[0] = true;
    for (i, c) in p.iter().enumerate() {
        active[i + 1] = active[i] && *c == '*';
    }
    for c in text.to_lowercase().chars() {
        let mut prev = std::mem::take(&mut active[0]);
        for (i, &token) in p.iter().enumerate() {
            let next = if token == '*' {
                active[i] || active[i + 1]
            } else {
                prev && (token == '?' || token == c)
            };
            prev = std::mem::replace(&mut active[i + 1], next);
        }
    }
    active[p.len()]
}

fn selected(filters: &[String], name: &str, rel: &Path) -> bool {
    if filters.is_empty() {
        return true;
    }
    let path = rel.to_string_lossy().replace('\\', "/");
    filters
        .iter()
        .any(|p| matches(p, name) || matches(p, &path))
}

fn classify(engine: EngineKind, path: &Path) -> Option<ShaderArtifactKind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    let all = matches!(
        engine,
        EngineKind::Generic | EngineKind::Unity | EngineKind::Unreal
    );
    match ext.as_str() {
        "dxil" if all => Some(Dxil),
        "dxbc" if all => Some(Dxbc),
        "spv" => Some(Spirv),
        "metal" if all => Some(Msl),
        "glsl" | "frag" | "vert" | "comp" => Some(Gles),
        "usf" | "hlsl" if engine == EngineKind::Unreal => Some(HlslSource),
        "shader" if engine == EngineKind::Unity && unity::compiled_shader(path) => Some(HlslSource),
        "gdshader" if engine == EngineKind::Godot => Some(GlslSource),
        "wgsl"
            if matches!(
                engine,
                EngineKind::ThreeJs | EngineKind::Unreal | EngineKind::Generic
            ) =>
        {
            Some(Wgsl)
        }
        _ => None,
    }
}

pub(crate) fn stage(name: &str) -> ShaderStage {
    let s = name.to_ascii_lowercase();
    if let Some(stage) = ShaderStage::frontier_model(&s) {
        stage
    } else if matches!(s.as_str(), "ms" | "mainms" | "mesh") {
        ShaderStage::Ms
    } else if matches!(s.as_str(), "as" | "mainas" | "amplification") {
        ShaderStage::As
    } else if matches!(s.as_str(), "lib" | "raygeneration") {
        ShaderStage::Lib
    } else if s.ends_with("cs") || s.contains("compute") || s == "comp" || s.starts_with("cs_") {
        ShaderStage::Cs
    } else if s.ends_with("ps")
        || s.contains("pixel")
        || s.contains("fragment")
        || s == "frag"
        || s == "fs"
        || s.starts_with("ps_")
    {
        ShaderStage::Ps
    } else if s.ends_with("vs") || s.contains("vertex") || s == "vert" || s.starts_with("vs_") {
        ShaderStage::Vs
    } else {
        ShaderStage::Unknown
    }
}

fn source_stage(text: &str) -> ShaderStage {
    if text.contains("[outputtopology(") {
        return ShaderStage::Ms;
    }
    if text.contains("DispatchMesh(") {
        return ShaderStage::As;
    }
    if [
        "raygeneration",
        "miss",
        "closesthit",
        "anyhit",
        "intersection",
        "callable",
    ]
    .iter()
    .any(|s| text.contains(&format!("[shader(\"{s}\")]")))
    {
        return ShaderStage::Lib;
    }
    if ["[numthreads", "local_size_x", "kernel void", "@compute"]
        .iter()
        .any(|k| text.contains(k))
    {
        ShaderStage::Cs
    } else if ["gl_Position", "vertex ", "@vertex"]
        .iter()
        .any(|k| text.contains(k))
    {
        ShaderStage::Vs
    } else if ["gl_Frag", "fragment ", "SV_Target", "@fragment", "out vec4"]
        .iter()
        .any(|k| text.contains(k))
    {
        ShaderStage::Ps
    } else {
        ShaderStage::Unknown
    }
}

#[derive(Default, Deserialize)]
struct Item {
    #[serde(alias = "binary_path", alias = "file")]
    path: PathBuf,
    sha256: Option<String>,
    output_hash: Option<String>,
    source_path: Option<PathBuf>,
    logical_name: Option<String>,
    stage: Option<String>,
    entry_point: Option<String>,
    shader_model: Option<String>,
    platform: Option<String>,
    variant_tags: Option<Vec<String>>,
}
#[derive(Deserialize)]
struct Manifest {
    engine: Option<EngineKind>,
    #[serde(alias = "shaders")]
    entries: Vec<Item>,
}

fn is_link(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Includes directory junctions, which need not be symbolic links.
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    metadata.is_symlink()
}

fn relative(root: &Path, path: &Path) -> Result<PathBuf, EngineError> {
    let invalid = || EngineError::Invalid(format!("invalid manifest path {}", path.display()));
    // Reject Windows prefixes, drive-relative paths and parent segments
    // before accessing a candidate. Inspect each directory along the way.
    let text = path.to_string_lossy();
    if text.starts_with(['/', '\\'])
        || text.contains(':')
        || text.split(['/', '\\']).any(|s| s == "..")
    {
        return Err(invalid());
    }
    let mut full = root.to_path_buf();
    for part in path.components() {
        match part {
            std::path::Component::Normal(name) => full.push(name),
            std::path::Component::CurDir => continue,
            _ => return Err(invalid()),
        }
        if is_link(&fs::symlink_metadata(io_path(&full)?)?) {
            return Err(invalid());
        }
    }
    if !full.is_file() || !full.canonicalize()?.starts_with(root.canonicalize()?) {
        return Err(invalid());
    }
    Ok(full)
}

fn files(root: &Path, opts: &DiscoverOptions) -> Result<Vec<Item>, EngineError> {
    let mut dirs = vec![root.to_path_buf()];
    let mut results = Vec::new();
    while let Some(dir) = dirs.pop() {
        for child in fs::read_dir(io_path(&dir)?)? {
            let child = child?;
            let ty = child.file_type()?;
            let p = dir.join(child.file_name());
            if ty.is_symlink() || (ty.is_dir() && is_link(&child.metadata()?)) {
                continue;
            }
            if ty.is_dir() {
                if opts
                    .exclude_dir
                    .as_ref()
                    .is_some_and(|exclude| p == *exclude)
                    || child.file_name() == ".git"
                {
                    continue;
                }
                dirs.push(p);
            } else if ty.is_file() {
                results.push(Item {
                    path: p,
                    ..Default::default()
                });
            }
        }
    }
    results.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(results)
}

pub(crate) fn discover(
    engine: EngineKind,
    dir: &Path,
    opts: &DiscoverOptions,
) -> Result<DumpScanResult, EngineError> {
    let absolute = std::path::absolute(dir)?;
    let root = if absolute.is_file() {
        absolute
            .parent()
            .ok_or_else(|| EngineError::Invalid("invalid manifest".into()))?
            .to_owned()
    } else {
        absolute.clone()
    };
    let manifest = if absolute.is_file() {
        absolute
    } else {
        root.join("manifest.json")
    };
    let from_manifest = io_path(&manifest)?.is_file();
    let mut items = if from_manifest {
        if is_link(&fs::symlink_metadata(io_path(&manifest)?)?) {
            return Err(EngineError::Invalid(
                "linked manifest is not supported".into(),
            ));
        }
        let mut m: Manifest = serde_json::from_slice(&fs::read(io_path(&manifest)?)?)?;
        if m.engine.is_some_and(|k| k != engine) {
            return Err(EngineError::Invalid("manifest engine mismatch".into()));
        }
        for item in &mut m.entries {
            item.path = relative(&root, &item.path)?;
            if let Some(expected) = &item.sha256 {
                let hash = sv_ir::sha256_file(&io_path(&item.path)?)
                    .map_err(|e| EngineError::Invalid(e.to_string()))?;
                if !hash.eq_ignore_ascii_case(expected) {
                    return Err(EngineError::Invalid(format!(
                        "manifest hash mismatch for {}",
                        item.path.display()
                    )));
                }
            }
            item.source_path = item
                .source_path
                .as_ref()
                .map(|s| relative(&root, s))
                .transpose()?;
        }
        m.entries
    } else {
        files(&root, opts)?
    };
    // Prefer a matching binary over its same-stem preprocessed input.
    let mut binaries = BTreeSet::new();
    let mut sources = BTreeMap::new();
    if !from_manifest && matches!(engine, EngineKind::Unreal | EngineKind::Godot) {
        for item in &items {
            let key = item.path.with_extension("");
            match classify(engine, &item.path) {
                Some(Dxil | Dxbc | Spirv) => {
                    binaries.insert(key);
                }
                Some(HlslSource | GlslSource) => {
                    sources.insert(key, item.path.clone());
                }
                _ => {}
            }
        }
    }
    if engine == EngineKind::Godot && !from_manifest {
        for item in &items {
            if classify(engine, &item.path) == Some(Spirv) {
                let key = item.path.with_extension("");
                if classify(engine, &key) == Some(GlslSource) && key.is_file() {
                    binaries.insert(key.with_extension(""));
                    sources.insert(key.clone(), key);
                }
            }
        }
    }
    let mut entries = vec![];
    let mut seen = BTreeSet::new();
    for item in &mut items {
        let path = &item.path;
        let Some(kind) = classify(engine, path) else {
            if from_manifest {
                return Err(EngineError::Invalid(format!(
                    "unsupported manifest artifact {}",
                    path.display()
                )));
            }
            continue;
        };
        if opts.dxc_only
            && (engine != EngineKind::Unreal
                || kind != HlslSource
                || !io_path(&path.with_file_name("CompileDXC.bat"))?.is_file() && !from_manifest)
        {
            continue;
        }
        let key = path.with_extension("");
        if matches!(kind, HlslSource | GlslSource) && binaries.contains(&key) && !opts.dxc_only {
            continue;
        }
        let binary = matches!(kind, Dxil | Dxbc | Spirv);
        let source = if binary {
            item.source_path
                .take()
                .or_else(|| sources.get(&key).cloned())
        } else {
            Some(path.clone())
        };
        let rel = path
            .strip_prefix(&root)
            .map_err(|e| EngineError::Invalid(e.to_string()))?;
        let mut name = rel.with_extension("").to_string_lossy().replace('\\', "/");
        let mut platform = String::new();
        if engine == EngineKind::Unreal {
            (name, platform) = ue::identity(&root, rel)
        }
        let logical_name = item.logical_name.take().unwrap_or(name);
        // Skip unrelated UE source targets before reading their potentially
        // large expanded text or parsing a different stage's DXC command.
        if engine == EngineKind::Unreal
            && kind == HlslSource
            && !selected(&opts.filter, &logical_name, rel)
        {
            continue;
        }
        let text = source
            .as_ref()
            .map(|p| fs::read_to_string(io_path(p)?))
            .transpose()?
            .unwrap_or_default();
        let mut entry = ShaderDumpEntry {
            entry_id: String::new(),
            logical_name,
            stage: stage(
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default(),
            ),
            artifact_kind: kind,
            binary_path: binary.then(|| path.clone()),
            source_path: source,
            entry_point: "main".into(),
            exports: Vec::new(),
            shader_model: None,
            platform: item.platform.take().unwrap_or(platform),
            variant_tags: Vec::new(),
            output_hash: if engine == EngineKind::Unreal {
                ue::output_hash(path, item.output_hash.take())?
            } else {
                None
            },
            dxc_flags: Vec::new(),
            has_dxc_command: false,
            preprocessed: false,
            source_map: lines(&text),
            extracted_source: None,
        };
        if entry.stage == ShaderStage::Unknown {
            entry.stage = stage(
                path.extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default(),
            )
        }
        if entry.stage == ShaderStage::Unknown {
            entry.stage = source_stage(&text)
        }
        match kind {
            HlslSource if engine == EngineKind::Unreal => ue::infer(path, &text, &mut entry)?,
            Dxil => {
                if let Ok(m) = sv_dxil_frontend::DxilModule::from_file(&io_path(path)?) {
                    entry.stage = m.shader_stage;
                    entry.shader_model = Some(m.shader_model);
                    if let Some(meta) = m.frontier {
                        entry.exports = meta.exports.into_keys().collect();
                    }
                    entry.entry_point = m.entry_name;
                }
            }
            Dxbc => {
                if let Ok(m) = sv_dxbc_frontend::DxbcModule::from_file(&io_path(path)?) {
                    entry.stage = m.bytecode.stage;
                    entry.shader_model = Some(m.bytecode.shader_model);
                }
            }
            Msl => {
                let metadata = sv_msl_frontend::MslMetadata {
                    entry_point: item.entry_point.clone(),
                    ..Default::default()
                };
                if let Ok(module) = sv_msl_frontend::parse_msl_source_bytes(
                    text.as_bytes(),
                    &path.to_string_lossy(),
                    metadata,
                ) {
                    if let Some(f) = module.entry_function() {
                        if item
                            .entry_point
                            .as_ref()
                            .is_some_and(|name| *name != f.name)
                        {
                            return Err(EngineError::Invalid(format!(
                                "MSL entry not found in {}",
                                path.display()
                            )));
                        }
                        entry.entry_point = f.name.clone();
                        entry.stage = f.stage.unwrap_or(entry.stage);
                    }
                }
            }
            Spirv => {
                if let Ok(view) = SpirvModuleView::from_file(&io_path(path)?) {
                    if let Ok(ep) = view.select_entry(item.entry_point.as_deref()) {
                        entry.entry_point = ep.name.clone();
                        entry.stage = ep.stage;
                    }
                }
            }
            _ => {}
        }
        if opts.dxc_only && !entry.has_dxc_command {
            continue;
        }
        if let Some(v) = item.stage.as_deref() {
            let st = stage(v);
            if st == ShaderStage::Unknown {
                return Err(EngineError::Invalid(format!("invalid stage {v}")));
            }
            entry.stage = st;
            if kind == HlslSource && item.shader_model.is_none() && entry.shader_model.is_none() {
                entry.shader_model = Some(st.default_dxil_model());
            }
        }
        let explicit_entry = item.entry_point.is_some();
        if let Some(ep) = item.entry_point.take() {
            entry.entry_point = ep
        }
        if let Some(model) = item.shader_model.take() {
            entry.shader_model = Some(model)
        }
        if let Some(tags) = item.variant_tags.take() {
            entry.variant_tags.extend(tags)
        }
        if engine == EngineKind::Unreal && kind == HlslSource {
            ue::validate_entry(&entry)?;
        }
        let mut variants = vec![entry];
        if kind == Wgsl {
            // A bad module remains a job with diagnostics, never a silently skipped entry.
            if let Ok(eps) = sv_wgsl_frontend::entry_points(&text, path) {
                let mut selected = Vec::new();
                for (name, st) in eps {
                    if explicit_entry && name != variants[0].entry_point {
                        continue;
                    }
                    if item.stage.is_some() && variants[0].stage != st {
                        continue;
                    }
                    let mut shader = variants[0].clone();
                    shader.stage = st;
                    shader.entry_point = name;
                    selected.push(shader);
                }
                if selected.is_empty() {
                    return Err(EngineError::Invalid(format!(
                        "missing WGSL entry or stage mismatch in {}",
                        path.display()
                    )));
                }
                variants = selected;
            }
        } else if engine == EngineKind::Godot {
            godot::describe(&mut variants[0], &text);
        } else if engine == EngineKind::Unity && kind == HlslSource {
            variants = unity::split(&variants[0], &text);
        }
        for mut entry in variants {
            if !selected(&opts.filter, &entry.logical_name, rel)
                && !entry
                    .source_path
                    .as_ref()
                    .and_then(|p| p.strip_prefix(&root).ok())
                    .is_some_and(|src| selected(&opts.filter, &entry.logical_name, src))
            {
                continue;
            }
            let identity = serde_json::to_vec(&(
                rel,
                &entry.logical_name,
                &entry.platform,
                &entry.entry_point,
                &entry.exports,
                &entry.variant_tags,
                &entry.dxc_flags,
                &entry.shader_model,
                entry.stage,
            ))?;
            entry.entry_id = sv_ir::sha256_hex(&identity)[..20].to_owned();
            if !seen.insert(entry.entry_id.clone()) {
                return Err(EngineError::Invalid(format!(
                    "duplicate entry {}",
                    path.display()
                )));
            }
            entries.push(entry);
        }
    }
    Ok(DumpScanResult { engine, entries })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]

    fn glob_is_anchored_and_path_portable() {
        assert!(matches(r"m*\**\?s.usf", "M_Oak/Pass/Sub/PS.usf"));
        assert!(matches("材质?", "材质甲"));
        assert!(!matches("vs*", "mainvs"));
        assert!(!matches("a?b", "ab"));
    }
    #[test]
    fn maps_the_line_after_each_directive() {
        let m=lines("\u{feff}#line 9 \"/Game/A.ush\"\r\nabc\r\n # line 32 \"Assets\\\\Subdir\\\\B.hlsl\"\n#line bad\n");
        assert_eq!(m.len(), 2);
        assert_eq!((m[0].pp_line, m[0].line), (2, 9));
        assert_eq!((m[1].pp_line, m[1].line), (4, 32));
        assert_eq!(m[1].file, "Assets/Subdir/B.hlsl");
    }
}
