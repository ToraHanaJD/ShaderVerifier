use super::*;
use std::{collections::BTreeSet, fs, process::Command, time::Duration};
use ShaderArtifactKind::*;

pub struct UnityAdapter;
impl EngineAdapter for UnityAdapter {
    fn default_domain_contract_paths(&self, root: &Path) -> Vec<PathBuf> {
        vec![root.join("engines/unity/contracts/unity_builtin_uniforms_domain.json")]
    }
    fn info(&self) -> EngineAdapterInfo {
        EngineAdapterInfo {
            kind: EngineKind::Unity,
            name: "Unity",
            support: SupportLevel::Experimental,
            frontends: &[Dxil, Dxbc, Spirv, Msl, Gles],
            default_profile: Some("profiles/unity-default.json"),
        }
    }
    fn compile_if_needed(
        &self,
        e: &ShaderDumpEntry,
        ctx: &CompileContext,
    ) -> Result<CompiledArtifact, EngineError> {
        let Some(src) = &e.extracted_source else {
            return generic::GenericAdapter.compile_if_needed(e, ctx);
        };
        let ext = match e.artifact_kind {
            Gles | GlslSource => "glsl",
            Msl => "metal",
            HlslSource => "hlsl",
            _ => {
                return Err(EngineError::Compile(format!(
                "{}: unsupported Unity source format or disassembly; export the backend artifact",
                e.logical_name
            )))
            }
        };
        fs::create_dir_all(&ctx.out_dir)?;
        let path = ctx.out_dir.join(format!("variant.{ext}"));
        fs::write(&path, src)?;
        if e.artifact_kind == GlslSource {
            return scan::naga_artifact(e, ctx, &path);
        }
        if e.artifact_kind != HlslSource {
            return scan::artifact(e, ctx, e.artifact_kind, path);
        }
        let dxc = ctx
            .tools
            .dxc_bin
            .as_ref()
            .ok_or_else(|| EngineError::Compile("HLSL variant needs DXC".into()))?;
        let model = e
            .shader_model
            .as_ref()
            .ok_or_else(|| EngineError::Compile("missing HLSL stage".into()))?;
        let out = ctx.out_dir.join("variant.dxil");
        let mut cmd = Command::new(dxc);
        cmd.args(["-nologo", "-E", &e.entry_point, "-T", model, "-Fo"])
            .arg(&out)
            .arg(path);
        let run =
            sv_ir::subprocess::run_bounded(&mut cmd, vec![], Duration::from_secs(120), 2 << 20)?
                .ok_or_else(|| EngineError::Compile("DXC timeout".into()))?;
        if !run.status.success() {
            return Err(EngineError::Compile(
                String::from_utf8_lossy(&run.stderr).into_owned(),
            ));
        }
        scan::artifact(e, ctx, Dxil, out)
    }
}
pub(crate) fn compiled_shader(path: &Path) -> bool {
    path.file_name().is_some_and(|n| {
        n.to_string_lossy()
            .to_ascii_lowercase()
            .starts_with("compiled-")
    }) && path.parent().and_then(Path::file_name).is_some_and(|n| {
        n.eq_ignore_ascii_case("Temp") || n.eq_ignore_ascii_case("CompiledShaders")
    })
}

#[derive(Default)]
struct Section<'a> {
    sub: usize,
    pass: usize,
    tags: Vec<String>,
    api: String,
    stage: String,
    lines: Vec<(usize, &'a str)>,
}

fn marker(line: &str, word: &str) -> bool {
    line.strip_prefix(word)
        .is_some_and(|s| s.is_empty() || s.starts_with([' ', '\t', '{', ':']))
}

fn stage_macro(s: &str) -> Option<ShaderStage> {
    match s {
        "VERTEX" | "vp" | "vertex" => Some(ShaderStage::Vs),
        "FRAGMENT" | "fp" | "fragment" => Some(ShaderStage::Ps),
        "COMPUTE" | "cp" | "kernel" => Some(ShaderStage::Cs),
        _ => None,
    }
}
fn tokens(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
}

pub(crate) fn split(e: &ShaderDumpEntry, text: &str) -> Vec<ShaderDumpEntry> {
    let mut chunk = Section::default();
    let mut out = vec![];
    for (i, raw) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = raw.trim();
        let header = line
            .trim_start_matches('/')
            .trim_start()
            .trim_start_matches('-')
            .trim_start();
        let keywords = ["Keywords", "Global Keywords", "Local Keywords"]
            .iter()
            .find(|k| marker(header, k));
        if marker(header, "SubShader")
            || marker(header, "Pass")
            || keywords.is_some()
            || marker(header, "Program")
            || marker(header, "SubProgram")
            || header.contains(" shader for \"")
        {
            let had_code = chunk.lines.iter().any(|(_, l)| source_line(l));
            if had_code {
                chunk.emit(e, &mut out);
            }
            if marker(header, "SubShader") {
                chunk = Section {
                    sub: chunk.sub + 1,
                    ..Default::default()
                };
            } else if marker(header, "Pass") {
                chunk = Section {
                    sub: chunk.sub,
                    pass: chunk.pass + 1,
                    ..Default::default()
                };
            } else if let Some(k) = keywords {
                if had_code || *k == "Keywords" {
                    chunk.tags.clear();
                }
                chunk.tags.extend(
                    tokens(&header[k.len()..])
                        .filter(|s| !matches!(*s, "none" | "None" | "no" | "keywords"))
                        .map(String::from),
                );
            } else if marker(header, "Program") {
                chunk.stage = header.split('"').nth(1).unwrap_or_default().to_string();
            } else {
                chunk.api = header
                    .split('"')
                    .nth(1)
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_uppercase();
                if header.contains(" shader for ") {
                    chunk.stage = header
                        .split_whitespace()
                        .next()
                        .unwrap_or_default()
                        .to_ascii_lowercase();
                }
            }
            continue;
        }
        if line.is_empty()
            || line.starts_with("//")
            || line.starts_with("--")
            || marker(line, "Shader")
            || marker(line, "Name")
            || marker(line, "Tags")
            || matches!(
                line,
                "\"" | "GLSLPROGRAM"
                    | "ENDGLSL"
                    | "HLSLPROGRAM"
                    | "ENDHLSL"
                    | "CGPROGRAM"
                    | "ENDCG"
            )
        {
            continue;
        }
        if line == "{" && !chunk.lines.iter().any(|(_, s)| source_line(s)) {
            continue;
        }
        let line = line.strip_prefix('"').unwrap_or(line);
        let line = if line.ends_with("}\"") {
            line.trim_end_matches('"')
        } else {
            line
        };
        chunk.lines.push((i, line));
    }
    chunk.emit(e, &mut out);
    if out.is_empty() {
        out.push(ShaderDumpEntry {
            artifact_kind: UnsupportedSource,
            extracted_source: Some(text.into()),
            ..e.clone()
        });
    }
    out
}

fn source_line(s: &str) -> bool {
    !s.starts_with('#') && !s.is_empty() && s != "{" && s != "}" && !s.starts_with("!!")
}

impl Section<'_> {
    fn emit(&mut self, base: &ShaderDumpEntry, out: &mut Vec<ShaderDumpEntry>) {
        let mut apis = BTreeSet::new();
        let mut stages = BTreeSet::new();
        let mut pragmas = BTreeMap::new();
        for (_, line) in &self.lines {
            if let Some(p) = line.strip_prefix("#pragma ") {
                let mut parts = p.split_whitespace();
                if let (Some(s), Some(name)) = (parts.next(), parts.next()) {
                    if let Some(stage) = stage_macro(s) {
                        pragmas.insert(stage.as_str(), name);
                        stages.insert(s);
                    } else if matches!(
                        s,
                        "multi_compile" | "shader_feature" | "shader_feature_local"
                    ) {
                        self.tags.push(format!("pragma={p}"));
                    }
                }
            }
            if line.starts_with("#if") || line.starts_with("#elif") {
                for t in tokens(line) {
                    if let Some(api) = t.strip_prefix("SHADER_API_") {
                        apis.insert(api);
                    }
                    if matches!(t, "VERTEX" | "FRAGMENT" | "COMPUTE") {
                        stages.insert(t);
                    }
                }
            }
        }
        if apis.is_empty() {
            apis.insert(&self.api);
        }
        if stages.is_empty() {
            stages.insert(&self.stage);
        }
        let mut seen = BTreeSet::new();
        let start = out.len();
        for api in apis {
            for &st in &stages {
                let stage = stage_macro(st).unwrap_or(base.stage);
                let projected = self.project(api, stage);
                let (src, unsupported) = match projected {
                    Some(s) => (s, false),
                    None => (String::new(), true),
                };
                if !unsupported && !src.lines().any(source_line) {
                    continue;
                }
                if !seen.insert((api, stage.as_str(), sv_ir::sha256_hex(src.as_bytes()))) {
                    continue;
                }
                let mut job = base.clone();
                job.logical_name = format!(
                    "{}/SubShader{}/Pass{}",
                    base.logical_name, self.sub, self.pass
                );
                job.platform = api.into();
                job.variant_tags.extend(self.tags.clone());
                job.variant_tags.sort();
                job.variant_tags.dedup();
                job.stage = stage;
                let entry = pragmas.get(stage.as_str()).copied().unwrap_or("main");
                job.entry_point = entry.into();
                job.artifact_kind = if unsupported {
                    UnsupportedSource
                } else if src
                    .lines()
                    .any(|l| l.starts_with("#version") && l.contains(" es"))
                    && src.contains("main")
                {
                    if stage == ShaderStage::Unknown {
                        job.stage = if src.contains("gl_Position") {
                            ShaderStage::Vs
                        } else if src.contains("local_size_x") {
                            ShaderStage::Cs
                        } else {
                            ShaderStage::Ps
                        };
                    }
                    job.entry_point = "main".into();
                    Gles
                } else if src.contains("metal_stdlib")
                    || src.contains("fragment ")
                    || src.contains("vertex ")
                    || src.contains("kernel ")
                {
                    let meta = sv_msl_frontend::MslMetadata {
                        entry_point: pragmas.get(stage.as_str()).map(|n| n.to_string()),
                        ..Default::default()
                    };
                    if let Ok(module) = sv_msl_frontend::parse_msl_source_bytes(
                        src.as_bytes(),
                        "variant.metal",
                        meta,
                    ) {
                        if let Some(f) = module.entry_function() {
                            job.entry_point = f.name.clone();
                            job.stage = f.stage.unwrap_or(stage);
                        }
                    }
                    Msl
                } else if src.contains("#version 450") && src.contains("local_size_x") {
                    job.stage = ShaderStage::Cs;
                    job.entry_point = "main".into();
                    GlslSource
                } else if (src.contains("SV_")
                    || src.contains("numthreads")
                    || pragmas.contains_key(stage.as_str()))
                    && src.contains('(')
                    && stage != ShaderStage::Unknown
                {
                    job.shader_model = Some(format!("{}_6_0", stage.as_str()));
                    HlslSource
                } else {
                    UnsupportedSource
                };
                job.source_map = scan::lines(&src);
                if let Some(path) = &job.source_path {
                    job.source_map.insert(
                        0,
                        SourceLineMapping {
                            pp_line: 1,
                            file: path.to_string_lossy().into_owned(),
                            line: 1,
                        },
                    );
                }
                job.extracted_source = Some(src);
                out.push(job);
            }
        }
        if start == out.len() && self.lines.iter().any(|(_, s)| source_line(s)) {
            out.push(ShaderDumpEntry {
                artifact_kind: UnsupportedSource,
                extracted_source: Some(String::new()),
                ..base.clone()
            });
        }
        self.lines.clear();
    }

    // Evaluate only a small, explicit subset of the preprocessor. Preserve
    // physical line numbers and fail closed on unrecognized active guards.
    fn project(&self, api: &str, stage: ShaderStage) -> Option<String> {
        let mut stack = Vec::new();
        let mut active = true;
        let mut depth = 0;
        let mut output = String::new();
        let mut next = 0;
        for &(i, raw) in &self.lines {
            let line = raw.split("//").next().unwrap_or_default().trim_end();
            if let Some(s) = line.strip_prefix('#') {
                let mut parts = s.split_whitespace();
                let cmd = parts.next().unwrap_or_default();
                let expr = s.trim_start()[cmd.len()..].trim();
                match cmd {
                    "if" | "ifdef" | "ifndef" => {
                        let enabled =
                            active && (self.condition(expr, api, stage)? ^ (cmd == "ifndef"));
                        stack.push((active, enabled, false));
                        active = enabled;
                        continue;
                    }
                    "elif" | "else" => {
                        let (parent, taken, closed) = stack.last_mut()?;
                        if *closed {
                            return None;
                        }
                        *closed = cmd == "else";
                        active =
                            *parent && !*taken && (*closed || self.condition(expr, api, stage)?);
                        *taken |= active;
                        continue;
                    }
                    "endif" => {
                        active = stack.pop()?.0;
                        continue;
                    }
                    "pragma" => continue,
                    _ => {}
                }
            }
            if !active || line.starts_with("!!") || (line == "}" && depth == 0) {
                continue;
            }
            if !line.starts_with('#') {
                depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
                if depth < 0 {
                    return None;
                }
            }
            output.extend(std::iter::repeat_n('\n', i - next));
            output.push_str(raw);
            output.push('\n');
            next = i + 1;
        }
        (stack.is_empty() && depth == 0).then_some(output)
    }

    fn condition(&self, expr: &str, api: &str, stage: ShaderStage) -> Option<bool> {
        let mut result = false;
        for or in expr.split("||") {
            let mut all = true;
            for and in or.split("&&") {
                let test = and.trim();
                let neg = test.starts_with('!');
                let term = test.trim_start_matches('!').trim();
                let name = term.strip_prefix("defined").unwrap_or(term).trim();
                let name = name
                    .strip_prefix('(')
                    .and_then(|s| s.strip_suffix(')'))
                    .unwrap_or(name)
                    .trim();
                if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    return None;
                }
                let value = if let Some(s) = name.strip_prefix("SHADER_API_") {
                    api == s
                } else if let Some(st) = stage_macro(name) {
                    stage == st
                } else if name == "0" {
                    false
                } else if name == "1" || self.tags.iter().any(|t| t == name) {
                    true
                } else {
                    return None;
                };
                all &= value ^ neg;
            }
            result |= all;
        }
        Some(result)
    }
}
