use super::*;

pub struct GodotAdapter;
impl EngineAdapter for GodotAdapter {
    fn default_domain_contract_paths(&self, root: &Path) -> Vec<PathBuf> {
        vec![root.join("engines/godot/contracts/godot_viewport_domain.json")]
    }
    fn info(&self) -> EngineAdapterInfo {
        EngineAdapterInfo {
            kind: EngineKind::Godot,
            name: "Godot 4",
            support: SupportLevel::Full,
            frontends: &[ShaderArtifactKind::Spirv, ShaderArtifactKind::Gles],
            default_profile: Some("profiles/godot4-default.json"),
        }
    }

    fn compile_if_needed(
        &self,
        e: &ShaderDumpEntry,
        ctx: &CompileContext,
    ) -> Result<CompiledArtifact, EngineError> {
        if let Some(path) = &e.source_path {
            if e.artifact_kind == ShaderArtifactKind::GlslSource {
                if path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gdshader"))
                {
                    return Err(EngineError::Compile(format!(
                        "{} requires an exported .spv or GLES3 shader",
                        path.display()
                    )));
                }
                return scan::naga_artifact(e, ctx, path);
            }
            if e.artifact_kind == ShaderArtifactKind::Gles {
                let text = std::fs::read_to_string(path)?;
                if !text.lines().any(|l| l.trim_start().starts_with("#version"))
                    && text.contains("precision ")
                {
                    std::fs::create_dir_all(&ctx.out_dir)?;
                    let mut patched = e.clone();
                    for m in &mut patched.source_map {
                        m.pp_line += 1;
                    }
                    patched.source_map.insert(
                        0,
                        SourceLineMapping {
                            pp_line: 2,
                            line: 1,
                            file: path.to_string_lossy().into_owned(),
                        },
                    );
                    let output = ctx.out_dir.join("compatibility.glsl");
                    std::fs::write(&output, format!("#version 300 es\n{text}"))?;
                    return scan::artifact(&patched, ctx, e.artifact_kind, output);
                }
            }
        }
        generic::GenericAdapter.compile_if_needed(e, ctx)
    }
}

pub(crate) fn describe(e: &mut ShaderDumpEntry, text: &str) {
    if e.artifact_kind == ShaderArtifactKind::Gles {
        let has = |prefix: &str| {
            text.trim_start_matches('\u{feff}')
                .lines()
                .any(|l| l.trim_start().starts_with(prefix))
        };
        if has("#[compute]")
            || has("#version 450")
            || (!has("#version 3") && text.contains("local_size_x"))
        {
            e.artifact_kind = ShaderArtifactKind::GlslSource;
            e.stage = ShaderStage::Cs;
        } else if e.stage == ShaderStage::Unknown && text.contains("precision ") {
            e.stage = ShaderStage::Ps;
        }
    }
    if !e
        .source_path
        .as_ref()
        .and_then(|p| p.extension())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gdshader"))
    {
        return;
    }
    let mut in_comment = false;
    let mut code = String::new();
    for line in text.trim_start_matches('\u{feff}').lines() {
        let mut rest = line;
        while !rest.is_empty() {
            if in_comment {
                if let Some((_, tail)) = rest.split_once("*/") {
                    in_comment = false;
                    rest = tail;
                } else {
                    break;
                }
            } else if let Some(pos) = rest.find('/') {
                code.push_str(&rest[..pos]);
                rest = &rest[pos..];
                if rest.starts_with("//") {
                    break;
                }
                if let Some(tail) = rest.strip_prefix("/*") {
                    in_comment = true;
                    rest = tail;
                    code.push(' ');
                } else {
                    code.push('/');
                    rest = &rest[1..];
                }
            } else {
                code.push_str(rest);
                break;
            }
        }
        code.push('\n');
    }
    for statement in code
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join(" ")
        .split(';')
    {
        let mut tokens = statement
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty());
        match tokens.next() {
            Some("shader_type") => {
                if let Some(ty @ ("spatial" | "canvas_item" | "particles" | "sky" | "fog")) =
                    tokens.next()
                {
                    e.variant_tags.push(format!("shader_type={ty}"));
                }
            }
            Some("render_mode") => e
                .variant_tags
                .extend(tokens.map(|t| format!("render_mode={t}"))),
            _ => {}
        }
    }
}
