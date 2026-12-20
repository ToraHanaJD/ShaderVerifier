use super::*;
use std::collections::BTreeSet;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CompileOptions {
    pub virtual_mounts: BTreeMap<String, PathBuf>,
    pub extra_defines: Vec<String>,
    pub extra_includes: Vec<PathBuf>,
    /// Local header used only when compiling a source with include directives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prelude: Option<PathBuf>,
}

pub(super) fn valid_define(def: &str) -> bool {
    let (key, value) = def.split_once('=').unwrap_or((def, ""));
    identifier(key)
        && !value.chars().any(|c| {
            c.is_control()
                || matches!(
                    c,
                    '"' | ';' | '&' | '|' | '<' | '>' | '@' | '#' | '\u{2028}' | '\u{2029}'
                )
        })
        && !value.split_whitespace().any(|s| {
            s.starts_with(['/', '-']) && s.as_bytes().get(1).is_some_and(u8::is_ascii_alphabetic)
        })
}

impl CompileOptions {
    pub fn validate(&mut self) -> Result<(), EngineError> {
        for prefix in self.virtual_mounts.keys() {
            let ok = prefix
                .strip_prefix('/')
                .and_then(|s| s.strip_suffix('/'))
                .is_some_and(|s| {
                    s.split('/').all(|p| {
                        !p.is_empty()
                            && p.bytes()
                                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                    })
                });
            if !ok {
                return Err(EngineError::Invalid(format!(
                    "invalid virtual mount {prefix}"
                )));
            }
        }
        for dir in self
            .virtual_mounts
            .values_mut()
            .chain(&mut self.extra_includes)
        {
            if !dir.is_dir()
                || dir.as_os_str().is_empty()
                || dir
                    .to_string_lossy()
                    .chars()
                    .any(|c| c.is_control() || c == '"')
            {
                return Err(EngineError::Invalid(format!(
                    "invalid include directory {}",
                    dir.display()
                )));
            }
            *dir = std::path::absolute(&*dir)?;
        }
        if let Some(path) = &mut self.prelude {
            if !path.is_file()
                || path
                    .to_string_lossy()
                    .chars()
                    .any(|c| c.is_control() || c == '"')
            {
                return Err(EngineError::Invalid(
                    "--ue-prelude requires an existing local header".into(),
                ));
            }
            *path = std::path::absolute(&*path)?;
        }
        for def in &self.extra_defines {
            if !valid_define(def) {
                return Err(EngineError::Invalid(format!("invalid macro {def:?}")));
            }
        }
        Ok(())
    }
}

// Keep byte offsets intact while ignoring comments, including multi-line blocks.
fn include<'a>(line: &'a str, block: &mut bool) -> Option<&'a str> {
    let mut tail = line;
    let mut directive = None;
    let mut quoted = false;
    while !tail.is_empty() {
        if *block {
            let (_, next) = tail.split_once("*/")?;
            tail = next;
            *block = false;
        } else if !quoted && tail.starts_with("//") {
            break;
        } else if !quoted && tail.starts_with("/*") {
            *block = true;
            tail = &tail[2..];
        } else {
            let ch = tail.chars().next()?;
            if directive.is_none() && !ch.is_whitespace() {
                directive = Some(tail);
            }
            if ch == '"' {
                quoted = !quoted;
            }
            tail = &tail[ch.len_utf8()..];
        }
    }
    let rest = directive?
        .strip_prefix('#')?
        .trim_start()
        .strip_prefix("include")?;
    (!rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')).then(|| rest.trim_start())
}

pub(super) fn expanded(text: &str) -> bool {
    let mut comment = false;
    let text = text.trim_start_matches('\u{feff}');
    // DumpShaderDefinesAsCommentedCode cannot override a live include. Such
    // sources still need mount validation before they can reach the compiler.
    !text
        .lines()
        .any(|line| line.contains(['#', '/', '*']) && include(line, &mut comment).is_some())
}

fn checked_path(root: &Path, rel: &str) -> Result<PathBuf, EngineError> {
    if rel.contains(['\\', ':', '"'])
        || rel
            .split('/')
            .any(|p| p.is_empty() || p == "." || p == ".." || p.ends_with(['.', ' ']))
    {
        return Err(EngineError::Invalid(format!("invalid include path {rel}")));
    }
    let path = root.join(rel);
    let io = scan::io_path(&path)?;
    if io.exists()
        && !io
            .canonicalize()?
            .starts_with(scan::io_path(root)?.canonicalize()?)
    {
        return Err(EngineError::Invalid(format!(
            "include escapes mount: {rel}"
        )));
    }
    Ok(path)
}

struct Writer<'a> {
    ctx: &'a CompileContext,
    seen: BTreeSet<PathBuf>,
}

impl Writer<'_> {
    // Materialize rewritten headers privately. Nested virtual includes, relative
    // siblings and cycles guarded by #pragma once all use the same private path.
    fn header(&mut self, root: &Path, rel: &str) -> Result<PathBuf, EngineError> {
        let src = checked_path(root, rel)?;
        let id = sv_ir::sha256_hex(src.to_string_lossy().as_bytes());
        let dest = self
            .ctx
            .out_dir
            .join("includes")
            .join(format!("{id}.hlsli"));
        let io_src = scan::io_path(&src)?;
        if io_src.is_file() && self.seen.insert(src.clone()) {
            if self.seen.len() > 4096 {
                return Err(EngineError::Invalid("too many private headers".into()));
            }
            let text = fs::read_to_string(&io_src)?;
            let body = self.rewrite(&src, &text, Some(root))?;
            fs::create_dir_all(self.ctx.out_dir.join("includes"))?;
            fs::write(&dest, body)?;
        } else if !io_src.is_file() {
            return Ok(src);
        }
        Ok(dest)
    }

    fn resolve(
        &mut self,
        path: &str,
        source: &Path,
        owner: Option<&Path>,
        quoted: bool,
    ) -> Result<Option<PathBuf>, EngineError> {
        if let Some((prefix, root)) = self
            .ctx
            .ue
            .virtual_mounts
            .iter()
            .filter(|(p, _)| path.starts_with(p.as_str()))
            .max_by_key(|(p, _)| p.len())
        {
            return self.header(root, &path[prefix.len()..]).map(Some);
        }
        if let Some(rel) = path.strip_prefix("/Engine/") {
            if rel.starts_with("Generated/") {
                return Err(EngineError::Compile(format!(
                    "missing --virtual-mount /Engine/Generated/=<directory> for {path}"
                )));
            }
            if ["Private/", "Public/", "Shared/"]
                .iter()
                .any(|p| rel.starts_with(p))
            {
                if let Some(root) = &self.ctx.engine_root {
                    return self.header(&root.join("Engine/Shaders"), rel).map(Some);
                }
                return Err(EngineError::Compile(format!(
                    "missing --engine-root for {path}"
                )));
            }
        }
        if path.starts_with(['/', '\\']) || path.contains(':') {
            return Err(EngineError::Invalid(format!(
                "unmapped absolute include {path}"
            )));
        }
        let path = path.replace('\\', "/");
        let parent = source.parent().unwrap_or(Path::new("."));
        let local = owner.unwrap_or(parent);
        let relative = parent.join(&path);
        let rel = relative
            .strip_prefix(local)
            .map_err(|_| EngineError::Invalid("invalid header path".into()))?
            .to_string_lossy()
            .replace('\\', "/");
        if quoted && scan::io_path(&checked_path(local, &rel)?)?.is_file() {
            return self.header(local, &rel).map(Some);
        }
        for dir in self
            .ctx
            .ue
            .virtual_mounts
            .values()
            .chain(&self.ctx.ue.extra_includes)
        {
            if scan::io_path(&checked_path(dir, &path)?)?.is_file() {
                return self.header(dir, &path).map(Some);
            }
        }
        checked_path(local, &path)?;
        Ok(None)
    }

    fn rewrite(
        &mut self,
        source: &Path,
        text: &str,
        owner: Option<&Path>,
    ) -> Result<String, EngineError> {
        let mut body = format!(
            "#line 1 \"{}\"\n",
            source.to_string_lossy().replace('\\', "/")
        );
        let mut block = false;
        for line in text.trim_start_matches('\u{feff}').lines() {
            let mut rewritten = None;
            if let Some(tail) = include(line, &mut block) {
                let quoted = tail.starts_with('"');
                if let Some(inner) = tail.strip_prefix(['"', '<']) {
                    if let Some((path, end)) = inner.split_once(if quoted { '"' } else { '>' }) {
                        if let Some(file) = self.resolve(path.trim(), source, owner, quoted)? {
                            let prefix = &line[..line.len() - tail.len()];
                            rewritten = Some(format!(
                                "{prefix}\"{}\"{end}",
                                file.to_string_lossy().replace('\\', "/")
                            ));
                        }
                    }
                }
            }
            body.push_str(rewritten.as_deref().unwrap_or(line));
            body.push('\n');
        }
        Ok(body)
    }
}

pub(super) fn translation(
    source: &Path,
    text: &str,
    ctx: &CompileContext,
) -> Result<String, EngineError> {
    let mut writer = Writer {
        ctx,
        seen: BTreeSet::new(),
    };
    let mut unit = String::new();
    if let Some(header) = &ctx.ue.prelude {
        // Reuse the normal include resolver for relative and virtual references.
        // The following source gets its own #line directive in rewrite().
        let path = std::path::absolute(header)?;
        let parent = path
            .parent()
            .ok_or_else(|| EngineError::Invalid("invalid UE prelude directory".into()))?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| EngineError::Invalid("invalid UE prelude filename".into()))?;
        if !scan::io_path(&path)?.is_file() {
            return Err(EngineError::Compile("missing UE prelude header".into()));
        }
        let private = writer.header(parent, name)?;
        unit = format!(
            "#include \"{}\"\n",
            private.to_string_lossy().replace('\\', "/")
        );
    }
    unit.push_str(&writer.rewrite(source, text, None)?);
    Ok(unit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comments_and_dump_marker() {
        assert!(expanded("/*\n#include <a>\n*/\n// #include \"b\""));
        assert!(expanded(
            "#line 1 \"DumpShaderDefinesAsCommentedCode\"\nfloat x;"
        ));
        assert!(!expanded("/*hello*/ # include \"a\""));
        assert!(valid_define("NAME=two words"));
        for s in ["2X=1", "X\nY", "X=0 -Fo file", "X=0&echo", "X=@file"] {
            assert!(!valid_define(s));
        }
    }
}
