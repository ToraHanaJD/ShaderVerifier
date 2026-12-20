#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable
    )
)]
//! Verification-only WGSL and Godot compute translation. Never use the resulting
//! module as a robust-access implementation for execution on the GPU.
mod subgroup;

use naga::{
    back::spv::{self, SourceLanguage},
    proc::{BoundsCheckPolicies, BoundsCheckPolicy::Unchecked},
    valid::{Capabilities, ValidationFlags, Validator},
    ShaderStage as Stage, Statement,
};
use std::path::Path;
use sv_ir::ShaderStage;
use sv_spirv_frontend::{
    lower_spirv_to_core_ir, SourceMapResolver, SpirvLowerOptions, SpirvModuleView,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Pass 1: {message}")]
    Invalid {
        message: String,
        line: u32,
        col: u32,
    },
    #[error("select a single entry with --entry (available: {0})")]
    Entry(String),
    #[error("SPIR-V writer: {0}")]
    Emit(#[from] spv::Error),
    #[error(transparent)]
    Spirv(#[from] sv_spirv_frontend::SpirvError),
}
fn diagnostic(message: String, loc: Option<naga::SourceLocation>) -> Error {
    Error::Invalid {
        message,
        line: loc.map_or(0, |l| l.line_number),
        col: loc.map_or(0, |l| l.line_position),
    }
}
fn parse_wgsl(source: &str, path: &Path) -> Result<naga::Module, Error> {
    naga::front::wgsl::parse_str(source).map_err(|e| {
        diagnostic(
            e.emit_to_string_with_path(source, &path.to_string_lossy()),
            e.location(source),
        )
    })
}
pub fn entry_points(source: &str, path: &Path) -> Result<Vec<(String, ShaderStage)>, Error> {
    let module = parse_wgsl(&subgroup::wgsl(source.trim_start_matches('\u{feff}')), path)?;
    Ok(module
        .entry_points
        .into_iter()
        .map(|ep| {
            (
                ep.name,
                match ep.stage {
                    Stage::Compute => ShaderStage::Cs,
                    Stage::Fragment => ShaderStage::Ps,
                    Stage::Vertex => ShaderStage::Vs,
                    _ => ShaderStage::Unknown,
                },
            )
        })
        .collect())
}

pub fn compile_wgsl(source: &str, path: &Path, entry: Option<&str>) -> Result<Vec<u8>, Error> {
    let source = source.trim_start_matches('\u{feff}');
    let start = source.len();
    let source = subgroup::wgsl(source);
    emit(
        parse_wgsl(&source, path)?,
        &source,
        path,
        entry,
        SourceLanguage::WGSL,
        start..source.len(),
    )
}

pub fn lower_wgsl_to_core_ir(
    source: &str,
    path: &Path,
    options: &SpirvLowerOptions,
) -> Result<sv_ir::CoreSsaIr, Error> {
    let bytes = compile_wgsl(source, path, options.entry_name.as_deref())?;
    let view = SpirvModuleView::from_bytes(&bytes)?;
    Ok(lower_spirv_to_core_ir(
        &view,
        &SourceMapResolver::empty(view.sha256.clone()),
        options,
    )?)
}

pub fn compile_godot_compute(source: &str, path: &Path) -> Result<Vec<u8>, Error> {
    let mut glsl = String::new();
    for line in source.trim_start_matches('\u{feff}').split_inclusive('\n') {
        if line.trim_start().starts_with("#[compute]") || line.trim_start().starts_with("#line ") {
            // Godot's virtual #line names are resolved after SPIR-V emission.
            glsl.push('\n');
        } else {
            glsl.push_str(line)
        }
    }
    let declarations = subgroup::glsl(&mut glsl);
    let opts = naga::front::glsl::Options::from(Stage::Compute);
    let module = naga::front::glsl::Frontend::default()
        .parse(&opts, &glsl)
        .map_err(|e| {
            diagnostic(
                e.emit_to_string_with_path(&glsl, &path.to_string_lossy()),
                e.errors.first().and_then(|err| err.location(&glsl)),
            )
        })?;
    emit(
        module,
        &glsl,
        path,
        Some("main"),
        SourceLanguage::GLSL,
        declarations,
    )
}

// Naga attaches OpLine to statements. Give every expression its own range
// and mark return stores (including constant returns) with an empty emit.
fn refine_lines(block: &mut naga::Block, exprs: &naga::Arena<naga::Expression>, glsl: bool) {
    for (mut stmt, span) in std::mem::take(block).span_into_iter() {
        match &mut stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    let loc = exprs.get_span(h);
                    block.push(
                        Statement::Emit(naga::Range::new_from_bounds(h, h)),
                        if loc.is_defined() { loc } else { span },
                    );
                }
                continue;
            }
            Statement::Return { value: Some(_) } if span.is_defined() => {
                block.push(
                    Statement::Emit(naga::Range::from_index_range(0..0, exprs)),
                    span,
                );
            }
            // GLSL 450 barrier() synchronizes workgroup invocations and
            // shared memory. The GLSL parser sets all flags, including subgroup.
            Statement::ControlBarrier(flags) if glsl && flags.is_all() => {
                *flags = naga::Barrier::WORK_GROUP
            }
            Statement::Block(b) => refine_lines(b, exprs, glsl),
            Statement::If { accept, reject, .. } => {
                refine_lines(accept, exprs, glsl);
                refine_lines(reject, exprs, glsl);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    refine_lines(&mut case.body, exprs, glsl)
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                refine_lines(body, exprs, glsl);
                refine_lines(continuing, exprs, glsl);
            }
            _ => {}
        }
        block.push(stmt, span);
    }
}

fn emit(
    mut module: naga::Module,
    source: &str,
    path: &Path,
    entry: Option<&str>,
    language: SourceLanguage,
    declarations: std::ops::Range<usize>,
) -> Result<Vec<u8>, Error> {
    let stubs = subgroup::mark(&mut module, declarations)?;
    for f in module
        .functions
        .iter_mut()
        .map(|(_, f)| f)
        .chain(module.entry_points.iter_mut().map(|ep| &mut ep.function))
    {
        refine_lines(
            &mut f.body,
            &f.expressions,
            language == SourceLanguage::GLSL,
        );
    }
    let info = Validator::new(
        ValidationFlags::all(),
        Capabilities::default() | Capabilities::SUBGROUP | Capabilities::SUBGROUP_BARRIER,
    )
    .validate(&module)
    .map_err(|e| {
        diagnostic(
            e.emit_to_string_with_path(source, &path.to_string_lossy()),
            e.location(source),
        )
    })?;
    let mut entries = module
        .entry_points
        .iter()
        .filter(|ep| entry.is_none_or(|n| ep.name == n));
    let ep = entries
        .next()
        .filter(|_| entries.next().is_none())
        .ok_or_else(|| {
            Error::Entry(
                module
                    .entry_points
                    .iter()
                    .map(|ep| ep.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
            )
        })?;
    let pipeline = spv::PipelineOptions {
        shader_stage: ep.stage,
        entry_point: ep.name.clone(),
    };
    let file_name = path.to_string_lossy();
    let options = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::DEBUG | spv::WriterFlags::LABEL_VARYINGS,
        debug_info: Some(spv::DebugInfo {
            source_code: source,
            file_name: &file_name,
            language,
        }),
        bounds_check_policies: BoundsCheckPolicies {
            index: Unchecked,
            buffer: Unchecked,
            image_load: Unchecked,
            binding_array: Unchecked,
        },
        // Neither insert a synthetic barrier nor replace zero divisors with 1.
        zero_initialize_workgroup_memory: if language == SourceLanguage::WGSL {
            spv::ZeroInitializeWorkgroupMemoryMode::Native
        } else {
            spv::ZeroInitializeWorkgroupMemoryMode::None
        },
        emit_int_div_checks: false,
        force_loop_bounding: false,
        ..Default::default()
    };
    let words = spv::write_vec(&module, &info, &options, Some(&pipeline))?;
    let workgroup = module
        .global_variables
        .iter()
        .any(|(_, v)| v.space == naga::AddressSpace::WorkGroup);
    let words = subgroup::finish(words, &stubs, workgroup)?;
    Ok(words.into_iter().flat_map(u32::to_le_bytes).collect())
}
