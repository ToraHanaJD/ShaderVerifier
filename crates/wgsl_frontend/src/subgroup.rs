//! Naga 31 recognizes WGSL collectives and GLSL subgroup inputs. For the
//! remaining signatures use typed calls during validation and replace those
//! calls with SPIR-V instructions before exposing the module to any consumer.
use super::*;
use rspirv::{
    binary::Assemble,
    dr::{self, Instruction, Operand},
    spirv::{Capability, GroupOperation, Op},
};
use std::{collections::BTreeMap, ops::Range};

const COUNTS: [&str; 3] = [
    "subgroupBallotBitCount",
    "subgroupBallotInclusiveBitCount",
    "subgroupBallotExclusiveBitCount",
];

fn identifiers(source: &str) -> impl Iterator<Item = &str> {
    source
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
}

fn in_line_comment(source: &str, pos: usize) -> bool {
    let line_start = source[..pos].rfind('\n').map_or(0, |i| i + 1);
    source[line_start..pos].contains("//")
}

fn has_call(source: &str, name: &str) -> bool {
    source.match_indices(name).any(|(pos, _)| {
        !in_line_comment(source, pos)
            && !source[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
            && source[pos + name.len()..].trim_start().starts_with('(')
    })
}

pub(super) fn wgsl(source: &str) -> String {
    // Keep byte positions and newlines of every user expression.
    let mut text = source.to_owned();
    let mut enabled = false;
    // Only erase standalone enable directives outside line comments. Retain
    // unrelated directives and comments, which may include other extension names.
    for (begin, _) in source.match_indices("enable") {
        if in_line_comment(source, begin)
            || source[..begin]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
        {
            continue;
        }
        let after = &source[begin + 6..];
        if after.len() == after.trim_start().len() {
            continue;
        }
        if let Some(end) = after
            .trim_start()
            .strip_prefix("subgroups")
            .and_then(|s| s.trim_start().strip_prefix(';'))
        {
            let stop = source.len() - end.len();
            let spaces = source[begin..stop]
                .chars()
                .map(|c| if c.is_whitespace() { c } else { ' ' })
                .collect::<String>();
            text.replace_range(begin..stop, &spaces);
            enabled = true;
        }
    }
    if enabled {
        if has_call(source, "subgroupElect") {
            text.push_str("\nfn subgroupElect()->bool{return false;}");
        }
        for name in COUNTS {
            if has_call(source, name) {
                text.push_str(&format!("\nfn {name}(bits:vec4<u32>)->u32{{return 0u;}}"));
            }
        }
    }
    text
}

pub(super) fn glsl(source: &mut String) -> Range<usize> {
    if !source.lines().any(|l| {
        l.trim_start().starts_with("#extension")
            && l.contains("GL_KHR_shader_subgroup_")
            && matches!(
                l.split_once(':')
                    .and_then(|(_, s)| s.split_whitespace().next()),
                Some("enable" | "require")
            )
    }) {
        return 0..0;
    }
    let mut declarations = String::new();
    for name in COUNTS.into_iter().chain([
        "subgroupElect",
        "subgroupAny",
        "subgroupAll",
        "subgroupBallot",
        "subgroupBroadcast",
        "subgroupBroadcastFirst",
        "subgroupAdd",
        "subgroupInclusiveAdd",
        "subgroupExclusiveAdd",
        "subgroupMin",
        "subgroupMax",
        "subgroupAnd",
        "subgroupOr",
        "subgroupXor",
    ]) {
        if !identifiers(source).any(|s| s == name) {
            continue;
        }
        declarations.push_str(&match name {
            "subgroupElect" => "bool subgroupElect(){return false;}".into(),
            "subgroupAny" | "subgroupAll" => format!("bool {name}(bool p){{return p;}}"),
            "subgroupBallot" => "uvec4 subgroupBallot(bool p){return uvec4(0u);}".into(),
            n if COUNTS.contains(&n) => format!("uint {name}(uvec4 v){{return 0u;}}"),
            _ => {
                let idx = if name == "subgroupBroadcast" {
                    ",uint i"
                } else {
                    ""
                };
                let mut s = String::new();
                for t in ["uint", "int", "float", "bool"] {
                    if (t == "bool" && !name.starts_with("subgroupBroadcast"))
                        || (t == "float"
                            && matches!(name, "subgroupAnd" | "subgroupOr" | "subgroupXor"))
                    {
                        continue;
                    }
                    s.push_str(&format!("{t} {name}({t} v{idx}){{return v;}}"));
                }
                s
            }
        });
    }
    // Keep the original line numbers, including Godot virtual file markers.
    if let Some(pos) = source
        .find("#version")
        .and_then(|i| source[i..].find('\n').map(|n| i + n + 1))
    {
        // Insert before the first declaration after the preprocessor directives.
        if let Some(offset) = source[pos..]
            .split_inclusive('\n')
            .scan(pos, |at, line| {
                let start = *at;
                *at += line.len();
                Some((start, line.trim_start()))
            })
            .find(|(_, line)| !line.is_empty() && !line.starts_with(['#', '/']))
            .map(|(at, _)| at)
        {
            source.insert_str(offset, &declarations);
            return offset..offset + declarations.len();
        }
    }
    0..0
}

// Only generated declaration spans can introduce intrinsics. Names containing
// dots cannot be source-language function identifiers. A missing debug binding
// must fail translation before any placeholder body can reach the verifier.
pub(super) fn mark(
    module: &mut naga::Module,
    range: Range<usize>,
) -> Result<BTreeMap<String, String>, Error> {
    let mut stubs = BTreeMap::new();
    if range.is_empty() {
        return Ok(stubs);
    }
    let generated = module
        .functions
        .iter()
        .filter_map(|(h, _)| {
            let span = module.functions.get_span(h).to_range()?;
            range.contains(&span.start).then_some(h)
        })
        .collect::<Vec<_>>();
    for h in generated {
        let key = format!("sv.subgroup.{}", h.index());
        let name = module.functions[h]
            .name
            .replace(key.clone())
            .ok_or_else(|| diagnostic("missing subgroup declaration".into(), None))?;
        if operation(&name, false, false).is_none() {
            return Err(diagnostic("unknown subgroup declaration".into(), None));
        }
        stubs.insert(key, name);
    }
    if stubs.is_empty() {
        return Err(diagnostic(
            "missing typed subgroup declarations".into(),
            None,
        ));
    }
    Ok(stubs)
}

fn operation(
    name: &str,
    signed: bool,
    float: bool,
) -> Option<(Op, Capability, Option<GroupOperation>)> {
    use self::Capability::{
        GroupNonUniform, GroupNonUniformArithmetic as Arithmetic, GroupNonUniformBallot as Ballot,
        GroupNonUniformVote as Vote,
    };
    use GroupOperation::{ExclusiveScan, InclusiveScan, Reduce};
    use Op::*;
    let mode = if name.contains("Exclusive") {
        ExclusiveScan
    } else if name.contains("Inclusive") {
        InclusiveScan
    } else {
        Reduce
    };
    Some(match name {
        "subgroupElect" => (GroupNonUniformElect, GroupNonUniform, None),
        "subgroupAny" => (GroupNonUniformAny, Vote, None),
        "subgroupAll" => (GroupNonUniformAll, Vote, None),
        "subgroupBallot" => (GroupNonUniformBallot, Ballot, None),
        "subgroupBroadcastFirst" => (GroupNonUniformBroadcastFirst, Ballot, None),
        "subgroupBroadcast" => (GroupNonUniformBroadcast, Ballot, None),
        n if COUNTS.contains(&n) => (GroupNonUniformBallotBitCount, Ballot, Some(mode)),
        _ => {
            let op = match name {
                "subgroupAdd" | "subgroupExclusiveAdd" | "subgroupInclusiveAdd" => {
                    if float {
                        GroupNonUniformFAdd
                    } else {
                        GroupNonUniformIAdd
                    }
                }
                "subgroupMin" => {
                    if float {
                        GroupNonUniformFMin
                    } else if signed {
                        GroupNonUniformSMin
                    } else {
                        GroupNonUniformUMin
                    }
                }
                "subgroupMax" => {
                    if float {
                        GroupNonUniformFMax
                    } else if signed {
                        GroupNonUniformSMax
                    } else {
                        GroupNonUniformUMax
                    }
                }
                "subgroupAnd" => GroupNonUniformBitwiseAnd,
                "subgroupOr" => GroupNonUniformBitwiseOr,
                "subgroupXor" => GroupNonUniformBitwiseXor,
                _ => return None,
            };
            (op, Arithmetic, Some(mode))
        }
    })
}

// Naga also decorates tightly packed workgroup arrays with ArrayStride.
// Vulkan reserves this for explicit layouts. Remove the redundant stride
// only for standalone four-byte integer arrays used solely in Workgroup.
fn implicit_workgroup_layout(m: &mut dr::Module) {
    use rspirv::spirv::{Decoration, StorageClass};
    use Operand::{IdRef, LiteralBit32};
    let mut words = std::collections::BTreeSet::new();
    let mut arrays = std::collections::BTreeSet::new();
    let mut shared = std::collections::BTreeSet::new();
    let mut other = std::collections::BTreeSet::new();
    for i in &m.types_global_values {
        let Some(id) = i.result_id else { continue };
        match (i.class.opcode, i.operands.as_slice()) {
            (Op::TypeInt, [LiteralBit32(32), _]) => {
                words.insert(id);
            }
            (Op::TypeArray, [IdRef(elem), _]) if words.contains(elem) => {
                arrays.insert(id);
            }
            (Op::TypePointer, [Operand::StorageClass(StorageClass::Workgroup), IdRef(elem)]) => {
                shared.insert(*elem);
            }
            (Op::TypePointer | Op::TypeArray | Op::TypeRuntimeArray | Op::TypeStruct, operands) => {
                other.extend(operands.iter().filter_map(|o| {
                    if let IdRef(id) = o {
                        Some(*id)
                    } else {
                        None
                    }
                }));
            }
            _ => {}
        }
    }
    m.annotations.retain(|i| {
        !matches!((i.class.opcode,i.operands.as_slice()),
        (Op::Decorate,[IdRef(t),Operand::Decoration(Decoration::ArrayStride),LiteralBit32(4)])
            if arrays.contains(t)&&shared.contains(t)&&!other.contains(t))
    });
}

pub(super) fn finish(
    words: Vec<u32>,
    stubs: &BTreeMap<String, String>,
    workgroup: bool,
) -> Result<Vec<u32>, Error> {
    use Operand::{IdRef, IdScope, LiteralBit32, LiteralString};
    if stubs.is_empty() && !workgroup {
        return Ok(words);
    }
    let invalid = || diagnostic("incomplete subgroup instruction signature".into(), None);
    let mut m = dr::load_words(&words).map_err(|_| invalid())?;
    if workgroup {
        implicit_workgroup_layout(&mut m);
    }
    if stubs.is_empty() {
        return Ok(m.assemble());
    }
    let names: BTreeMap<_, _> = m
        .debug_names
        .iter()
        .filter_map(|i| match i.operands.as_slice() {
            [IdRef(id), LiteralString(key)] => Some((*id, stubs.get(key)?.as_str())),
            _ => None,
        })
        .collect();
    if names.len() != stubs.len() {
        return Err(invalid());
    }
    let types = &mut m.types_global_values;
    let header = m.header.as_mut().ok_or_else(invalid)?;
    let mut fresh = || {
        let id = header.bound;
        header.bound += 1;
        id
    };
    let uint = types
        .iter()
        .find(|i| {
            i.class.opcode == Op::TypeInt && i.operands == [LiteralBit32(32), LiteralBit32(0)]
        })
        .and_then(|i| i.result_id)
        .unwrap_or_else(|| {
            let id = fresh();
            types.push(Instruction::new(
                Op::TypeInt,
                None,
                Some(id),
                vec![LiteralBit32(32), LiteralBit32(0)],
            ));
            id
        });
    let scope = fresh();
    types.push(Instruction::new(
        Op::Constant,
        Some(uint),
        Some(scope),
        vec![LiteralBit32(rspirv::spirv::Scope::Subgroup as u32)],
    ));
    for inst in m
        .functions
        .iter_mut()
        .flat_map(|f| &mut f.blocks)
        .flat_map(|b| &mut b.instructions)
    {
        if inst.class.opcode != Op::FunctionCall {
            continue;
        }
        let [IdRef(target), args @ ..] = inst.operands.as_slice() else {
            return Err(invalid());
        };
        let Some(name) = names.get(target) else {
            continue;
        };
        let t = types
            .iter()
            .find(|t| t.result_id == inst.result_type)
            .ok_or_else(invalid)?;
        let signed = t.class.opcode == Op::TypeInt && t.operands.last() == Some(&LiteralBit32(1));
        let (opcode, cap, mode) =
            operation(name, signed, t.class.opcode == Op::TypeFloat).ok_or_else(invalid)?;
        if opcode == Op::GroupNonUniformBroadcast
            && !types.iter().any(|i| {
                i.class.opcode == Op::Constant && i.result_id.map(IdRef).as_ref() == args.last()
            })
        {
            return Err(diagnostic(
                "SPIR-V 1.3 subgroupBroadcast requires a constant lane".into(),
                None,
            ));
        }
        let mut operands = vec![IdScope(scope)];
        operands.extend(mode.map(Operand::GroupOperation));
        operands.extend_from_slice(args);
        *inst = Instruction::new(opcode, inst.result_type, inst.result_id, operands);
        if !m
            .capabilities
            .iter()
            .any(|i| i.operands == [Operand::Capability(cap)])
        {
            m.capabilities.push(Instruction::new(
                Op::Capability,
                None,
                None,
                vec![Operand::Capability(cap)],
            ));
        }
    }
    Ok(m.assemble())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sv_ir::IrOp;
    #[test]
    fn wgsl_and_glsl_subgroups() {
        let wgsl = r#"enable subgroups;
@group(0) @binding(0) var<storage,read_write> outbuf:array<u32,32>;
@compute @workgroup_size(32) fn main(@builtin(subgroup_invocation_id) lane:u32, @builtin(subgroup_size) size:u32){
let x=subgroupBallot(lane<size);
let n=subgroupBallotBitCount(x);
let f=subgroupElect();
outbuf[lane]=subgroupAdd(select(0u,n,f));
}"#;
        let glsl = r#"#[compute]
#version 450
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
layout(local_size_x=32) in;
layout(set=0,binding=0,std430) buffer B{uint data[32];} dst;
void main(){
uint x=gl_SubgroupInvocationID;
uvec4 votes=subgroupBallot(x<gl_SubgroupSize);
uint n=subgroupBallotBitCount(votes);
dst.data[x]=subgroupAdd(n);
}"#;
        for bytes in [
            compile_wgsl(wgsl, Path::new("case.wgsl"), None),
            compile_godot_compute(glsl, Path::new("case.glsl")),
        ] {
            let bytes = bytes.unwrap();
            let view = SpirvModuleView::from_bytes(&bytes).unwrap();
            assert_eq!(view.module.header.as_ref().unwrap().version, 0x10300);
            let ir = lower_spirv_to_core_ir(
                &view,
                &SourceMapResolver::empty(view.sha256.clone()),
                &SpirvLowerOptions {
                    unit_id: "compute".into(),
                    entry_name: None,
                    fp_mode_override: None,
                },
            )
            .unwrap();
            let waves: Vec<_> = ir
                .entry_function()
                .unwrap()
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .filter_map(|i| {
                    if let IrOp::WaveOp { intrinsic, .. } = i.op {
                        Some(intrinsic.unwrap())
                    } else {
                        None
                    }
                })
                .collect();
            use sv_ir::WaveIntrinsic::*;
            assert!(waves.contains(&Ballot));
            assert!(waves.contains(&BallotBitCount));
            assert!(waves.contains(&Sum));
            assert!(!view.inst_oplines.is_empty());
        }
    }

    #[test]
    fn subgroup_barrier_and_workgroup_layout_keep_storage_stride() {
        use rspirv::spirv::Decoration;
        let source = r#"enable subgroups;
var<workgroup> data:array<u32,8>;
@group(0) @binding(0) var<storage,read_write> dst:array<u32,16>;
@compute @workgroup_size(8) fn main(@builtin(local_invocation_index) i:u32){
    data[i]=subgroupAdd(i);
    subgroupBarrier();
    dst[i]=data[i];
}"#;
        let bytes = compile_wgsl(source, Path::new("layout.wgsl"), None).unwrap();
        let view = SpirvModuleView::from_bytes(&bytes).unwrap();
        let decorations = view
            .module
            .annotations
            .iter()
            .filter(|i| {
                matches!(
                    i.operands.as_slice(),
                    [
                        _,
                        Operand::Decoration(Decoration::ArrayStride),
                        Operand::LiteralBit32(4)
                    ]
                )
            })
            .count();
        assert_eq!(decorations, 1);
        assert!(view
            .module
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions)
            .any(|i| i.class.opcode == Op::ControlBarrier));
    }

    #[test]
    fn wgsl_subgroup_stubs_require_enable_and_ignore_comments() {
        let missing_enable = r#"
// enable subgroups;
@group(0) @binding(0) var<storage,read_write> dst:array<u32,32>;
@compute @workgroup_size(32) fn main(@builtin(local_invocation_index) i:u32){
    dst[i]=select(0u,1u,subgroupElect());
}"#;
        assert!(compile_wgsl(missing_enable, Path::new("missing.wgsl"), None).is_err());

        let comment_only = r#"enable subgroups;
// subgroupElect subgroupBallotBitCount mentioned only in a comment
@group(0) @binding(0) var<storage,read_write> dst:array<u32,32>;
@compute @workgroup_size(32) fn main(@builtin(local_invocation_index) i:u32){
    dst[i]=subgroupAdd(i);
}"#;
        assert!(compile_wgsl(comment_only, Path::new("comment.wgsl"), None).is_ok());
    }
}
