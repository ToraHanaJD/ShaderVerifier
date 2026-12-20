//! Bounded path interpreter shared by the mesh and ray summaries. Unsupported
//! types, pointer provenance, arithmetic and incomplete paths abort the summary.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Ptr {
    pub root: usize,
    pub offset: u32,
    pub ty: usize,
}
#[derive(Clone, Debug)]
pub(super) enum Value {
    Word(String),
    Pointer(Ptr),
    Resource(RayBinding),
    HeapSlot {
        id: String,
        annotated: bool,
    },
    StaticResource {
        id: String,
        resource_name: Option<String>,
        class: u32,
        space: u32,
        register: u32,
        shape_kind: u32,
        stride: Option<u32>,
        annotated: Option<[u32; 2]>,
    },
    Properties([u32; 2]),
    Cbv {
        space: u32,
        register: u32,
        bytes: Option<u32>,
    },
    Fields(Vec<Value>),
    Padding,
    Undefined,
}
impl Value {
    pub fn ptr(&self) -> Analysis<Ptr> {
        if let Self::Pointer(p) = self {
            Ok(*p)
        } else {
            Err("unresolved payload pointer".into())
        }
    }
    pub fn word(&self) -> Analysis<String> {
        if let Self::Word(x) = self {
            Ok(x.clone())
        } else {
            Err("undefined or unsupported scalar".into())
        }
    }
    pub fn constant(&self) -> Analysis<u32> {
        number(&self.word()?).ok_or("dynamic operand".into())
    }
    pub fn binding(&self) -> Analysis<&RayBinding> {
        if let Self::Resource(r) = self {
            Ok(r)
        } else {
            Err("unresolved resource".into())
        }
    }
}

pub(super) fn words(types: &[LlvmType], ty: usize) -> Analysis<u32> {
    sv_dxil_frontend::bitcode::payload_words(types, ty)
        .ok_or("unmodeled aggregate layout (expected 32-bit fields)".into())
}

#[derive(Clone)]
pub(super) struct Frame<'a, S> {
    pub module: &'a DxilModule,
    pub func: &'a DxilFunction,
    pub path: String,
    pub state: S,
    pub stop: bool,
    block: usize,
    pc: usize,
    regs: BTreeMap<usize, Value>,
    mem: BTreeMap<(usize, u32), Value>,
}

pub(super) struct Call {
    pub op: u32,
    pub args: Vec<Value>,
    pub result: Option<usize>,
    pub site: (usize, usize),
}
impl Call {
    pub fn arg(&self, i: usize) -> Analysis<&Value> {
        self.args.get(i).ok_or("short dx.op".into())
    }
    pub fn word(&self, i: usize) -> Analysis<String> {
        self.arg(i)?.word()
    }
    pub fn constant(&self, i: usize) -> Analysis<u32> {
        self.arg(i)?.constant()
    }
    pub fn ptr(&self, i: usize) -> Analysis<Ptr> {
        self.arg(i)?.ptr()
    }
}

impl<'a, S: Clone> Frame<'a, S> {
    pub fn new(module: &'a DxilModule, func: &'a DxilFunction, path: String, state: S) -> Self {
        Self {
            module,
            func,
            path,
            state,
            stop: false,
            block: 0,
            pc: 0,
            regs: BTreeMap::new(),
            mem: BTreeMap::new(),
        }
    }
    pub fn assign(&mut self, id: Option<usize>, value: Value) -> Analysis<()> {
        let id = id.ok_or("missing SSA destination")?;
        if matches!(&value,Value::Word(s) if s.len()>16384) {
            return Err("SSA expression budget".into());
        }
        self.regs.insert(id, value);
        Ok(())
    }
    pub fn pointer(&self, id: usize) -> Analysis<Ptr> {
        let ty = self
            .func
            .local_values
            .get(id)
            .ok_or("invalid pointer ID")?
            .ty();
        let Some(LlvmType::Pointer(t, _)) = self.module.types.get(ty) else {
            return Err("pointer type missing".into());
        };
        Ok(Ptr {
            root: id,
            offset: 0,
            ty: *t,
        })
    }
    pub fn read(&self, p: Ptr) -> Analysis<Vec<Value>> {
        let count = words(&self.module.types, p.ty)?;
        Ok((0..count)
            .map(|i| {
                self.mem
                    .get(&(p.root, p.offset + i))
                    .cloned()
                    .unwrap_or(Value::Undefined)
            })
            .collect())
    }
    pub fn write(&mut self, p: Ptr, vals: &[Value]) -> Analysis<()> {
        if vals.len() != words(&self.module.types, p.ty)? as usize {
            return Err("payload/attribute layout mismatch".into());
        }
        for (i, v) in vals.iter().enumerate() {
            self.mem.insert((p.root, p.offset + i as u32), v.clone());
        }
        Ok(())
    }
    pub fn param(&mut self, i: usize, vals: &[Value]) -> Analysis<Ptr> {
        let id = self.module.global_values.len() + i;
        let ptr = self.pointer(id)?;
        self.write(ptr, vals)?;
        self.assign(Some(id), Value::Pointer(ptr))?;
        Ok(ptr)
    }
    fn gep(&self, mut p: Ptr, idx: &[usize], depth: u32) -> Analysis<Value> {
        let Some((&first, rest)) = idx.split_first() else {
            return Err("empty GEP".into());
        };
        if self.resolve(first, depth)?.constant()? != 0 {
            return Err("nonzero GEP base".into());
        }
        let types = &self.module.types;
        for id in rest {
            let i = self.resolve(*id, depth)?.constant()?;
            match types.get(p.ty) {
                Some(LlvmType::Struct { fields, .. }) if (i as usize) < fields.len() => {
                    for t in &fields[..i as usize] {
                        p.offset += words(types, *t)?
                    }
                    p.ty = fields[i as usize];
                }
                Some(LlvmType::Array(n, t) | LlvmType::Vector(n, t)) if u64::from(i) < *n => {
                    words(types, p.ty)?;
                    p.offset += i * words(types, *t)?;
                    p.ty = *t;
                }
                _ => return Err("invalid or dynamic GEP field".into()),
            }
        }
        Ok(Value::Pointer(p))
    }
    fn resolve(&self, id: usize, depth: u32) -> Analysis<Value> {
        if let Some(v) = self.regs.get(&id) {
            return Ok(v.clone());
        }
        let d = depth.checked_sub(1).ok_or("pointer depth")?;
        match self.func.local_values.get(id) {
            Some(LlvmValue::Constant { val, ty }) => match val {
                LlvmConst::Undef => Ok(Value::Undefined),
                LlvmConst::Null
                    if matches!(
                        self.module.types.get(*ty),
                        Some(LlvmType::Int(1..=32) | LlvmType::Float)
                    ) =>
                {
                    Ok(Value::Word(bv(0)))
                }
                LlvmConst::CeCast { opcode: 11, src } => {
                    let from = self
                        .func
                        .local_values
                        .get(*src)
                        .and_then(|v| self.module.types.get(v.ty()));
                    let to = self.module.types.get(*ty);
                    match (from, to) {
                        (Some(LlvmType::Float), Some(LlvmType::Int(32)))
                        | (Some(LlvmType::Int(32)), Some(LlvmType::Float)) => self.resolve(*src, d),
                        (Some(LlvmType::Pointer(a, sa)), Some(LlvmType::Pointer(b, sb)))
                            if sa == sb
                                && words(&self.module.types, *a)?
                                    == words(&self.module.types, *b)? =>
                        {
                            let mut p = self.resolve(*src, d)?.ptr()?;
                            if p.ty != *a {
                                return Err("constant pointer type mismatch".into());
                            }
                            p.ty = *b;
                            Ok(Value::Pointer(p))
                        }
                        _ => Err("unsupported constant bitcast".into()),
                    }
                }
                LlvmConst::FloatBits(b)
                    if matches!(self.module.types.get(*ty), Some(LlvmType::Float)) =>
                {
                    Ok(Value::Word(bv(*b as u32)))
                }
                LlvmConst::Int(n) => match self.module.types.get(*ty) {
                    Some(LlvmType::Int(w @ 1..=32)) => {
                        Ok(Value::Word(bv((*n as u32) & (u32::MAX >> (32 - w)))))
                    }
                    _ => Err("integer width".into()),
                },
                LlvmConst::CeGep { ptr, indices } => {
                    self.gep(self.resolve(*ptr, d)?.ptr()?, indices, d)
                }
                _ => Err("unsupported constant expression".into()),
            },
            Some(LlvmValue::Global { ty, .. })
                if matches!(self.module.types.get(*ty), Some(LlvmType::Pointer(_, 3))) =>
            {
                Ok(Value::Pointer(self.pointer(id)?))
            }
            _ => Err(format!("unresolved SSA value {id}")),
        }
    }
    fn val(&self, id: usize) -> Analysis<Value> {
        self.resolve(id, 16)
    }
    // Unoptimized DXIL can keep marker loads from an immutable [1 x i32]
    // zeroinitializer. Verify the entire address and initializer before folding.
    fn zero_word_load(&self, id: usize) -> bool {
        let values = &self.func.local_values;
        let Some(LlvmValue::Constant {
            val: LlvmConst::CeGep { ptr, indices },
            ..
        }) = values.get(id)
        else {
            return false;
        };
        let Some(LlvmValue::Global {
            ty,
            is_constant: true,
            initializer: Some(init),
            ..
        }) = values.get(*ptr)
        else {
            return false;
        };
        let Some(LlvmType::Pointer(array, 0)) = self.module.types.get(*ty) else {
            return false;
        };
        matches!(self.module.types.get(*array), Some(LlvmType::Array(1, t)) if self.module.types.get(*t) == Some(&LlvmType::Int(32)))
            && matches!(values.get(*init), Some(LlvmValue::Constant { ty, val: LlvmConst::Null }) if ty == array)
            && indices.len() == 2
            && indices.iter().all(|i| {
                matches!(
                    values.get(*i),
                    Some(LlvmValue::Constant {
                        val: LlvmConst::Null | LlvmConst::Int(0),
                        ..
                    })
                )
            })
    }
    fn scalar(&self, c: &mut Model, id: usize) -> Analysis<String> {
        let val = self.val(id)?;
        if matches!(val, Value::Undefined) {
            c.check(
                if self.module.shader_stage == ShaderStage::Lib {
                    "pass3.rt.payload_init"
                } else {
                    "pass3.mesh.payload_init"
                },
                &self.path,
                "true".into(),
            );
            return Ok(bv(0));
        }
        val.word()
    }
    fn jump(&mut self, bb: usize) -> Analysis<()> {
        let block = self.func.blocks.get(bb).ok_or("missing branch target")?;
        let mut phis = vec![];
        for inst in &block.instructions {
            let DxilOp::Phi { incomings, .. } = &inst.op else {
                break;
            };
            let &(src, _) = incomings
                .iter()
                .find(|(_, pred)| *pred == self.block)
                .ok_or("missing PHI edge")?;
            phis.push((inst.val_id, self.val(src)?));
        }
        self.pc = phis.len();
        self.block = bb;
        for (id, v) in phis {
            self.assign(id, v)?
        }
        Ok(())
    }

    /// Dispatch to a stage-specific transfer function at each DXIL intrinsic.
    pub fn run(
        self,
        c: &mut Model,
        mut transfer: impl FnMut(&mut Model, Self, Call) -> Analysis<Vec<Self>>,
    ) -> Analysis<Vec<Self>> {
        let mut pending = vec![self];
        let mut done = vec![];
        while let Some(mut s) = pending.pop() {
            if s.path == "false" {
                continue;
            }
            if done.len() + pending.len() > 1024 || s.path.len() > 65536 {
                return Err("path budget".into());
            }
            if s.stop {
                done.push(s);
                continue;
            }
            loop {
                c.budget(1)?;
                let inst = s
                    .func
                    .blocks
                    .get(s.block)
                    .and_then(|b| b.instructions.get(s.pc))
                    .ok_or("unterminated frontier path")?;
                let site = (s.block, s.pc);
                s.pc += 1;
                let id = inst.val_id;
                let types = &s.module.types;
                let v = match &inst.op {
                    DxilOp::Ret { val: None } => {
                        done.push(s);
                        break;
                    }
                    DxilOp::Br { target_bb } => {
                        s.jump(*target_bb)?;
                        continue;
                    }
                    DxilOp::CondBr {
                        cond,
                        true_bb,
                        false_bb,
                    } => {
                        let pred = ne(&s.scalar(c, *cond)?, &bv(0));
                        if pred != "false" {
                            let mut yes = s.clone();
                            yes.path = and([s.path.clone(), pred.clone()]);
                            yes.jump(*true_bb)?;
                            pending.push(yes);
                        }
                        if pred != "true" {
                            s.path = and([s.path, not(&pred)]);
                            s.jump(*false_bb)?;
                            pending.push(s);
                        }
                        break;
                    }
                    DxilOp::BinOp {
                        opcode,
                        is_fp: false,
                        lhs,
                        rhs,
                        flags,
                    } => {
                        let a = s.scalar(c, *lhs)?;
                        let b = s.scalar(c, *rhs)?;
                        if !matches!(types.get(inst.result_ty), Some(LlvmType::Int(32)))
                            && !matches!(
                                (types.get(inst.result_ty), *opcode),
                                (Some(LlvmType::Int(1)), 10..=12)
                            )
                        {
                            return Err("unmodeled integer width".into());
                        }
                        let value = if *flags != 0
                            && *flags & !3 == 0
                            && matches!(opcode, 0..=2 | 7)
                            && matches!(s.module.shader_stage, ShaderStage::Ms | ShaderStage::As)
                        {
                            let value = binary(*opcode, 0, &a, &b)?;
                            mesh::check_no_wrap(c, &s.path, *opcode, *flags, &a, &b, &value);
                            value
                        } else {
                            binary(*opcode, *flags, &a, &b)?
                        };
                        Value::Word(value)
                    }
                    DxilOp::Cmp {
                        is_fp: false,
                        pred,
                        lhs,
                        rhs,
                    } => {
                        let a = s.scalar(c, *lhs)?;
                        let b = s.scalar(c, *rhs)?;
                        let ty = s
                            .func
                            .local_values
                            .get(*lhs)
                            .and_then(|v| types.get(v.ty()));
                        if !matches!(ty, Some(LlvmType::Int(32))) && !matches!(pred, 32 | 33) {
                            return Err("ordered comparison needs a BV32 operand".into());
                        }
                        let p = match pred {
                            32 => eq(&a, &b),
                            33 => ne(&a, &b),
                            34 => lt(&b, &a),
                            35 => le(&b, &a),
                            36 => lt(&a, &b),
                            37 => le(&a, &b),
                            38 => format!("(bvsgt {a} {b})"),
                            39 => format!("(bvsge {a} {b})"),
                            40 => format!("(bvslt {a} {b})"),
                            41 => format!("(bvsle {a} {b})"),
                            _ => return Err("integer predicate".into()),
                        };
                        Value::Word(ite(&p, &bv(1), &bv(0)))
                    }
                    DxilOp::Cast {
                        cast_op,
                        src,
                        dst_ty,
                    } => {
                        let st = s
                            .func
                            .local_values
                            .get(*src)
                            .and_then(|v| types.get(v.ty()));
                        let dst = types.get(*dst_ty);
                        match (cast_op, st, dst) {
                            (1, Some(LlvmType::Int(1 | 8 | 16)), Some(LlvmType::Int(32)))
                            | (
                                11,
                                Some(LlvmType::Int(32) | LlvmType::Float),
                                Some(LlvmType::Int(32) | LlvmType::Float),
                            ) => s.val(*src)?,
                            (0, _, Some(LlvmType::Int(1))) => {
                                Value::Word(format!("(bvand {} {})", s.scalar(c, *src)?, bv(1)))
                            }
                            _ => return Err("unsupported scalar or pointer cast".into()),
                        }
                    }
                    DxilOp::Select {
                        cond,
                        true_val,
                        false_val,
                    } => {
                        let p = ne(&s.scalar(c, *cond)?, &bv(0));
                        Value::Word(ite(
                            &p,
                            &s.val(*true_val)?.word()?,
                            &s.val(*false_val)?.word()?,
                        ))
                    }
                    DxilOp::Alloca { elem_ty } => {
                        let root = id.ok_or("missing alloca")?;
                        words(types, *elem_ty)?;
                        if s.regs.contains_key(&root) {
                            return Err("repeated allocation".into());
                        }
                        Value::Pointer(Ptr {
                            root,
                            offset: 0,
                            ty: *elem_ty,
                        })
                    }
                    DxilOp::Gep { ptr, indices } => s.gep(s.val(*ptr)?.ptr()?, indices, 16)?,
                    DxilOp::ExtractVal { agg, indices } => {
                        let [i] = indices.as_slice() else {
                            return Err("nested aggregate extraction".into());
                        };
                        let Value::Fields(fields) = s.val(*agg)? else {
                            return Err("expected a typed aggregate".into());
                        };
                        match fields.get(*i as usize) {
                            Some(Value::Padding) | None => {
                                return Err("unmodeled padding or status access".into())
                            }
                            Some(field) => field.clone(),
                        }
                    }
                    DxilOp::Load { ptr } => {
                        if s.zero_word_load(*ptr) {
                            Value::Word(bv(0))
                        } else if let Some(binding) = s
                            .module
                            .frontier
                            .as_ref()
                            .and_then(|m| m.resource_globals.get(ptr))
                        {
                            Value::Resource(binding.clone())
                        } else {
                            let p = s.val(*ptr)?.ptr()?;
                            if matches!(
                                s.func.local_values.get(p.root),
                                Some(LlvmValue::Global { .. })
                            ) {
                                return Err("unmodeled cross-thread load".into());
                            }
                            let fields = s.read(p)?;
                            if fields.len() != 1 {
                                return Err("aggregate load".into());
                            }
                            fields[0].clone()
                        }
                    }
                    DxilOp::Store { ptr, val } => {
                        let p = s.val(*ptr)?.ptr()?;
                        s.write(p, &[s.val(*val)?])?;
                        continue;
                    }
                    DxilOp::Call {
                        dx_op_id: Some(op),
                        args,
                        ..
                    } => {
                        // Never coerce the ResBind aggregate to a scalar or an unconstrained handle.
                        if *op == 217
                            && matches!(s.module.shader_stage, ShaderStage::Ms | ShaderStage::As)
                        {
                            let &[_, binding, index, flag] = args.as_slice() else {
                                return Err("short ResBind".into());
                            };
                            let [lo, hi, space, class] = s
                                .func
                                .constant_record(types, binding, [32, 32, 32, 8])
                                .ok_or("invalid ResBind constant")?;
                            let r = s
                                .module
                                .resource_for_handle(s.func, *op, args)
                                .ok_or("unresolved ResBind metadata")?;
                            if lo != hi
                                || r.range_size != 1
                                || s.val(index)?.constant()? != lo
                                || s.val(flag)?.constant()? != 0
                            {
                                return Err("expected a static singleton resource binding".into());
                            }
                            let handle = match (class, r.resource_class.as_str()) {
                                (2, "CBV") => Value::Cbv {
                                    space,
                                    register: lo,
                                    bytes: None,
                                },
                                (0, "SRV") | (1, "UAV") | (3, "Sampler") => Value::StaticResource {
                                    id: r.static_resource_id(),
                                    resource_name: (!r.name.is_empty()).then(|| r.name.clone()),
                                    class,
                                    space,
                                    register: lo,
                                    shape_kind: r.resource_kind(),
                                    stride: r.structured_stride,
                                    annotated: None,
                                },
                                _ => return Err("inconsistent resource class".into()),
                            };
                            s.assign(id, handle)?;
                            continue;
                        }
                        let mut values = vec![];
                        for (i, &arg) in args.iter().enumerate() {
                            // ResourceProperties is an aggregate validated against the binding by Pass 1.
                            values.push(if *op == 216 && i == 2 {
                                Value::Properties(
                                    s.func
                                        .constant_record(types, arg, [32, 32])
                                        .ok_or("invalid ResourceProperties constant")?,
                                )
                            } else {
                                s.val(arg)?
                            });
                        }
                        let call = Call {
                            op: *op,
                            args: values,
                            result: id,
                            site,
                        };
                        pending.extend(transfer(c, s, call)?);
                        break;
                    }
                    _ => {
                        return Err(format!(
                            "unmodeled instruction in {} at {site:?}: {:?}",
                            s.func.name, inst.op
                        ))
                    }
                };
                s.assign(id, v)?;
            }
        }
        Ok(done)
    }
}

fn binary(op: u32, flags: u32, a: &str, b: &str) -> Analysis<String> {
    if flags != 0 && (op > 2 || flags & !3 != 0) {
        return Err("unproven arithmetic flags".into());
    }
    if matches!(op, 7..=9) && number(b).is_none_or(|n| n >= 32) {
        return Err("unproven shift amount".into());
    }
    if let (Some(x), Some(y)) = (number(a), number(b)) {
        let Some(z) = (match op {
            0 => x.checked_add(y),
            1 => x.checked_sub(y),
            2 => x.checked_mul(y),
            7 => Some(x << y),
            8 => Some(x >> y),
            9 => Some(((x as i32) >> y) as u32),
            10 => Some(x & y),
            11 => Some(x | y),
            12 => Some(x ^ y),
            _ => None,
        }) else {
            return Err("unsupported or overflowing constant operation".into());
        };
        if flags & 2 != 0
            && op <= 2
            && (x > i32::MAX as u32 || y > i32::MAX as u32 || z > i32::MAX as u32)
        {
            return Err("unproved signed overflow flags".into());
        }
        return Ok(bv(z));
    }
    let name = match op {
        0 => "bvadd",
        1 => "bvsub",
        2 => "bvmul",
        7 => "bvshl",
        8 => "bvlshr",
        9 => "bvashr",
        10 => "bvand",
        11 => "bvor",
        12 => "bvxor",
        _ => return Err("unsupported arithmetic".into()),
    };
    if flags != 0 {
        return Err("symbolic no-wrap/exact precondition".into());
    }
    Ok(format!("({name} {a} {b})"))
}
