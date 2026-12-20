use super::*;

/// Full-object lifetimes spanning the entry and sole return are redundant
/// if every memory operation is inside the interval. Keep partial, repeated,
/// conditional or escaping lifetimes opaque.
pub(super) fn local_lifetime(
    types: &[LlvmType],
    func: &DxilFunction,
    bases: &BTreeMap<usize, PtrOrigin>,
    resources: &[ResourceDecl],
) -> Option<BTreeSet<(usize, usize)>> {
    let entry = func.blocks.first()?;
    let mut exits = func.blocks.iter().filter(|b| {
        matches!(
            b.instructions.last().map(|i| &i.op),
            Some(DxilOp::Ret { .. })
        )
    });
    let exit = exits.next()?;
    if exits.next().is_some() {
        return None;
    }
    let mut starts = BTreeMap::new();
    let mut ended = BTreeSet::new();
    let mut markers = BTreeSet::new();
    let mut last_start = None;
    let mut first_end = None;
    for block in &func.blocks {
        for (pc, inst) in block.instructions.iter().enumerate() {
            let DxilOp::Call {
                callee_name,
                dx_op_id,
                args,
                ..
            } = &inst.op
            else {
                continue;
            };
            if !callee_name.starts_with("llvm.lifetime.") {
                if args.iter().any(|&v| {
                    func.local_values
                        .get(v)
                        .is_none_or(|x| matches!(types.get(x.ty()), Some(LlvmType::Pointer(..))))
                }) {
                    return None;
                }
                continue;
            }
            let [size, ptr] = args.as_slice() else {
                return None;
            };
            if dx_op_id.is_some() || inst.val_id.is_some() {
                return None;
            }
            match callee_name.as_str() {
                "llvm.lifetime.start" if block.index == entry.index => {
                    let cast = entry.instructions[..pc]
                        .iter()
                        .find(|i| i.val_id == Some(*ptr))?;
                    let DxilOp::Cast {
                        cast_op: 11,
                        src,
                        dst_ty,
                    } = &cast.op
                    else {
                        return None;
                    };
                    let LlvmType::Pointer(byte, 0) = types.get(*dst_ty)? else {
                        return None;
                    };
                    let Allocation::Local(id) = &bases.get(src)?.allocation else {
                        return None;
                    };
                    let bytes = resources.iter().find(|r| &r.id == id)?.byte_size?;
                    if types.get(*byte) != Some(&LlvmType::Int(8))
                        || types.get(func.local_values.get(*size)?.ty()) != Some(&LlvmType::Int(64))
                        || bytes == 0
                        || u64::try_from(const_int(func, Some(*size))?).ok()? != bytes
                        || !entry.instructions[..pc].iter().any(|i| {
                            i.val_id == Some(*src) && matches!(i.op, DxilOp::Alloca { .. })
                        })
                        || starts.insert(src, (size, ptr)).is_some()
                    {
                        return None;
                    }
                    last_start = Some(pc);
                }
                "llvm.lifetime.end" if block.index == exit.index => {
                    if !ended.insert((size, ptr)) {
                        return None;
                    }
                    first_end.get_or_insert(pc);
                }
                _ => return None,
            }
            markers.insert((block.index, pc));
        }
    }
    let (start, end) = (last_start?, first_end?);
    if (entry.index == exit.index && start >= end)
        || starts.values().copied().collect::<BTreeSet<_>>() != ended
    {
        return None;
    }
    for inst in entry.instructions[..start]
        .iter()
        .chain(&exit.instructions[end + 1..])
    {
        if matches!(
            inst.op,
            DxilOp::Load { .. }
                | DxilOp::Store { .. }
                | DxilOp::AtomicAccess { .. }
                | DxilOp::CmpXchg { .. }
                | DxilOp::AtomicRmw { .. }
        ) {
            return None;
        }
    }
    Some(markers)
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Allocation {
    Shared(String),
    Local(String),
    Constant(Vec<u32>),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct PtrOrigin {
    pub allocation: Allocation,
    pub pointee: usize,
    pub scalar: usize,
    pub index: ValueRef,
}

// The Core shared heap addresses scalar cells. Restrict flattening to layouts whose
// size and array stride are exact without the target-specific LLVM struct layout.
pub(super) fn flat_layout(types: &[LlvmType], ty: usize) -> Option<(usize, u32)> {
    match types.get(ty)? {
        LlvmType::Float
        | LlvmType::Int(32)
        | LlvmType::Double
        | LlvmType::Int(64)
        | LlvmType::Half
        | LlvmType::Int(16) => Some((ty, 1)),
        LlvmType::Array(n, inner) | LlvmType::Vector(n @ (2 | 4), inner) => {
            let (scalar, count) = flat_layout(types, *inner)?;
            Some((scalar, count.checked_mul(u32::try_from(*n).ok()?)?))
        }
        LlvmType::Struct { fields, .. } => {
            let (scalar, _) = flat_layout(types, *fields.first()?)?;
            let mut count = 0u32;
            for &f in fields {
                // Vectors can impose alignment and tail padding in a structure.
                if contains_vector(types, f) {
                    return None;
                }
                let (s, n) = flat_layout(types, f)?;
                if s != scalar {
                    return None;
                }
                count = count.checked_add(n)?;
            }
            Some((scalar, count))
        }
        _ => None,
    }
}

fn contains_vector(types: &[LlvmType], ty: usize) -> bool {
    match &types[ty] {
        LlvmType::Vector(..) => true,
        LlvmType::Array(_, e) => contains_vector(types, *e),
        LlvmType::Struct { fields, .. } => fields.iter().any(|&f| contains_vector(types, f)),
        _ => false,
    }
}

impl PtrOrigin {
    pub fn new(allocation: Allocation, pointee: usize, scalar: usize) -> Self {
        Self {
            allocation,
            pointee,
            scalar,
            index: ValueRef::const_u32(0),
        }
    }

    /// Keep raw element bits through integer and floating point lookup.
    /// Reject incomplete, symbolic or type-mismatched initializers as a unit.
    pub fn constant_array(dxil: &DxilModule, global: &LlvmValue) -> Option<Self> {
        let LlvmValue::Global {
            ty,
            is_constant: true,
            initializer: Some(init),
            ..
        } = global
        else {
            return None;
        };
        let LlvmType::Pointer(array, 0) = dxil.types.get(*ty)? else {
            return None;
        };
        let LlvmType::Array(len @ 1..=256, elem) = dxil.types.get(*array)? else {
            return None;
        };
        let (width, fp) = match dxil.types.get(*elem)? {
            LlvmType::Int(w @ (8 | 16 | 32)) => (*w, false),
            LlvmType::Half => (16, true),
            LlvmType::Float => (32, true),
            _ => return None,
        };
        let n = *len as usize;
        let mask = (1u64 << width) - 1;
        let bits = |x: u64| (x <= mask).then_some(x as u32);
        let LlvmValue::Constant { ty, val } = dxil.global_values.get(*init)? else {
            return None;
        };
        if ty != array {
            return None;
        }
        let values = match val {
            LlvmConst::Null => vec![0; n],
            LlvmConst::Data(data) if data.len() == n => {
                data.iter().copied().map(bits).collect::<Option<Vec<_>>>()?
            }
            LlvmConst::Bytes(data) if width == 8 && data.len() == n => {
                data.iter().copied().map(u32::from).collect()
            }
            LlvmConst::Aggregate(ids) if ids.len() == n => ids
                .iter()
                .map(|&id| {
                    let LlvmValue::Constant { ty, val } = dxil.global_values.get(id)? else {
                        return None;
                    };
                    if ty != elem {
                        return None;
                    }
                    match val {
                        LlvmConst::Null => Some(0),
                        LlvmConst::Int(x)
                            if !fp && *x >= -(1i64 << (width - 1)) && *x <= mask as i64 =>
                        {
                            Some((*x as u64 & mask) as u32)
                        }
                        LlvmConst::FloatBits(x) if fp => bits(*x),
                        _ => None,
                    }
                })
                .collect::<Option<Vec<_>>>()?,
            _ => return None,
        };
        Some(Self::new(Allocation::Constant(values), *array, *elem))
    }

    pub fn cast(&self, dxil: &DxilModule, dest_ty: usize) -> Option<Self> {
        if matches!(self.allocation, Allocation::Constant(_)) {
            return None;
        }
        let LlvmType::Pointer(pointee, _) = dxil.types.get(dest_ty)? else {
            return None;
        };
        let (scalar, _) = flat_layout(&dxil.types, *pointee)?;
        if !self.scalar_access(dxil, scalar) {
            return None;
        }
        Some(Self {
            pointee: *pointee,
            ..self.clone()
        })
    }

    pub fn scalar_access(&self, dxil: &DxilModule, ty: usize) -> bool {
        if matches!(self.allocation, Allocation::Constant(_)) {
            return self.pointee == self.scalar && ty == self.scalar;
        }
        matches!(
            dxil.types.get(ty),
            Some(LlvmType::Int(16 | 32 | 64) | LlvmType::Half | LlvmType::Float | LlvmType::Double)
        ) && lower_llvm_type(&dxil.types, self.scalar).byte_size()
            == lower_llvm_type(&dxil.types, ty).byte_size()
    }

    pub fn step(&self, dxil: &DxilModule, func: &DxilFunction, indices: &[usize]) -> Option<Self> {
        if matches!(self.allocation, Allocation::Constant(_)) {
            // Only the canonical array GEP is exact. Never flatten a nonzero
            // outer displacement or truncate a wide index before checking it.
            let &[outer, index] = indices else {
                return None;
            };
            if self.pointee == self.scalar
                || const_int(func, Some(outer)) != Some(0)
                || !matches!(
                    dxil.types.get(func.local_values.get(outer)?.ty())?,
                    LlvmType::Int(_)
                )
                || !matches!(
                    dxil.types.get(func.local_values.get(index)?.ty())?,
                    LlvmType::Int(8 | 16 | 32 | 64)
                )
            {
                return None;
            }
            let index = dx_val_ref(dxil, func, index);
            if matches!(index, ValueRef::Undef { .. }) {
                return None;
            }
            return Some(Self {
                pointee: self.scalar,
                index,
                ..self.clone()
            });
        }
        let mut out = self.clone();
        for (pos, &vid) in indices.iter().enumerate() {
            let lty = func.local_values.get(vid)?.ty();
            let LlvmType::Int(bits) = dxil.types.get(lty)? else {
                return None;
            };
            let literal = const_int(func, Some(vid));
            let mut term = if pos == 0 {
                None
            } else {
                match &dxil.types[out.pointee] {
                    LlvmType::Array(_, e) | LlvmType::Vector(_, e) => {
                        out.pointee = *e;
                        None
                    }
                    LlvmType::Struct { fields, .. } => {
                        let member = usize::try_from(literal?).ok()?;
                        out.pointee = *fields.get(member)?;
                        let n = fields[..member].iter().try_fold(0u32, |n, &ty| {
                            n.checked_add(flat_layout(&dxil.types, ty)?.1)
                        })?;
                        Some(ValueRef::const_u32(n))
                    }
                    _ => return None,
                }
            };
            if term.is_none() {
                let stride = flat_layout(&dxil.types, out.pointee)?.1;
                term = Some(if let Some(v) = literal {
                    let width = u32::from(*bits as u16);
                    if !(1..=64).contains(&width) {
                        return None;
                    }
                    let signed = (v.wrapping_shl(64 - width)) >> (64 - width);
                    let scaled = i32::try_from(signed.checked_mul(i64::from(stride))?).ok()?;
                    ValueRef::const_u32(scaled as u32)
                } else {
                    // An unconstrained scaled index can wrap back into a small in-bounds cell.
                    if *bits != 32 || stride != 1 {
                        return None;
                    }
                    dx_val_ref(dxil, func, vid)
                });
            }
            let offset = term?;
            out.index = match (&out.index, &offset) {
                (ValueRef::ConstInt { value: a, .. }, ValueRef::ConstInt { value: b, .. }) => {
                    ValueRef::const_u32((*a as i32).checked_add(*b as i32)? as u32)
                }
                (ValueRef::ConstInt { value: 0, .. }, _) => offset,
                (_, ValueRef::ConstInt { value: 0, .. }) => out.index,
                _ => return None,
            };
        }
        Some(out)
    }

    pub fn load(&self) -> IrOp {
        match &self.allocation {
            Allocation::Constant(elements) => IrOp::ConstantLookup {
                index: self.index.clone(),
                elements: elements.clone(),
            },
            Allocation::Shared(id) => IrOp::LoadShared {
                shared_id: id.clone(),
                index: self.index.clone(),
                member_indices: vec![],
            },
            Allocation::Local(id) => IrOp::LoadResource {
                resource_id: id.clone(),
                index: self.index.clone(),
                component: None,
                bounds_checked: true,
            },
        }
    }

    pub fn store(&self, value: ValueRef) -> IrOp {
        match &self.allocation {
            Allocation::Constant(_) => IrOp::Opaque {
                op_name: "dxil.store".into(),
                reason: "write_to_constant_global".into(),
                operands: vec![value],
                has_side_effects: true,
            },
            Allocation::Shared(id) => IrOp::StoreShared {
                shared_id: id.clone(),
                index: self.index.clone(),
                member_indices: vec![],
                value,
            },
            Allocation::Local(id) => IrOp::StoreResource {
                resource_id: id.clone(),
                index: self.index.clone(),
                component: None,
                write_mask: 1,
                value,
            },
        }
    }
}
