//! Shader-stage ABI preserved alongside the scalar Core SSA view.
use crate::ShaderStage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

impl ShaderStage {
    pub fn frontier_model(model: &str) -> Option<Self> {
        match model.as_bytes() {
            [b'm', b's', b'_', b'6', b'_', b'5'..=b'9'] => Some(Self::Ms),
            [b'a', b's', b'_', b'6', b'_', b'5'..=b'9'] => Some(Self::As),
            [b'l', b'i', b'b', b'_', b'6', b'_', b'3'..=b'9'] => Some(Self::Lib),
            _ => None,
        }
    }
    pub fn is_frontier(self) -> bool {
        matches!(self, Self::Ms | Self::As | Self::Lib)
    }
    pub fn default_dxil_model(self) -> String {
        let minor = match self {
            Self::Ms | Self::As => 5,
            Self::Lib => 3,
            _ => 0,
        };
        format!("{}_6_{minor}", self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RayStage {
    RayGeneration,
    Intersection,
    AnyHit,
    ClosestHit,
    Miss,
    Callable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RayExport {
    pub function: String,
    pub stage: RayStage,
    pub payload_size_in_bytes: u32,
    pub attribute_size_in_bytes: u32,
    pub bindings: Vec<RayBinding>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RayBinding {
    pub class: String,
    pub space: u32,
    pub register: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshSignature {
    pub sig_id: u32,
    pub semantic_name: String,
    pub semantic_indices: Vec<u32>,
    pub rows: u32,
    pub cols: u32,
    pub component_type: u32,
    pub interp_mode: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MeshTopology {
    Line,
    Triangle,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FrontierMetadata {
    /// Node shaders have a distinct ABI and cannot be verified as DXR.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub work_graph_nodes: Vec<String>,
    pub payload_size_in_bytes: u32,
    pub max_vertex_count: u32,
    pub max_primitive_count: u32,
    pub topology: Option<MeshTopology>,
    pub vertex: Vec<MeshSignature>,
    pub primitive: Vec<MeshSignature>,
    pub exports: BTreeMap<String, RayExport>,
    pub resource_globals: BTreeMap<usize, RayBinding>,
}

macro_rules! intrinsics {
    ($($id:literal => $name:ident),+ $(,)?) => {
        #[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
        pub enum FrontierOp { $($name),+ }
        impl FrontierOp {
            pub fn from_dxil(id:u32)->Option<Self>{
                match id { $($id=>Some(Self::$name),)+ _=>None }
            }
        }
    }
}
intrinsics! {
    141=>InstanceID,142=>InstanceIndex,143=>HitKind,144=>RayFlags,
    145=>DispatchRaysIndex,146=>DispatchRaysDimensions,
    147=>WorldRayOrigin,148=>WorldRayDirection,149=>ObjectRayOrigin,150=>ObjectRayDirection,
    153=>RayTMin,154=>RayTCurrent,155=>IgnoreHit,156=>AcceptHitAndEndSearch,
    157=>TraceRay,158=>ReportHit,159=>CallShader,160=>CreateHandleForLib,161=>PrimitiveIndex,
    168=>SetMeshOutputCounts,169=>EmitIndices,170=>GetMeshPayload,
    171=>StoreVertexOutput,172=>StorePrimitiveOutput,173=>DispatchMesh,
}
