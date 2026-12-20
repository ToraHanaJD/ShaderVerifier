use super::*;
use ShaderArtifactKind::*;

pub(crate) const ALL: &[ShaderArtifactKind] = &[Dxil, Dxbc, Spirv, Msl, Gles, Wgsl];

pub struct GenericAdapter;
impl EngineAdapter for GenericAdapter {
    fn info(&self) -> EngineAdapterInfo {
        EngineAdapterInfo {
            kind: EngineKind::Generic,
            name: "Generic",
            support: SupportLevel::Full,
            frontends: ALL,
            default_profile: None,
        }
    }
}
