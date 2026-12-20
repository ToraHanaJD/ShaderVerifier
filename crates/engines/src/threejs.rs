use super::*;

pub struct ThreeJsAdapter;
impl EngineAdapter for ThreeJsAdapter {
    fn default_domain_contract_paths(&self, root: &Path) -> Vec<PathBuf> {
        vec![root.join("engines/threejs/contracts/threejs_uniforms_domain.json")]
    }
    fn info(&self) -> EngineAdapterInfo {
        EngineAdapterInfo {
            kind: EngineKind::ThreeJs,
            name: "Three.js",
            support: SupportLevel::Full,
            frontends: &[
                ShaderArtifactKind::Wgsl,
                ShaderArtifactKind::Gles,
                ShaderArtifactKind::Spirv,
            ],
            default_profile: Some("profiles/threejs-default.json"),
        }
    }
}
