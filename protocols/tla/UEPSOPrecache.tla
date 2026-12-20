---------------------------- MODULE UEPSOPrecache ----------------------------
EXTENDS Naturals
(* Model a component that delays its scene proxy until the PSOs for its
   base and depth passes have both finished. The request slot can still
   belong to an obsolete material. Zero denotes an absent completion. *)
CONSTANT MaxMaterials
ASSUME MaxMaterials >= 1
VARIABLES materialKey, pendingKey, basePassKey, depthPassKey, allRequiredReady, sceneProxy
vars == <<materialKey, pendingKey, basePassKey, depthPassKey, allRequiredReady, sceneProxy>>

Init ==
  /\ materialKey = 0 /\ pendingKey = 0 /\ basePassKey = 0 /\ depthPassKey = 0
  /\ allRequiredReady = FALSE /\ sceneProxy = FALSE

RequestMaterial ==
  /\ materialKey < MaxMaterials /\ materialKey' = materialKey + 1
  /\ basePassKey' = 0 /\ depthPassKey' = 0
  /\ allRequiredReady' = FALSE /\ sceneProxy' = FALSE
  /\ UNCHANGED pendingKey

PrecachePSOs ==
  /\ materialKey > 0 /\ ~allRequiredReady /\ pendingKey = 0
  /\ pendingKey' = materialKey
  /\ UNCHANGED <<materialKey, basePassKey, depthPassKey, allRequiredReady, sceneProxy>>

Current == pendingKey = materialKey /\ pendingKey # 0
BasePassReady ==
  /\ Current /\ basePassKey = 0
  /\ basePassKey' = pendingKey
  /\ UNCHANGED <<materialKey, pendingKey, depthPassKey, allRequiredReady, sceneProxy>>

DepthPassReady ==
  /\ Current /\ depthPassKey = 0
  /\ depthPassKey' = pendingKey
  /\ UNCHANGED <<materialKey, pendingKey, basePassKey, allRequiredReady, sceneProxy>>

DiscardStaleResult ==
  /\ pendingKey # 0 /\ pendingKey < materialKey
  /\ pendingKey' = 0
  /\ UNCHANGED <<materialKey, basePassKey, depthPassKey, allRequiredReady, sceneProxy>>

BothReady == materialKey # 0 /\ basePassKey = materialKey /\ depthPassKey = materialKey
CompletePrecache ==
  /\ Current /\ BothReady
  /\ pendingKey' = 0 /\ allRequiredReady' = TRUE
  /\ UNCHANGED <<materialKey, basePassKey, depthPassKey, sceneProxy>>

CreateSceneProxy ==
  /\ allRequiredReady /\ ~sceneProxy /\ sceneProxy' = TRUE
  /\ UNCHANGED <<materialKey, pendingKey, basePassKey, depthPassKey, allRequiredReady>>

Next ==
  \/ RequestMaterial \/ PrecachePSOs \/ BasePassReady \/ DepthPassReady
  \/ DiscardStaleResult \/ CompletePrecache \/ CreateSceneProxy

Safety ==
  /\ {materialKey, pendingKey, basePassKey, depthPassKey} \subseteq 0..MaxMaterials
  /\ sceneProxy \in BOOLEAN /\ allRequiredReady \in BOOLEAN
  /\ sceneProxy => BothReady
  /\ basePassKey \in {0, materialKey} /\ depthPassKey \in {0, materialKey}

Fairness ==
  /\ WF_vars(PrecachePSOs)
  /\ WF_vars(BasePassReady)
  /\ WF_vars(DepthPassReady)
  /\ WF_vars(DiscardStaleResult)
  /\ WF_vars(CompletePrecache)
  /\ WF_vars(CreateSceneProxy)
Spec == Init /\ [][Next]_vars /\ Fairness
LatestProxyCreated == (materialKey > 0) ~> sceneProxy
===============================================================================
