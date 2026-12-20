---------------- MODULE SessionResourceConservation ----------------
EXTENDS Naturals
CONSTANT MaxPendingRetirements
ASSUME MaxPendingRetirements >= 1
VARIABLES sessionState, rtCount, depthCount, vertexBufferCount, descriptorPoolCount, pendingRetirements
vars == <<sessionState, rtCount, depthCount, vertexBufferCount, descriptorPoolCount, pendingRetirements>>

TypeOK ==
  /\ sessionState \in {"closed", "alloc_rt", "alloc_depth", "alloc_vb",
                       "open", "closing", "device_lost"}
  /\ rtCount \in 0..2 /\ depthCount \in 0..2 /\ vertexBufferCount \in 0..2
  /\ descriptorPoolCount \in 0..(MaxPendingRetirements + 1)
  /\ pendingRetirements \in 0..MaxPendingRetirements

Init ==
  /\ sessionState = "closed"
  /\ rtCount = 0 /\ depthCount = 0 /\ vertexBufferCount = 0
  /\ descriptorPoolCount = 0 /\ pendingRetirements = 0

BeginOpen ==
  /\ sessionState = "closed" /\ sessionState' = "alloc_rt" /\ rtCount' = 1
  /\ UNCHANGED <<depthCount, vertexBufferCount, descriptorPoolCount, pendingRetirements>>

AllocDepth ==
  /\ sessionState = "alloc_rt" /\ sessionState' = "alloc_depth" /\ depthCount' = 1
  /\ UNCHANGED <<rtCount, vertexBufferCount, descriptorPoolCount, pendingRetirements>>

AllocVertexBuffer ==
  /\ sessionState = "alloc_depth" /\ sessionState' = "alloc_vb" /\ vertexBufferCount' = 1
  /\ UNCHANGED <<rtCount, depthCount, descriptorPoolCount, pendingRetirements>>

FinishOpen ==
  /\ sessionState = "alloc_vb" /\ sessionState' = "open" /\ descriptorPoolCount' = 1
  /\ UNCHANGED <<rtCount, depthCount, vertexBufferCount, pendingRetirements>>

RollbackFromRt ==
  /\ sessionState = "alloc_rt" /\ sessionState' = "closed" /\ rtCount' = 0
  /\ UNCHANGED <<depthCount, vertexBufferCount, descriptorPoolCount, pendingRetirements>>

RollbackFromDepth ==
  /\ sessionState = "alloc_depth" /\ sessionState' = "closed"
  /\ rtCount' = 0 /\ depthCount' = 0
  /\ UNCHANGED <<vertexBufferCount, descriptorPoolCount, pendingRetirements>>

RollbackFromVertexBuffer ==
  /\ sessionState = "alloc_vb" /\ sessionState' = "closed"
  /\ rtCount' = 0 /\ depthCount' = 0 /\ vertexBufferCount' = 0
  /\ UNCHANGED <<descriptorPoolCount, pendingRetirements>>

RejectDuplicateOpen ==
  /\ sessionState \in {"alloc_rt", "alloc_depth", "alloc_vb", "open"}
  /\ UNCHANGED vars

RotateDescriptorPool ==
  /\ sessionState = "open" /\ pendingRetirements < MaxPendingRetirements
  /\ pendingRetirements' = pendingRetirements + 1
  /\ descriptorPoolCount' = descriptorPoolCount + 1
  /\ UNCHANGED <<sessionState, rtCount, depthCount, vertexBufferCount>>

DrainOneRetirement ==
  /\ pendingRetirements > 0 /\ descriptorPoolCount > 0
  /\ pendingRetirements' = pendingRetirements - 1
  /\ descriptorPoolCount' = descriptorPoolCount - 1
  /\ UNCHANGED <<sessionState, rtCount, depthCount, vertexBufferCount>>

BeginClose ==
  /\ sessionState = "open" /\ sessionState' = "closing"
  /\ rtCount' = 0 /\ depthCount' = 0 /\ vertexBufferCount' = 0
  /\ descriptorPoolCount' = pendingRetirements /\ UNCHANGED pendingRetirements

FinishClose ==
  /\ sessionState = "closing" /\ pendingRetirements = 0
  /\ sessionState' = "closed" /\ rtCount' = 0 /\ depthCount' = 0
  /\ vertexBufferCount' = 0 /\ descriptorPoolCount' = 0 /\ pendingRetirements' = 0

OnDeviceLost ==
  /\ sessionState \notin {"closed", "device_lost"} /\ sessionState' = "device_lost"
  /\ UNCHANGED <<rtCount, depthCount, vertexBufferCount, descriptorPoolCount, pendingRetirements>>

RecoverDeviceLost ==
  /\ sessionState = "device_lost"
  /\ sessionState' = "closed" /\ rtCount' = 0 /\ depthCount' = 0
  /\ vertexBufferCount' = 0 /\ descriptorPoolCount' = 0 /\ pendingRetirements' = 0

Next ==
  \/ BeginOpen \/ AllocDepth \/ AllocVertexBuffer \/ FinishOpen
  \/ RollbackFromRt \/ RollbackFromDepth \/ RollbackFromVertexBuffer
  \/ RejectDuplicateOpen \/ RotateDescriptorPool \/ DrainOneRetirement
  \/ BeginClose \/ FinishClose \/ OnDeviceLost \/ RecoverDeviceLost

ConservationAtClosed ==
  sessionState = "closed" => (rtCount = 0 /\ depthCount = 0 /\ vertexBufferCount = 0
                              /\ descriptorPoolCount = 0 /\ pendingRetirements = 0)
ActiveSessionConservation ==
  sessionState = "open" => (rtCount = 1 /\ depthCount = 1 /\ vertexBufferCount = 1
                            /\ descriptorPoolCount = 1 + pendingRetirements)
ClosingDrainBound ==
  sessionState = "closing" => (rtCount = 0 /\ depthCount = 0 /\ vertexBufferCount = 0
                               /\ descriptorPoolCount = pendingRetirements)
Safety == TypeOK /\ ConservationAtClosed /\ ActiveSessionConservation /\ ClosingDrainBound

Fairness ==
  /\ WF_vars(DrainOneRetirement)
  /\ WF_vars(FinishClose)
  /\ WF_vars(RecoverDeviceLost)
Spec == Init /\ [][Next]_vars /\ Fairness
CleanupEventuallyClosed ==
  (sessionState \in {"closing", "device_lost"}) ~> (sessionState = "closed")
============================================================================
