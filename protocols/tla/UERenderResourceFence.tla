----------------------- MODULE UERenderResourceFence -----------------------
EXTENDS Naturals
(* CPU lifetime of FRenderResource owners. There is one ordered render
   command pipe. A fence includes all releases preceding that marker on
   this pipe, without claiming GPU completion. We drain the final group
   before consuming the last marker of the finite workload. *)
CONSTANTS NumResources, MaxFences
ASSUME NumResources >= 1 /\ MaxFences >= 1
Resources == 1..NumResources
Phases == {"free","initializing","live","releaseQueued","fenced","released"}
VARIABLES issued, reached, observed, life, rtReference, fenceId
vars == <<issued, reached, observed, life, rtReference, fenceId>>

TypeOK ==
  /\ issued \in 0..MaxFences /\ reached \in 0..MaxFences /\ observed \in 0..MaxFences
  /\ life \in [Resources -> Phases]
  /\ rtReference \in [Resources -> BOOLEAN]
  /\ fenceId \in [Resources -> 0..MaxFences]

Init ==
  /\ issued = 0 /\ reached = 0 /\ observed = 0
  /\ life = [r \in Resources |-> "free"]
  /\ rtReference = [r \in Resources |-> FALSE]
  /\ fenceId = [r \in Resources |-> 0]

BeginInitResource(r) ==
  /\ life[r] = "free" /\ issued < MaxFences
  /\ life' = [life EXCEPT ![r] = "initializing"]
  /\ fenceId' = [fenceId EXCEPT ![r] = 0]
  /\ UNCHANGED <<issued, reached, observed, rtReference>>

InitResource(r) ==
  /\ life[r] = "initializing"
  /\ life' = [life EXCEPT ![r] = "live"]
  /\ rtReference' = [rtReference EXCEPT ![r] = TRUE]
  /\ UNCHANGED <<issued, reached, observed, fenceId>>

BeginReleaseResource(r) ==
  /\ life[r] = "live"
  /\ life' = [life EXCEPT ![r] = "releaseQueued"]
  /\ UNCHANGED <<issued, reached, observed, rtReference, fenceId>>

BeginFence ==
  /\ issued < MaxFences
  /\ \E r \in Resources : life[r] = "releaseQueued"
  /\ (issued + 1 < MaxFences \/ \A r \in Resources : life[r] \notin {"initializing","live"})
  /\ issued' = issued + 1
  /\ life' = [r \in Resources |-> IF life[r] = "releaseQueued" THEN "fenced" ELSE life[r]]
  /\ fenceId' = [r \in Resources |-> IF life[r] = "releaseQueued" THEN issued + 1 ELSE fenceId[r]]
  /\ UNCHANGED <<reached, observed, rtReference>>

Completing(r) == life[r] = "fenced" /\ fenceId[r] <= reached + 1
PassRenderFence ==
  /\ reached < issued
  /\ reached' = reached + 1
  /\ life' = [r \in Resources |-> IF Completing(r) THEN "released" ELSE life[r]]
  /\ rtReference' = [r \in Resources |-> rtReference[r] /\ ~Completing(r)]
  /\ UNCHANGED <<issued, observed, fenceId>>

PollCompletion ==
  /\ observed < reached
  /\ observed' = reached
  /\ UNCHANGED <<issued, reached, life, rtReference, fenceId>>

FinishDestroy(r) ==
  /\ life[r] = "released" /\ fenceId[r] <= observed
  /\ life' = [life EXCEPT ![r] = "free"]
  /\ UNCHANGED <<issued, reached, observed, rtReference, fenceId>>

Next ==
  \/ BeginFence \/ PassRenderFence \/ PollCompletion
  \/ \E r \in Resources : BeginInitResource(r) \/ InitResource(r)
                          \/ BeginReleaseResource(r) \/ FinishDestroy(r)

Safety ==
  /\ TypeOK /\ observed <= reached /\ reached <= issued
  /\ \A r \in Resources :
      /\ life[r] = "free" => (~rtReference[r] /\ fenceId[r] <= observed)
      /\ (rtReference[r] <=> life[r] \in {"live","releaseQueued","fenced"})
      /\ life[r] = "released" => fenceId[r] <= reached
      /\ fenceId[r] <= issued
      /\ life[r] \in {"fenced","released"} => fenceId[r] > 0
      /\ life[r] \in {"initializing","live","releaseQueued"} => fenceId[r] = 0

Fairness ==
  /\ WF_vars(BeginFence)
  /\ WF_vars(PassRenderFence)
  /\ WF_vars(PollCompletion)
  /\ \A r \in Resources : WF_vars(InitResource(r))
  /\ \A r \in Resources : WF_vars(BeginReleaseResource(r))
  /\ \A r \in Resources : WF_vars(FinishDestroy(r))
Spec == Init /\ [][Next]_vars /\ Fairness
EventuallyFreed == \A r \in Resources : (life[r] # "free") ~> (life[r] = "free")
===============================================================================
