-------------------------- MODULE UEMeshDrawCommands --------------------------
EXTENDS Naturals, Sequences
(* One pass, an already ordered visible list, and a fixed vertex factory
   and pipeline state. Binding IDs represent matching shader bindings.
   A pass holds references to the resources used by submitted instances. *)
CONSTANTS InstanceLimit, DrawCount
ASSUME InstanceLimit >= 1 /\ DrawCount >= 1
Bindings == 1..2
VARIABLES cached, instanceRun, passRefs, gathered, retired, sawFull, sawRemainder
vars == <<cached, instanceRun, passRefs, gathered, retired, sawFull, sawRemainder>>

Init ==
  /\ cached = [b \in Bindings |-> FALSE]
  /\ instanceRun = <<>> /\ passRefs = <<>>
  /\ gathered = 0 /\ retired = 0 /\ sawFull = FALSE /\ sawRemainder = FALSE

CacheCommand(b) ==
  /\ ~cached[b]
  /\ cached' = [cached EXCEPT ![b] = TRUE]
  /\ UNCHANGED <<instanceRun, passRefs, gathered, retired, sawFull, sawRemainder>>

RecreateUniformBuffer(b) ==
  /\ cached[b]
  /\ \A i \in 1..Len(instanceRun) : instanceRun[i].binding # b
  /\ \A i \in 1..Len(passRefs) : passRefs[i].binding # b
  /\ cached' = [cached EXCEPT ![b] = FALSE]
  /\ UNCHANGED <<instanceRun, passRefs, gathered, retired, sawFull, sawRemainder>>

GatherVisible(b) ==
  /\ cached[b] /\ gathered < DrawCount /\ Len(instanceRun) < InstanceLimit
  /\ \A i \in 1..Len(instanceRun) : instanceRun[i].binding = b
  /\ instanceRun' = Append(instanceRun, [binding |-> b, primitive |-> gathered + 1])
  /\ gathered' = gathered + 1
  /\ UNCHANGED <<cached, passRefs, retired, sawFull, sawRemainder>>

SubmitInstances ==
  /\ Len(instanceRun) > 0
  /\ passRefs' = passRefs \o instanceRun /\ instanceRun' = <<>>
  /\ sawFull' = (sawFull \/ Len(instanceRun) = InstanceLimit)
  /\ sawRemainder' = (sawRemainder \/ (sawFull /\ gathered = DrawCount /\ Len(instanceRun) < InstanceLimit))
  /\ UNCHANGED <<cached, gathered, retired>>

RetireReference ==
  /\ Len(passRefs) > 0
  /\ passRefs' = Tail(passRefs) /\ retired' = retired + 1
  /\ UNCHANGED <<cached, instanceRun, gathered, sawFull, sawRemainder>>

Next ==
  \/ SubmitInstances \/ RetireReference
  \/ \E b \in Bindings : CacheCommand(b) \/ RecreateUniformBuffer(b) \/ GatherVisible(b)

LiveReferences(list) == \A i \in 1..Len(list) : cached[list[i].binding]
Safety ==
  /\ cached \in [Bindings -> BOOLEAN] /\ sawFull \in BOOLEAN /\ sawRemainder \in BOOLEAN
  /\ Len(instanceRun) <= InstanceLimit /\ Len(passRefs) <= DrawCount
  /\ gathered \in 0..DrawCount /\ retired \in 0..DrawCount
  /\ LiveReferences(instanceRun) /\ LiveReferences(passRefs)
  /\ \A i \in 1..Len(instanceRun) : instanceRun[i].binding = instanceRun[1].binding
  /\ gathered = retired + Len(passRefs) + Len(instanceRun)
  /\ \A i \in 1..Len(passRefs) : passRefs[i].primitive = retired + i
  /\ \A i \in 1..Len(instanceRun) : instanceRun[i].primitive = retired + Len(passRefs) + i

Fairness ==
  /\ WF_vars(SubmitInstances)
  /\ WF_vars(RetireReference)
Spec == Init /\ [][Next]_vars /\ Fairness
ReferencesRetire == (gathered > retired) ~> (gathered = retired)
=============================================================================
