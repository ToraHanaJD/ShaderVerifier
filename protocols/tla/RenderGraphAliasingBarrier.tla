---------------- MODULE RenderGraphAliasingBarrier ----------------
EXTENDS Naturals
CONSTANTS NumSlots, MaxEpoch
ASSUME NumSlots >= 1 /\ MaxEpoch >= 1
Slots == 1..NumSlots
VARIABLES layout, epoch, writing, reading, barrierIssued
vars == <<layout, epoch, writing, reading, barrierIssued>>

TypeOK ==
  /\ layout \in [Slots -> {"free", "attachment", "dirty", "shaderRead"}]
  /\ epoch \in [Slots -> 0..MaxEpoch]
  /\ writing \in [Slots -> BOOLEAN] /\ reading \in [Slots -> BOOLEAN]
  /\ barrierIssued \in [Slots -> BOOLEAN]

Init ==
  /\ layout = [s \in Slots |-> "free"]
  /\ epoch = [s \in Slots |-> 0]
  /\ writing = [s \in Slots |-> FALSE]
  /\ reading = [s \in Slots |-> FALSE]
  /\ barrierIssued = [s \in Slots |-> FALSE]

AllocateSlot(s) ==
  /\ layout[s] = "free" /\ epoch[s] < MaxEpoch
  /\ layout' = [layout EXCEPT ![s] = "attachment"]
  /\ epoch' = [epoch EXCEPT ![s] = @ + 1]
  /\ UNCHANGED <<writing, reading, barrierIssued>>

BeginPass(s) ==
  /\ layout[s] = "attachment" /\ ~writing[s]
  /\ writing' = [writing EXCEPT ![s] = TRUE]
  /\ UNCHANGED <<layout, epoch, reading, barrierIssued>>

CompletePass(s) ==
  /\ writing[s]
  /\ writing' = [writing EXCEPT ![s] = FALSE]
  /\ layout' = [layout EXCEPT ![s] = "dirty"]
  /\ barrierIssued' = [barrierIssued EXCEPT ![s] = FALSE]
  /\ UNCHANGED <<epoch, reading>>

TransitionLayout(s) ==
  /\ layout[s] = "dirty"
  /\ layout' = [layout EXCEPT ![s] = "shaderRead"]
  /\ UNCHANGED <<epoch, writing, reading, barrierIssued>>

IssueAliasingBarrier(s) ==
  /\ layout[s] = "shaderRead" /\ ~barrierIssued[s]
  /\ barrierIssued' = [barrierIssued EXCEPT ![s] = TRUE]
  /\ UNCHANGED <<layout, epoch, writing, reading>>

BeginAliasRead(s) ==
  /\ layout[s] = "shaderRead" /\ barrierIssued[s] /\ ~writing[s] /\ ~reading[s]
  /\ reading' = [reading EXCEPT ![s] = TRUE]
  /\ UNCHANGED <<layout, epoch, writing, barrierIssued>>

ReleaseSlot(s) ==
  /\ reading[s]
  /\ reading' = [reading EXCEPT ![s] = FALSE]
  /\ layout' = [layout EXCEPT ![s] = "free"]
  /\ barrierIssued' = [barrierIssued EXCEPT ![s] = FALSE]
  /\ UNCHANGED <<epoch, writing>>

Next ==
  \E s \in Slots :
    \/ AllocateSlot(s) \/ BeginPass(s) \/ CompletePass(s)
    \/ TransitionLayout(s) \/ IssueAliasingBarrier(s)
    \/ BeginAliasRead(s) \/ ReleaseSlot(s)

NoConcurrentAliasedUse == \A s \in Slots : ~(writing[s] /\ reading[s])
AliasingBarrierBeforeReuse ==
  \A s \in Slots : reading[s] => (layout[s] = "shaderRead" /\ barrierIssued[s])
SlotLayoutConsistency ==
  \A s \in Slots :
    /\ layout[s] = "free" => ~writing[s]
    /\ barrierIssued[s] => layout[s] = "shaderRead"
Safety == TypeOK /\ NoConcurrentAliasedUse /\ AliasingBarrierBeforeReuse /\ SlotLayoutConsistency

Fairness ==
  /\ \A s \in Slots : WF_vars(BeginPass(s))
  /\ \A s \in Slots : WF_vars(CompletePass(s))
  /\ \A s \in Slots : WF_vars(TransitionLayout(s))
  /\ \A s \in Slots : WF_vars(IssueAliasingBarrier(s))
  /\ \A s \in Slots : WF_vars(BeginAliasRead(s))
  /\ \A s \in Slots : WF_vars(ReleaseSlot(s))
Spec == Init /\ [][Next]_vars /\ Fairness
EventuallyFree == \A s \in Slots : (layout[s] # "free") ~> (layout[s] = "free")
============================================================================
