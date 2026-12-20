---------------- MODULE ParallelEncodingRetirement ----------------
EXTENDS Naturals
CONSTANTS NumObjects, RetireDelay, MaxFrame
ASSUME NumObjects >= 1 /\ RetireDelay >= 1 /\ MaxFrame >= 2
Objects == 1..NumObjects
Frames == 0..MaxFrame
VARIABLES currentFrame, completedFrame, objState, submitted, encoding, retireDeadline
vars == <<currentFrame, completedFrame, objState, submitted, encoding, retireDeadline>>

TypeOK ==
  /\ currentFrame \in Frames /\ completedFrame \in Frames
  /\ objState \in [Objects -> {"live", "retiring", "freed"}]
  /\ submitted \in [Objects -> BOOLEAN] /\ encoding \in [Objects -> BOOLEAN]
  /\ retireDeadline \in [Objects -> Frames]

Init ==
  /\ currentFrame = 0 /\ completedFrame = 0
  /\ objState = [o \in Objects |-> "live"]
  /\ submitted = [o \in Objects |-> FALSE]
  /\ encoding = [o \in Objects |-> FALSE]
  /\ retireDeadline = [o \in Objects |-> 0]

SubmitForEncode(o) ==
  /\ objState[o] = "live" /\ ~submitted[o] /\ ~encoding[o]
  /\ submitted' = [submitted EXCEPT ![o] = TRUE]
  /\ UNCHANGED <<currentFrame, completedFrame, objState, encoding, retireDeadline>>

BeginParallelEncode(o) ==
  /\ submitted[o]
  /\ submitted' = [submitted EXCEPT ![o] = FALSE]
  /\ encoding' = [encoding EXCEPT ![o] = TRUE]
  /\ UNCHANGED <<currentFrame, completedFrame, objState, retireDeadline>>

FinishParallelEncode(o) ==
  /\ encoding[o]
  /\ encoding' = [encoding EXCEPT ![o] = FALSE]
  /\ UNCHANGED <<currentFrame, completedFrame, objState, submitted, retireDeadline>>

\* A hot swap can retire a queued or active object. Its deadline must be reachable.
BeginRetire(o) ==
  /\ objState[o] = "live" /\ currentFrame + RetireDelay <= MaxFrame
  /\ objState' = [objState EXCEPT ![o] = "retiring"]
  /\ retireDeadline' = [retireDeadline EXCEPT ![o] = currentFrame + RetireDelay]
  /\ UNCHANGED <<currentFrame, completedFrame, submitted, encoding>>

AdvanceFrame ==
  /\ currentFrame < MaxFrame /\ currentFrame' = currentFrame + 1
  /\ UNCHANGED <<completedFrame, objState, submitted, encoding, retireDeadline>>

GpuCompleteFrame ==
  /\ completedFrame < currentFrame /\ completedFrame' = completedFrame + 1
  /\ UNCHANGED <<currentFrame, objState, submitted, encoding, retireDeadline>>

ReclaimRetired(o) ==
  /\ objState[o] = "retiring" /\ ~submitted[o] /\ ~encoding[o]
  /\ completedFrame >= retireDeadline[o]
  /\ objState' = [objState EXCEPT ![o] = "freed"]
  /\ UNCHANGED <<currentFrame, completedFrame, submitted, encoding, retireDeadline>>

Next ==
  \/ \E o \in Objects :
       SubmitForEncode(o) \/ BeginParallelEncode(o) \/ FinishParallelEncode(o)
       \/ BeginRetire(o) \/ ReclaimRetired(o)
  \/ AdvanceFrame
  \/ GpuCompleteFrame

NoUseAfterFreeDuringEncode ==
  \A o \in Objects : (submitted[o] \/ encoding[o]) => objState[o] # "freed"
NoPrematureDeferredReclaim ==
  \A o \in Objects : objState[o] = "freed" => completedFrame >= retireDeadline[o]
FrameMonotonicity == completedFrame <= currentFrame
Safety == TypeOK /\ NoUseAfterFreeDuringEncode /\ NoPrematureDeferredReclaim /\ FrameMonotonicity

Fairness ==
  /\ \A o \in Objects : WF_vars(BeginParallelEncode(o))
  /\ \A o \in Objects : WF_vars(FinishParallelEncode(o))
  /\ WF_vars(AdvanceFrame)
  /\ WF_vars(GpuCompleteFrame)
  /\ \A o \in Objects : WF_vars(ReclaimRetired(o))
Spec == Init /\ [][Next]_vars /\ Fairness
RetiringEventuallyFreed ==
  \A o \in Objects : (objState[o] = "retiring") ~> (objState[o] = "freed")
============================================================================
