---------------- MODULE AsyncQueueTimelineSemaphore ----------------
EXTENDS Naturals
CONSTANTS MaxTimeline, MaxInFlight
ASSUME MaxTimeline >= 2 /\ MaxInFlight >= 1
Timeline == 0..MaxTimeline
VARIABLES computeSubmitted, computeSignaled, gfxWaitTarget, gfxCompleted, consuming
vars == <<computeSubmitted, computeSignaled, gfxWaitTarget, gfxCompleted, consuming>>

TypeOK ==
  /\ computeSubmitted \in Timeline /\ computeSignaled \in Timeline
  /\ gfxWaitTarget \in Timeline /\ gfxCompleted \in Timeline
  /\ consuming \in BOOLEAN

Init ==
  /\ computeSubmitted = 0 /\ computeSignaled = 0
  /\ gfxWaitTarget = 0 /\ gfxCompleted = 0 /\ consuming = FALSE

SubmitCompute ==
  /\ computeSubmitted < MaxTimeline
  /\ computeSubmitted < gfxCompleted + MaxInFlight
  /\ computeSubmitted' = computeSubmitted + 1
  /\ UNCHANGED <<computeSignaled, gfxWaitTarget, gfxCompleted, consuming>>

SignalCompute ==
  /\ computeSignaled < computeSubmitted
  /\ computeSignaled' = computeSignaled + 1
  /\ UNCHANGED <<computeSubmitted, gfxWaitTarget, gfxCompleted, consuming>>

RegisterGraphicsWait ==
  /\ gfxWaitTarget = gfxCompleted /\ gfxCompleted < computeSubmitted
  /\ gfxWaitTarget' = gfxCompleted + 1
  /\ UNCHANGED <<computeSubmitted, computeSignaled, gfxCompleted, consuming>>

ConsumeGraphics ==
  /\ ~consuming /\ gfxCompleted < gfxWaitTarget /\ gfxWaitTarget <= computeSignaled
  /\ consuming' = TRUE
  /\ UNCHANGED <<computeSubmitted, computeSignaled, gfxWaitTarget, gfxCompleted>>

CompleteGraphics ==
  /\ consuming
  /\ gfxCompleted' = gfxWaitTarget /\ consuming' = FALSE
  /\ UNCHANGED <<computeSubmitted, computeSignaled, gfxWaitTarget>>

Next ==
  \/ SubmitCompute \/ SignalCompute \/ RegisterGraphicsWait
  \/ ConsumeGraphics \/ CompleteGraphics

NoEarlyGraphicsConsume == consuming => gfxWaitTarget <= computeSignaled
NoCircularOrUnsubmittedWait == gfxWaitTarget <= computeSubmitted
MonotonicTimelineOrdering ==
  /\ gfxCompleted <= computeSignaled /\ computeSignaled <= computeSubmitted
  /\ computeSubmitted <= MaxTimeline /\ computeSubmitted <= gfxCompleted + MaxInFlight
  /\ gfxCompleted <= gfxWaitTarget /\ gfxWaitTarget <= gfxCompleted + 1
  /\ consuming => gfxCompleted < gfxWaitTarget
Safety == TypeOK /\ NoEarlyGraphicsConsume /\ NoCircularOrUnsubmittedWait /\ MonotonicTimelineOrdering

Fairness ==
  /\ WF_vars(SignalCompute)
  /\ WF_vars(RegisterGraphicsWait)
  /\ WF_vars(ConsumeGraphics)
  /\ WF_vars(CompleteGraphics)
Spec == Init /\ [][Next]_vars /\ Fairness
SubmittedEventuallyComplete == (computeSubmitted > gfxCompleted) ~> (gfxCompleted = computeSubmitted)
============================================================================
