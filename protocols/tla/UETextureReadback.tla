--------------------------- MODULE UETextureReadback ---------------------------
EXTENDS Naturals
(* Each staging object receives a two-pixel-wide rectangle. IsReady models
   the successful poll. A successful Lock returns either a tight row pitch
   of two pixels or one extra pixel of padding. We remember the source
   stride used after the first row. *)
CONSTANTS Height, NumReadbacks
ASSUME Height >= 2 /\ NumReadbacks >= 1
Readbacks == 1..NumReadbacks
VARIABLES state, copyReady, rowPitch, rowsCopied, usedStride
vars == <<state, copyReady, rowPitch, rowsCopied, usedStride>>

Init ==
  /\ state = [s \in Readbacks |-> "idle"]
  /\ copyReady = [s \in Readbacks |-> FALSE]
  /\ rowPitch = [s \in Readbacks |-> 0]
  /\ rowsCopied = [s \in Readbacks |-> 0]
  /\ usedStride = [s \in Readbacks |-> 0]

EnqueueCopy(s) ==
  /\ state[s] = "idle" /\ state' = [state EXCEPT ![s] = "pending"]
  /\ UNCHANGED <<copyReady, rowPitch, rowsCopied, usedStride>>

IsReady(s) ==
  /\ state[s] = "pending" /\ state' = [state EXCEPT ![s] = "ready"]
  /\ copyReady' = [copyReady EXCEPT ![s] = TRUE]
  /\ UNCHANGED <<rowPitch, rowsCopied, usedStride>>

LockTight(s) ==
  /\ state[s] = "ready" /\ state' = [state EXCEPT ![s] = "mapped"]
  /\ rowPitch' = [rowPitch EXCEPT ![s] = 2]
  /\ UNCHANGED <<copyReady, rowsCopied, usedStride>>

LockPadded(s) ==
  /\ state[s] = "ready" /\ state' = [state EXCEPT ![s] = "mapped"]
  /\ rowPitch' = [rowPitch EXCEPT ![s] = 3]
  /\ UNCHANGED <<copyReady, rowsCopied, usedStride>>

CopyRow(s) ==
  /\ state[s] = "mapped" /\ rowsCopied[s] < Height
  /\ rowsCopied' = [rowsCopied EXCEPT ![s] = @ + 1]
  /\ usedStride' = [usedStride EXCEPT ![s] = IF rowsCopied[s] = 0 THEN 0 ELSE rowPitch[s]]
  /\ UNCHANGED <<state, copyReady, rowPitch>>

Unlock(s) ==
  /\ state[s] = "mapped" /\ rowsCopied[s] = Height
  /\ state' = [state EXCEPT ![s] = "unlocked"]
  /\ UNCHANGED <<copyReady, rowPitch, rowsCopied, usedStride>>

Recycle(s) ==
  /\ state[s] = "unlocked" /\ state' = [state EXCEPT ![s] = "idle"]
  /\ copyReady' = [copyReady EXCEPT ![s] = FALSE]
  /\ rowPitch' = [rowPitch EXCEPT ![s] = 0]
  /\ rowsCopied' = [rowsCopied EXCEPT ![s] = 0]
  /\ usedStride' = [usedStride EXCEPT ![s] = 0]

Next ==
  \E s \in Readbacks : EnqueueCopy(s) \/ IsReady(s) \/ LockTight(s) \/ LockPadded(s)
                         \/ CopyRow(s) \/ Unlock(s) \/ Recycle(s)
Safety ==
  /\ state \in [Readbacks -> {"idle","pending","ready","mapped","unlocked"}]
  /\ copyReady \in [Readbacks -> BOOLEAN]
  /\ rowPitch \in [Readbacks -> 0..3] /\ usedStride \in [Readbacks -> 0..3]
  /\ rowsCopied \in [Readbacks -> 0..Height]
  /\ \A s \in Readbacks :
      /\ state[s] = "mapped" => copyReady[s]
      /\ rowsCopied[s] > 1 => usedStride[s] = rowPitch[s]
      /\ state[s] = "unlocked" => rowsCopied[s] = Height
      /\ IF state[s] \in {"mapped","unlocked"} THEN rowPitch[s] \in {2,3}
          ELSE (rowPitch[s] = 0 /\ rowsCopied[s] = 0)
      /\ copyReady[s] <=> state[s] \in {"ready","mapped","unlocked"}

Fairness ==
  /\ \A s \in Readbacks : WF_vars(IsReady(s))
  /\ \A s \in Readbacks : WF_vars(LockTight(s))
  /\ \A s \in Readbacks : WF_vars(LockPadded(s))
  /\ \A s \in Readbacks : WF_vars(CopyRow(s))
  /\ \A s \in Readbacks : WF_vars(Unlock(s))
  /\ \A s \in Readbacks : WF_vars(Recycle(s))
Spec == Init /\ [][Next]_vars /\ Fairness
EveryReadbackReturns == \A s \in Readbacks : (state[s] # "idle") ~> (state[s] = "idle")
==============================================================================
