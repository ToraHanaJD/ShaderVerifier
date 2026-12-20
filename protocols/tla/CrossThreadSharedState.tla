---------------- MODULE CrossThreadSharedState ----------------
EXTENDS Naturals
CONSTANT NumWorkers
ASSUME NumWorkers >= 1
Workers == 1..NumWorkers
VARIABLES lockState, ownerWriting, workerReading, readerCount, stateEpoch
vars == <<lockState, ownerWriting, workerReading, readerCount, stateEpoch>>

TypeOK ==
  /\ lockState \in {"unlocked", "writer_held", "readers_held"}
  /\ ownerWriting \in BOOLEAN /\ workerReading \in [Workers -> BOOLEAN]
  /\ readerCount \in 0..NumWorkers /\ stateEpoch \in 0..3

Init ==
  /\ lockState = "unlocked" /\ ownerWriting = FALSE
  /\ workerReading = [w \in Workers |-> FALSE] /\ readerCount = 0 /\ stateEpoch = 0

OwnerAcquireWrite ==
  /\ lockState = "unlocked" /\ readerCount = 0
  /\ lockState' = "writer_held" /\ ownerWriting' = TRUE
  /\ UNCHANGED <<workerReading, readerCount, stateEpoch>>

OwnerCommitWrite ==
  /\ ownerWriting /\ ownerWriting' = FALSE /\ lockState' = "unlocked"
  /\ stateEpoch' = IF stateEpoch = 3 THEN 0 ELSE stateEpoch + 1
  /\ UNCHANGED <<workerReading, readerCount>>

WorkerAcquireRead(w) ==
  /\ ~workerReading[w] /\ lockState # "writer_held"
  /\ lockState' = "readers_held" /\ workerReading' = [workerReading EXCEPT ![w] = TRUE]
  /\ readerCount' = readerCount + 1
  /\ UNCHANGED <<ownerWriting, stateEpoch>>

WorkerReleaseRead(w) ==
  /\ workerReading[w]
  /\ workerReading' = [workerReading EXCEPT ![w] = FALSE]
  /\ readerCount' = readerCount - 1
  /\ lockState' = IF readerCount = 1 THEN "unlocked" ELSE lockState
  /\ UNCHANGED <<ownerWriting, stateEpoch>>

Next ==
  \/ OwnerAcquireWrite \/ OwnerCommitWrite
  \/ \E w \in Workers : WorkerAcquireRead(w) \/ WorkerReleaseRead(w)

NoConcurrentUnsyncReadWrite ==
  \A w \in Workers : ~(ownerWriting /\ workerReading[w])
LockMatchesActiveUsers ==
  /\ ownerWriting => (lockState = "writer_held" /\ readerCount = 0)
  /\ readerCount > 0 => (lockState = "readers_held" /\ ~ownerWriting)
Safety == TypeOK /\ NoConcurrentUnsyncReadWrite /\ LockMatchesActiveUsers

Fairness ==
  /\ WF_vars(OwnerCommitWrite)
  /\ \A w \in Workers : WF_vars(WorkerReleaseRead(w))
Spec == Init /\ [][Next]_vars /\ Fairness
UsersEventuallyRelease ==
  /\ ownerWriting ~> ~ownerWriting
  /\ \A w \in Workers : workerReading[w] ~> ~workerReading[w]
============================================================================
