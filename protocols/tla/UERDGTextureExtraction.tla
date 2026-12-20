---------------------- MODULE UERDGTextureExtraction ----------------------
EXTENDS Naturals
(* The serial identifies the graph owning the RDG handle. The pooled
   texture keeps its original producer ID after import. Zero is null.
   This client retains stable extraction output storage until Execute. *)
CONSTANT MaxGraphs
ASSUME MaxGraphs >= 2
VARIABLES stage, serial, rdgHandleGraph, pooledOwner
vars == <<stage, serial, rdgHandleGraph, pooledOwner>>

Init ==
  /\ stage = "idle" /\ serial = 0
  /\ rdgHandleGraph = 0 /\ pooledOwner = 0

CreateTexture ==
  /\ stage = "idle" /\ serial < MaxGraphs
  /\ stage' = "setup" /\ serial' = serial + 1
  /\ rdgHandleGraph' = serial + 1 /\ UNCHANGED pooledOwner

ExecuteWithoutExtraction ==
  /\ stage = "setup" /\ stage' = "idle"
  /\ rdgHandleGraph' = 0 /\ UNCHANGED <<serial, pooledOwner>>

QueueTextureExtraction ==
  /\ stage = "setup" /\ serial < MaxGraphs
  /\ stage' = "queued" /\ UNCHANGED <<serial, rdgHandleGraph, pooledOwner>>

ExecuteProducer ==
  /\ stage = "queued" /\ stage' = "extracted"
  /\ pooledOwner' = serial /\ rdgHandleGraph' = 0 /\ UNCHANGED serial

RegisterExternalTexture ==
  /\ stage = "extracted" /\ serial < MaxGraphs
  /\ serial' = serial + 1 /\ rdgHandleGraph' = serial + 1
  /\ stage' = "registered" /\ UNCHANGED pooledOwner

ExecuteConsumer ==
  /\ stage = "registered" /\ stage' = "idle"
  /\ rdgHandleGraph' = 0 /\ pooledOwner' = 0 /\ UNCHANGED serial

Next ==
  \/ CreateTexture \/ ExecuteWithoutExtraction \/ QueueTextureExtraction
  \/ ExecuteProducer \/ RegisterExternalTexture \/ ExecuteConsumer

Safety ==
  /\ stage \in {"idle","setup","queued","extracted","registered"}
  /\ serial \in 0..MaxGraphs /\ rdgHandleGraph \in 0..MaxGraphs /\ pooledOwner \in 0..MaxGraphs
  /\ stage \in {"idle","setup","queued"} => pooledOwner = 0
  /\ rdgHandleGraph = (IF stage \in {"setup","queued","registered"} THEN serial ELSE 0)
  /\ stage = "registered" => (pooledOwner > 0 /\ pooledOwner + 1 = serial /\ rdgHandleGraph # pooledOwner)
  /\ stage = "extracted" => (pooledOwner = serial /\ pooledOwner > 0)
  /\ stage # "idle" => serial > 0
  /\ stage \in {"queued","extracted"} => serial < MaxGraphs

Fairness ==
  /\ WF_vars(ExecuteWithoutExtraction)
  /\ WF_vars(ExecuteProducer)
  /\ WF_vars(RegisterExternalTexture)
  /\ WF_vars(ExecuteConsumer)
Spec == Init /\ [][Next]_vars /\ Fairness
EventuallyConsumed ==
  /\ (stage = "queued") ~> (stage = "extracted")
  /\ (stage = "extracted") ~> (stage = "registered")
  /\ (stage = "registered") ~> (stage = "idle")
=============================================================================
