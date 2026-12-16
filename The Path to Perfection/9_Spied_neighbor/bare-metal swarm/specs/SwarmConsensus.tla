--------------------------- MODULE SwarmConsensus ---------------------------
EXTENDS Integers, Sequences

CONSTANTS N, Quorum, Values

VARIABLES votes, decided

(* Инициализация *)
Init ==
    /\ votes = [i \in 1..N |-> {}]
    /\ decided = [i \in 1..N |-> "none"]

(* Узел i голосует за значение v *)
Vote(i, v) ==
    /\ v \in Values
    /\ votes' = [votes EXCEPT ![i] = @ \union {v}]
    /\ decided' = decided
    /\ UNCHANGED <<decided>>

(* Узел i коммитит v, если кворум *)
Commit(i, v) ==
    /\ v \in Values
    /\ Cardinality({j \in 1..N : v \in votes[j]}) >= Quorum
    /\ decided' = [decided EXCEPT ![i] = v]
    /\ UNCHANGED <<votes>>

(* Следующий шаг *)
Next ==
    \/ \E i \in 1..N, v \in Values : Vote(i, v)
    \/ \E i \in 1..N, v \in Values : Commit(i, v)

(* Инвариант безопасности: нет двух разных решений *)
Safety ==
    \A i, j \in 1..N :
        (decided[i] /= "none" /\ decided[j] /= "none") => decided[i] = decided[j]

(* Спецификация *)
Spec == Init /\ [][Next]_<<votes, decided>> /\ Safety
=============================================================================
