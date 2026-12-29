from odysseus.basis import Axiom, BASIS, AXIOM_DESCRIPTIONS


def test_basis_size_is_7():
    assert len(BASIS) == 7


def test_basis_contains_all_axioms():
    assert set(BASIS) == set(Axiom)


def test_every_axiom_has_description():
    for a in BASIS:
        assert a in AXIOM_DESCRIPTIONS
        info = AXIOM_DESCRIPTIONS[a]
        assert info.name and info.description and info.empirical_status in {
            "metaphysical", "testable", "verified"
        }


def test_axiom_values():
    assert {a.value for a in BASIS} == {"R", "L", "F", "M", "S", "C", "U"}
