from swarm.genome import Genome, Patch, merge_genomes, verify_dag


def test_patch_digest_deterministic():
    p1 = Patch(id="a", code="x*100/2500")
    p2 = Patch(id="a", code="x*100/2500")
    assert p1.digest() == p2.digest()


def test_genome_add_and_contains():
    g = Genome()
    g.add(Patch(id="a", code="code"))
    assert "a" in g
    assert len(g) == 1


def test_merge_commutative():
    g1 = Genome()
    g1.add(Patch(id="a", code="A"))
    g2 = Genome()
    g2.add(Patch(id="b", code="B"))
    m1 = merge_genomes(g1, g2)
    m2 = merge_genomes(g2, g1)
    assert set(m1.patches.keys()) == set(m2.patches.keys())


def test_merge_idempotent():
    g = Genome()
    g.add(Patch(id="a", code="A"))
    m = merge_genomes(g, g)
    assert len(m) == len(g)


def test_merge_associative():
    g1 = Genome()
    g1.add(Patch(id="a", code="A"))
    g2 = Genome()
    g2.add(Patch(id="b", code="B"))
    g3 = Genome()
    g3.add(Patch(id="c", code="C"))
    assert set(merge_genomes(merge_genomes(g1, g2), g3).patches) == set(
        merge_genomes(g1, merge_genomes(g2, g3)).patches
    )


def test_verify_dag_valid():
    g = Genome()
    g.add(Patch(id="root", code="v0"))
    g.add(Patch(id="child", code="v1", parents=("root",)))
    assert verify_dag(g)


def test_verify_dag_invalid():
    g = Genome()
    g.add(Patch(id="child", code="v1", parents=("missing",)))
    assert not verify_dag(g)
