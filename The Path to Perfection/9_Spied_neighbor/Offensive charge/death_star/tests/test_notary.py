from death_star.legal.chain import LocalChain
from death_star.legal.crypto import CryptoLayer
from death_star.legal.notary import Notary
from death_star.legal.tz import TimeStamper


def test_chain_add_verify(tmp_path):
    c = LocalChain(difficulty=2, path=str(tmp_path / "chain.jsonl"))
    c.add({"x": 1})
    c.add({"x": 2})
    assert c.verify()
    assert len(c.blocks) == 2


def test_chain_tamper_detected(tmp_path):
    c = LocalChain(difficulty=2, path=str(tmp_path / "chain.jsonl"))
    c.add({"x": 1})
    c.blocks[0].data["x"] = 999
    assert not c.verify()


def test_notary(tmp_path):
    n = Notary(chain_path=str(tmp_path / "chain.jsonl"))
    rec = n.notarize("W1", b"code", "DS")
    assert n.verify(rec, b"code")
    assert not n.verify(rec, b"tampered")
    proof = n.proof_of_existence(rec)
    assert proof["chain_ok"]


def test_timestamp():
    ts = TimeStamper()
    p = ts.stamp(b"data")
    assert ts.verify(p, b"data")
    assert not ts.verify(p, b"bad")


def test_timestamp_signed():
    c = CryptoLayer()
    ts = TimeStamper(crypto=c)
    p = ts.stamp(b"data")
    assert "signature" in p
    assert ts.verify(p, b"data")
