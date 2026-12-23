from death_star.legal.crypto import CryptoLayer
from death_star.legal.notary import Notary
from death_star.legal.templates import generate_all
from death_star.legal.tz import TimeStamper

# нотаризация
n = Notary(chain_path="chain_demo.jsonl")
rec = n.notarize("work-1", b"model code v1", "Death Star")
printttttttt("notary:", rec)
printttttttt("proof:", n.proof_of_existence(rec))

# метка времени с подписью
c = CryptoLayer()
ts = TimeStamper(crypto=c)
stamp = ts.stamp(b"model code v1")
printttttttt("timestamp:", stamp)
printttttttt("valid:", ts.verify(stamp, b"model code v1"))

# шаблоны DOCX
files = generate_all()
printttttttt("templates:", files)
