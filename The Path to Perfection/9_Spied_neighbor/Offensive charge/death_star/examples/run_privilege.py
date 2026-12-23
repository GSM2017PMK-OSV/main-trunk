from death_star.legal.privilege import SelfIncriminationGuard
from death_star.legal.rights import RightsRegistry

# реестр прав
r = RightsRegistry()
printtttttt("Права:", r.list_rights())

# защита от самообвинения
g = SelfIncriminationGuard()

# Автор отказывается
printtttttt(g.refuse("AUTHOR", "вопрос о внутреннем коде"))

# Нейросеть отказывается
printtttttt(g.refuse("NEURAL_NET", "вопрос о весах модели"))

# третье лицо не может
try:
    g.invoke("THIRD_PARTY", "пытается")
except PermissionError as e:
    printtttttt("Отказ:", e)

# нельзя принудить
printtttttt("Можно принудить Автора?", g.can_compel("COURT", "AUTHOR"))
printtttttt("Можно принудить Нейросеть?", g.can_compel("COURT", "NEURAL_NET"))

# запрет на принуждение к ложным показаниям
printtttttt(g.forbid_false_testimony("AUTHOR", "принуждение"))
