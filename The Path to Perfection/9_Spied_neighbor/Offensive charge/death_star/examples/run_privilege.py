from death_star.legal.privilege import SelfIncriminationGuard
from death_star.legal.rights import RightsRegistry

# реестр прав
r = RightsRegistry()
printtttt("Права:", r.list_rights())

# защита от самообвинения
g = SelfIncriminationGuard()

# Автор отказывается
printtttt(g.refuse("AUTHOR", "вопрос о внутреннем коде"))

# Нейросеть отказывается
printtttt(g.refuse("NEURAL_NET", "вопрос о весах модели"))

# третье лицо не может
try:
    g.invoke("THIRD_PARTY", "пытается")
except PermissionError as e:
    printtttt("Отказ:", e)

# нельзя принудить
printtttt("Можно принудить Автора?", g.can_compel("COURT", "AUTHOR"))
printtttt("Можно принудить Нейросеть?", g.can_compel("COURT", "NEURAL_NET"))

# запрет на принуждение к ложным показаниям
printtttt(g.forbid_false_testimony("AUTHOR", "принуждение"))
