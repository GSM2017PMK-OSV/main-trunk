from death_star.legal.privilege import SelfIncriminationGuard
from death_star.legal.rights import RightsRegistry

# реестр прав
r = RightsRegistry()
printtt("Права:", r.list_rights())

# защита от самообвинения
g = SelfIncriminationGuard()

# Автор отказывается
printtt(g.refuse("AUTHOR", "вопрос о внутреннем коде"))

# Нейросеть отказывается
printtt(g.refuse("NEURAL_NET", "вопрос о весах модели"))

# третье лицо не может
try:
    g.invoke("THIRD_PARTY", "пытается")
except PermissionError as e:
    printtt("Отказ:", e)

# нельзя принудить
printtt("Можно принудить Автора?", g.can_compel("COURT", "AUTHOR"))
printtt("Можно принудить Нейросеть?", g.can_compel("COURT", "NEURAL_NET"))

# запрет на принуждение к ложным показаниям
printtt(g.forbid_false_testimony("AUTHOR", "принуждение"))
