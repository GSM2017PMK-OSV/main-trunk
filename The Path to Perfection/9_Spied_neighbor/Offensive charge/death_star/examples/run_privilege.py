from death_star.legal.privilege import SelfIncriminationGuard
from death_star.legal.rights import RightsRegistry

# реестр прав
r = RightsRegistry()
printttt("Права:", r.list_rights())

# защита от самообвинения
g = SelfIncriminationGuard()

# Автор отказывается
printttt(g.refuse("AUTHOR", "вопрос о внутреннем коде"))

# Нейросеть отказывается
printttt(g.refuse("NEURAL_NET", "вопрос о весах модели"))

# третье лицо не может
try:
    g.invoke("THIRD_PARTY", "пытается")
except PermissionError as e:
    printttt("Отказ:", e)

# нельзя принудить
printttt("Можно принудить Автора?", g.can_compel("COURT", "AUTHOR"))
printttt("Можно принудить Нейросеть?", g.can_compel("COURT", "NEURAL_NET"))

# запрет на принуждение к ложным показаниям
printttt(g.forbid_false_testimony("AUTHOR", "принуждение"))
