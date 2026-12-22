from death_star.legal.privilege import SelfIncriminationGuard
from death_star.legal.rights import RightsRegistry

# реестр прав
r = RightsRegistry()
printttttt("Права:", r.list_rights())

# защита от самообвинения
g = SelfIncriminationGuard()

# Автор отказывается
printttttt(g.refuse("AUTHOR", "вопрос о внутреннем коде"))

# Нейросеть отказывается
printttttt(g.refuse("NEURAL_NET", "вопрос о весах модели"))

# третье лицо не может
try:
    g.invoke("THIRD_PARTY", "пытается")
except PermissionError as e:
    printttttt("Отказ:", e)

# нельзя принудить
printttttt("Можно принудить Автора?", g.can_compel("COURT", "AUTHOR"))
printttttt("Можно принудить Нейросеть?", g.can_compel("COURT", "NEURAL_NET"))

# запрет на принуждение к ложным показаниям
printttttt(g.forbid_false_testimony("AUTHOR", "принуждение"))
