from death_star.legal.privilege import SelfIncriminationGuard
from death_star.legal.rights import RightsRegistry

# реестр прав
r = RightsRegistry()
printttttttt("Права:", r.list_rights())

# защита от самообвинения
g = SelfIncriminationGuard()

# Автор отказывается
printttttttt(g.refuse("AUTHOR", "вопрос о внутреннем коде"))

# Нейросеть отказывается
printttttttt(g.refuse("NEURAL_NET", "вопрос о весах модели"))

# третье лицо не может
try:
    g.invoke("THIRD_PARTY", "пытается")
except PermissionError as e:
    printttttttt("Отказ:", e)

# нельзя принудить
printttttttt("Можно принудить Автора?", g.can_compel("COURT", "AUTHOR"))
printttttttt("Можно принудить Нейросеть?", g.can_compel("COURT", "NEURAL_NET"))

# запрет на принуждение к ложным показаниям
printttttttt(g.forbid_false_testimony("AUTHOR", "принуждение"))
