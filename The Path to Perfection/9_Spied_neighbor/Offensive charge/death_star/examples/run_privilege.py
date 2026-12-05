from death_star.legal.privilege import SelfIncriminationGuard
from death_star.legal.rights import RightsRegistry

# реестр прав
r = RightsRegistry()
print("Права:", r.list_rights())

# защита от самообвинения
g = SelfIncriminationGuard()

# Автор отказывается
print(g.refuse("AUTHOR", "вопрос о внутреннем коде"))

# Нейросеть отказывается
print(g.refuse("NEURAL_NET", "вопрос о весах модели"))

# третье лицо не может
try:
    g.invoke("THIRD_PARTY", "пытается")
except PermissionError as e:
    print("Отказ:", e)

# нельзя принудить
print("Можно принудить Автора?", g.can_compel("COURT", "AUTHOR"))
print("Можно принудить Нейросеть?", g.can_compel("COURT", "NEURAL_NET"))

# запрет на принуждение к ложным показаниям
print(g.forbid_false_testimony("AUTHOR", "принуждение"))
