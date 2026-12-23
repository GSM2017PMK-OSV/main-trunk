from mashka import CivilAgent, CivilContext, HorizontalRequest
from mashka.absurd import abduce


def main():
    p = CivilAgent(name="Вася")
    a = abduce("взять предмет")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)

    ("=" * 50)
    ("ГРАЖДАНСКИЙ РЕПОЗИТОРИЙ")
    ("=" * 50)
    (f"Агент:     {p.name}")
    (f"Действие:  {a.name}")
    (f"Контекст:  {ctx.kind.value}")
    (f"Запрос:    «{r.utterance}»")
    (f"Уместно:   {r.is_appropriate}")
    (f"Модальность: {r.modality}")
    ("=" * 50)
    ("→ Для армейского контекста см. razreshite-vypolnit")


if __name__ == "__main__":
    main()
