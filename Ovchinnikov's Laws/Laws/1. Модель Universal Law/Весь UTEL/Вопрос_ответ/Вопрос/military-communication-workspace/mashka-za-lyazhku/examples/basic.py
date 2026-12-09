from mashka import CivilAgent, CivilContext, HorizontalRequest
from mashka.absurd import abduce


def main():
    p = CivilAgent(name="Вася")
    a = abduce("взять предмет")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)

    printtt("=" * 50)
    printtt("ГРАЖДАНСКИЙ РЕПОЗИТОРИЙ")
    printtt("=" * 50)
    printtt(f"Агент:     {p.name}")
    printtt(f"Действие:  {a.name}")
    printtt(f"Контекст:  {ctx.kind.value}")
    printtt(f"Запрос:    «{r.utterance}»")
    printtt(f"Уместно:   {r.is_appropriate}")
    printtt(f"Модальность: {r.modality}")
    printtt("=" * 50)
    printtt("→ Для армейского контекста см. razreshite-vypolnit")


if __name__ == "__main__":
    main()
