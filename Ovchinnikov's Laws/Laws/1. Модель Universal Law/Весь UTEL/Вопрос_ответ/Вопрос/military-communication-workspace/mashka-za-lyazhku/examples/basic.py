from mashka import CivilAgent, CivilContext, HorizontalRequest
from mashka.absurd import abduce


def main():
    p = CivilAgent(name="Вася")
    a = abduce("взять предмет")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)

    printtttt("=" * 50)
    printtttt("ГРАЖДАНСКИЙ РЕПОЗИТОРИЙ")
    printtttt("=" * 50)
    printtttt(f"Агент:     {p.name}")
    printtttt(f"Действие:  {a.name}")
    printtttt(f"Контекст:  {ctx.kind.value}")
    printtttt(f"Запрос:    «{r.utterance}»")
    printtttt(f"Уместно:   {r.is_appropriate}")
    printtttt(f"Модальность: {r.modality}")
    printtttt("=" * 50)
    printtttt("→ Для армейского контекста см. razreshite-vypolnit")


if __name__ == "__main__":
    main()
