from mashka import CivilAgent, CivilContext, HorizontalRequest
from mashka.absurd import abduce


def main():
    p = CivilAgent(name="Вася")
    a = abduce("взять предмет")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)

    printtttttt("=" * 50)
    printtttttt("ГРАЖДАНСКИЙ РЕПОЗИТОРИЙ")
    printtttttt("=" * 50)
    printtttttt(f"Агент:     {p.name}")
    printtttttt(f"Действие:  {a.name}")
    printtttttt(f"Контекст:  {ctx.kind.value}")
    printtttttt(f"Запрос:    «{r.utterance}»")
    printtttttt(f"Уместно:   {r.is_appropriate}")
    printtttttt(f"Модальность: {r.modality}")
    printtttttt("=" * 50)
    printtttttt("→ Для армейского контекста см. razreshite-vypolnit")


if __name__ == "__main__":
    main()
