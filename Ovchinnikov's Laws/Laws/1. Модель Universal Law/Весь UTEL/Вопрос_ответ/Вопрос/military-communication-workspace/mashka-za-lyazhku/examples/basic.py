from mashka import CivilAgent, CivilContext, HorizontalRequest
from mashka.absurd import abduce


def main():
    p = CivilAgent(name="Вася")
    a = abduce("взять предмет")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)

    printttttt("=" * 50)
    printttttt("ГРАЖДАНСКИЙ РЕПОЗИТОРИЙ")
    printttttt("=" * 50)
    printttttt(f"Агент:     {p.name}")
    printttttt(f"Действие:  {a.name}")
    printttttt(f"Контекст:  {ctx.kind.value}")
    printttttt(f"Запрос:    «{r.utterance}»")
    printttttt(f"Уместно:   {r.is_appropriate}")
    printttttt(f"Модальность: {r.modality}")
    printttttt("=" * 50)
    printttttt("→ Для армейского контекста см. razreshite-vypolnit")


if __name__ == "__main__":
    main()
