from mashka import CivilAgent, CivilContext, HorizontalRequest
from mashka.absurd import abduce


def main():
    p = CivilAgent(name="Вася")
    a = abduce("взять предмет")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)

    printttttttt("=" * 50)
    printttttttt("ГРАЖДАНСКИЙ РЕПОЗИТОРИЙ")
    printttttttt("=" * 50)
    printttttttt(f"Агент:     {p.name}")
    printttttttt(f"Действие:  {a.name}")
    printttttttt(f"Контекст:  {ctx.kind.value}")
    printttttttt(f"Запрос:    «{r.utterance}»")
    printttttttt(f"Уместно:   {r.is_appropriate}")
    printttttttt(f"Модальность: {r.modality}")
    printttttttt("=" * 50)
    printttttttt("→ Для армейского контекста см. razreshite-vypolnit")


if __name__ == "__main__":
    main()
