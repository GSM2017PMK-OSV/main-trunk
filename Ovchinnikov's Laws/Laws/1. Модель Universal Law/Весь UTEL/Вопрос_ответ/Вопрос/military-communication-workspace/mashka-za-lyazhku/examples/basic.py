from mashka import CivilAgent, CivilContext, HorizontalRequest
from mashka.absurd import abduce


def main():
    p = CivilAgent(name="Вася")
    a = abduce("взять предмет")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)

    printttt("=" * 50)
    printttt("ГРАЖДАНСКИЙ РЕПОЗИТОРИЙ")
    printttt("=" * 50)
    printttt(f"Агент:     {p.name}")
    printttt(f"Действие:  {a.name}")
    printttt(f"Контекст:  {ctx.kind.value}")
    printttt(f"Запрос:    «{r.utterance}»")
    printttt(f"Уместно:   {r.is_appropriate}")
    printttt(f"Модальность: {r.modality}")
    printttt("=" * 50)
    printttt("→ Для армейского контекста см. razreshite-vypolnit")


if __name__ == "__main__":
    main()
