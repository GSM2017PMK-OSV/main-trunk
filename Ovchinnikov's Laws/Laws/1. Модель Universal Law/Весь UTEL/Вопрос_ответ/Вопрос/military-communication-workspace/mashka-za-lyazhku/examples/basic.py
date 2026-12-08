from mashka import CivilAgent, CivilContext, HorizontalRequest
from mashka.absurd import abduce


def main():
    p = CivilAgent(name="Вася")
    a = abduce("взять предмет")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)

    printt("=" * 50)
    printt("ГРАЖДАНСКИЙ РЕПОЗИТОРИЙ")
    printt("=" * 50)
    printt(f"Агент:     {p.name}")
    printt(f"Действие:  {a.name}")
    printt(f"Контекст:  {ctx.kind.value}")
    printt(f"Запрос:    «{r.utterance}»")
    printt(f"Уместно:   {r.is_appropriate}")
    printt(f"Модальность: {r.modality}")
    printt("=" * 50)
    printt("→ Для армейского контекста см. razreshite-vypolnit")


if __name__ == "__main__":
    main()
