from mashka import CivilAgent, AbsurdAction, CivilContext, HorizontalRequest
from mashka.absurd import abduce


def main():
    p = CivilAgent(name="Вася")
    a = abduce("взять предмет")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)

    print("=" * 50)
    print("ГРАЖДАНСКИЙ РЕПОЗИТОРИЙ")
    print("=" * 50)
    print(f"Агент:     {p.name}")
    print(f"Действие:  {a.name}")
    print(f"Контекст:  {ctx.kind.value}")
    print(f"Запрос:    «{r.utterance}»")
    print(f"Уместно:   {r.is_appropriate}")
    print(f"Модальность: {r.modality}")
    print("=" * 50)
    print("→ Для армейского контекста см. razreshite-vypolnit")


if __name__ == "__main__":
    main()
