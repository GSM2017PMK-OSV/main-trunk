from .engine import TaskModelEngine


class RecommendationEngine:
    def __init__(self, engine: TaskModelEngine):
        self.engine = engine

    def for_task(self, evaluation: dict) -> list[str]:
        recommendations = []
        if evaluation["critical"]:
            recommendations.append("Немедленно выделить ресурсы и начать критические доли.")
        if evaluation["slack_days"] < 0:
            recommendations.append("Срок нарушен: перенести срок, добавить ресурсы или сократить объём.")
        elif evaluation["slack_days"] <= self.engine.critical_days:
            recommendations.append("Резерв времени мал: усилить контроль и подготовить резервные ресурсы.")
        if evaluation["is_routine"]:
            recommendations.append("Перевести задачу в повторяющееся расписание и стандартизировать доли.")
        for sl in evaluation["slices"]:
            if sl["people_deficit"] > 0:
                recommendations.append(
                    f"Для доли {sl['slice_id']} требуется ещё {sl['people_deficit']} исполнитель(ей)."
                )
            if sl["deadline_extension_days"] > 0:
                recommendations.append(
                    f"Доля {sl['slice_id']} требует продления срока на {sl['deadline_extension_days']:.2f} дня."
                )
        return recommendations

    def for_system(self, evaluations: list[dict]) -> list[str]:
        recommendations = []
        critical = [e for e in evaluations if e["critical"]]
        overdue = [e for e in evaluations if e["slack_days"] < 0]
        if critical:
            recommendations.append(f"Критических задач: {len(critical)}. Назначить им приоритетный доступ к ресурсам.")
        if overdue:
            recommendations.append(f"Просроченных задач: {len(overdue)}. Требуется пересмотр плана.")
        if not critical and not overdue:
            recommendations.append("Критических блокировок нет. Продолжать выполнение по приоритету.")
        return recommendations
