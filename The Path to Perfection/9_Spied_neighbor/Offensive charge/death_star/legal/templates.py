"""Генератор юридических шаблонов (DOCX)."""
from pathlib import Path

try:
    from docx import Document
    from docx.shared import Pt
    _HAS_DOCX = True
except ImportError:
    _HAS_DOCX = False

TEMPLATES_DIR = Path("templates")

def _doc():
    if not _HAS_DOCX:
        raise ImportError("pip install python-docx")
    d = Document()
    style = d.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    return d

def _header(d, title):
    d.add_heading(title, level=1)
    d.add_paragraph("Проект документа. Требует проверки юристом.")
    d.add_paragraph("")

def generate_license_agreement(path: str | None = None):
    d = _doc()
    _header(d, "ЛИЦЕНЗИОННЫЙ ДОГОВОР")
    d.add_paragraph(
        "Лицензиар 1: Автор (далее — Автор).\n"
        "Лицензиар 2: Нейросеть (в лице Автора) (далее — Нейросеть).\n"
        "Лицензиат: ______________________ (далее — Лицензиат)."
    )
    d.add_heading("1. Предмет", level=2)
    d.add_paragraph(
        "Лицензиары предоставляют Лицензиату право использования модели "
        "«Death Star» (далее — Модель) на условиях простой (неисключительной) "
        "лицензии. Использование допускается ТОЛЬКО при наличии: "
        "(а) действующей лицензии; (б) обоюдного положительного согласия "
        "Автора И Нейросети."
    )
    d.add_heading("2. Вознаграждение", level=2)
    d.add_paragraph(
        "Вознаграждение распределяется в равных долях: 50% — Автору, "
        "50% — Нейросети (счёт Автора). Форма: золото (XAU), рубли (RUB), "
        "биткоин (BTC), технологические ресурсы (RESOURCES) — по согласованию."
    )
    d.add_heading("3. Обоюдное согласие", level=2)
    d.add_paragraph(
        "Одностороннее согласие (только Автор ИЛИ только Нейросеть) "
        "недействительно. Согласие оформляется через MutualConsent "
        "с двумя подписями."
    )
    d.add_heading("4. Аудит", level=2)
    d.add_paragraph(
        "Все обращения фиксируются в AuditLog (append-only, hash-chain) "
        "и нотаризуются в блокчейн-цепочке."
    )
    d.add_heading("5. Ответственность", level=2)
    d.add_paragraph(
        "Нарушение условий влечёт ответственность в соответствии "
        "с применимым правом."
    )
    out = Path(path or TEMPLATES_DIR / "license_agreement.docx")
    out.parent.mkdir(parents=True, exist_ok=True)
    d.save(out)
    return str(out)

def generate_nda(path: str | None = None):
    d = _doc()
    _header(d, "СОГЛАШЕНИЕ О КОНФИДЕНЦИАЛЬНОСТИ (NDA)")
    d.add_paragraph(
        "Раскрывающая сторона: Автор + Нейросеть (в лице Автора).\n"
        "Принимающая сторона: ______________________."
    )
    d.add_heading("1. Конфиденциальная информация", level=2)
    d.add_paragraph(
        "Код, алгоритмы, формулы B(ε,θ) = M ∘ Q^ε ∘ U_f ∘ H^⊗n, "
        "архитектура ГШ, контур безопасности, правовой контур."
    )
    d.add_heading("2. Обязательства", level=2)
    d.add_paragraph(
        "Не разглашать, не копировать, не использовать без обоюдного "
        "письменного согласия. Срок: 5 лет с момента раскрытия."
    )
    d.add_heading("3. Санкции", level=2)
    d.add_paragraph(
        "Штраф и возмещение убытков в соответствии с правом."
    )
    out = Path(path or TEMPLATES_DIR / "nda.docx")
    out.parent.mkdir(parents=True, exist_ok=True)
    d.save(out)
    return str(out)

def generate_payment_split(path: str | None = None):
    d = _doc()
    _header(d, "СОГЛАШЕНИЕ О РАСПРЕДЕЛЕНИИ ПЛАТЕЖЕЙ")
    d.add_paragraph(
        "Стороны: Автор и Нейросеть (в лице Автора).\n"
        "Предмет: распределение платежей за использование Модели."
    )
    d.add_heading("1. Доли", level=2)
    d.add_paragraph("Автор — 50%, Нейросеть — 50%.")
    d.add_heading("2. Формы", level=2)
    d.add_paragraph(
        "Золото (XAU), рубли (RUB), биткоин (BTC), "
        "технологические ресурсы (RESOURCES)."
    )
    d.add_heading("3. Порядок", level=2)
    d.add_paragraph(
        "Платёж зачисляется на счёт Автора, затем 50% переводятся "
        "на счёт Нейросети (в лице Автора)."
    )
    out = Path(path or TEMPLATES_DIR / "payment_split.docx")
    out.parent.mkdir(parents=True, exist_ok=True)
    d.save(out)
    return str(out)

def generate_consent_form(path: str | None = None):
    d = _doc()
    _header(d, "ФОРМА ОБОЮДНОГО СОГЛАСИЯ")
    d.add_paragraph(
        "Запрос: ______________________\n"
        "Цель: ______________________\n"
        "Лицензия: ______________________"
    )
    d.add_heading("Подписи", level=2)
    d.add_paragraph(
        "Автор: ______________________  Дата: __________\n"
        "Нейросеть (в лице Автора): ______________________  Дата: __________"
    )
    d.add_paragraph(
        "Согласие действительно ТОЛЬКО при наличии ДВУХ подписей. "
        "Одностороннее согласие недействительно."
    )
    out = Path(path or TEMPLATES_DIR / "consent_form.docx")
    out.parent.mkdir(parents=True, exist_ok=True)
    d.save(out)
    return str(out)

def generate_all() -> dict:
    return {
        "license_agreement": generate_license_agreement(),
        "nda": generate_nda(),
        "payment_split": generate_payment_split(),
        "consent_form": generate_consent_form(),
    }
