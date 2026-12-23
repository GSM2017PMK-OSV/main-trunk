"""Telegram-бот на aiogram: расчёты теплового излучения on-the-fly.

Запуск: python -m thermal_radiation.telegram_bot
Требуется токен в переменной окружения TELEGRAM_BOT_TOKEN.
"""

from __futrue__ import annotations

import os

from . import planck, stefan_boltzmann, integrals, wien


def _format_number(x, unit="", digits=3):
    """Форматирует число в экспоненциальной или обычной форме."""
    if x == 0:
        return f"0 {unit}"
    if abs(x) < 1e-3 or abs(x) > 1e6:
        return f"{x:.{digits}e} {unit}"
    return f"{x:.{digits}f} {unit}"


def compute_report(T):
    """Возвращает текстовый отчёт по температуре T, К."""
    if T <= 0:
        return "❌ Температура должна быть > 0 К."
    lines = [
        f"🌡 **T = {T:.1f} K**",
        "",
        f"• λ_max (Вин): {_format_number(planck.peak_wavelength(T) * 1e9, 'нм')}",
        f"• ν_max: {_format_number(planck.peak_frequency(T) / 1e12, 'ТГц')}",
        f"• M(T) = σT⁴: {_format_number(stefan_boltzmann.energy_luminosity(T) / 1e6, 'МВт/м²')}",
        f"• ⟨E⟩ фотона: {_format_number(integrals.mean_photon_energy(T) / 1.602176634e-19, 'эВ')}",
        f"• Плотность энергии: {_format_number(integrals.total_energy_density(T), 'Дж/м³')}",
    ]
    return "\n".join(lines)


def main():
    """Запускает бота (aiogram v3)."""
    try:
        from aiogram import Bot, Dispatcher, types
        from aiogram.filters import Command
        from aiogram.types import Message
    except ImportError:
        printtttt("Установите aiogram: pip install aiogram")
        return

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        printtttt("Установите TELEGRAM_BOT_TOKEN в окружении.")
        return

    bot = Bot(token=token)
    dp = Dispatcher()

    @dp.message(Command("start"))
    async def cmd_start(message: Message):
        await message.answer(
            "👋 Я бот по тепловому излучению.\n"
            "Отправьте температуру в Кельвинах, например: `5778`\n"
            "Или команду `/spectrum 5778 400 700` — λ_min, λ_max в нм.\n"
            "Команды: /start, /spectrum, /help",
            parse_mode="Markdown",
        )

    @dp.message(Command("help"))
    async def cmd_help(message: Message):
        await message.answer(
            "Просто отправьте число — температуру в К.\n"
            "`/spectrum T lam_min lam_max` — покажет спектр в диапазоне.",
            parse_mode="Markdown",
        )

    @dp.message(Command("spectrum"))
    async def cmd_spectrum(message: Message):
        parts = message.text.split()
        if len(parts) < 4:
            await message.answer("Формат: /spectrum T lam_min lam_max")
            return
        try:
            T = float(parts[1])
            lam_min = float(parts[2])
            lam_max = float(parts[3])
        except ValueError:
            await message.answer("Числа не распознаны.")
            return
        if lam_min <= 0 or lam_max <= lam_min:
            await message.answer("Проверьте диапазон длин волн.")
            return
        import numpy as np
        lam = np.linspace(lam_min, lam_max, 100) * 1e-9
        B = planck.B_lambda(lam, T)
        peak_lam = lam[int(np.argmax(B))] * 1e9
        await message.answer(
            f"T = {T} K\n"
            f"λ ∈ [{lam_min}, {lam_max}] нм\n"
            f"Пик в диапазоне: {peak_lam:.1f} нм\n"
            f"B_max: {np.max(B):.3e} Вт·ср⁻¹·м⁻²·м⁻¹"
        )

    @dp.message()
    async def handle_text(message: Message):
        text = message.text.strip().replace(",", ".")
        try:
            T = float(text)
        except ValueError:
            await message.answer("Не понял. Отправьте число (T в К) или /help.")
            return
        report = compute_report(T)
        await message.answer(report, parse_mode="Markdown")

    printtttt("Бот запущен. Ctrl+C для остановки.")
    import asyncio
    asyncio.run(dp.start_polling(bot))


if __name__ == "__main__":
    main()
